"""In-process Rust STS2 v0.114.0 simulator session implementing the AutoSpire EngineSession contract."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import math
import platform
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Self

import numpy as np
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.engine import GAME_BUILD, RunTarget
from autospire.engine.session import (
    EffectiveStart,
    EngineOptions,
    RecipeChoicePrefix,
    StartedRecipeRun,
)
from autospire.engine.transport import CommandTrace, EngineError, EngineReply
from autospire.json_types import JSONValue
from autospire.recipe_wire import (
    RecipeContinuity,
    RecipeWireReply,
    RecipeWireSuccessor,
)
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRows,
)
from autospire.representation.recipe_steps import forced_recipe_action
from autospire.rng import NATIVE_RNG_IMPLEMENTATION

_FIRST_DEFINITION = 4097
_NUMERIC_SLOTS = 4096

_VERB_TO_OP: dict[str, str] = {
    "BUY_ITEM": "buy",
    "CHOOSE_EVENT_OPTION": "choose",
    "CHOOSE_REST_OPTION": "choose",
    "DISCARD_POTION": "discard",
    "DIVINE": "divine",
    "END_TURN": "end_turn",
    "FINISH_SELECTION": "choose",
    "LEAVE_REWARDS": "leave",
    "LEAVE_ROOM": "leave",
    "MOVE_TO_NODE": "travel",
    "OPEN_CHEST": "open_chest",
    "PLAY_CARD": "use",
    "SELECT_BUNDLE": "choose",
    "SELECT_ONE": "choose",
    "SKIP_REWARD": "skip_reward",
    "TAKE_CARD_REWARD": "take_reward",
    "TAKE_REWARD": "take_reward",
    "TAKE_TREASURE_RELIC": "take_reward",
    "USE_POTION": "use",
}

_REL_ROLE_MAP: dict[str, str] = {
    "map_edge": "map_child",
    "offers": "reward_card",
    "target": "preview_target",
}

_OWNER_ENTITY_RELATION: dict[str, str] = {
    "displayed_variable": "parameter",
    "intent": "intent",
    "orb": "orb",
    "potion": "potion",
    "power": "power",
    "relic": "relic",
    "summon": "pet",
}

_SECTION_FOR_TYPE: dict[str, str] = {
    "player": "player",
    "enemy": "enemies",
    "map_node": "map_nodes",
    "relic": "relics",
    "potion": "potions",
    "orb": "orbs",
    "orb_slots": "orbs",
    "power": "powers",
    "intent": "intents",
    "summon": "pets",
    "event": "event",
    "event_option": "choices",
    "rest_option": "choices",
    "reward": "rewards",
    "shop_item": "shop",
    "bundle": "choices",
    "displayed_variable": "parameters",
    "pile_summary": "piles",
}

_NUMERIC_FIELDS: tuple[tuple[str, int], ...] = (
    ("hp", 1),
    ("max_hp", 2),
    ("block", 3),
    ("energy", 4),
    ("max_energy", 5),
    ("gold", 6),
    ("stars", 7),
    ("floor", 8),
    ("act", 9),
    ("round", 10),
    ("cost", 11),
    ("star_cost", 12),
    ("upgrade_level", 13),
    ("amount", 14),
    ("damage", 15),
    ("hits", 16),
    ("price", 17),
    ("count", 18),
    ("row", 19),
    ("col", 20),
    ("ascension", 21),
    ("capacity", 22),
)

_ROOM_KIND_MAP: dict[str, int] = {
    "monster": 1,
    "normal": 1,
    "elite": 2,
    "event": 3,
    "shop": 4,
    "merchant": 4,
    "treasure": 5,
    "rest": 5,
}


def is_rust_sim_fork(fork: Path) -> bool:
    return (fork / "tools" / "build_campaign.py").is_file()


def _library_filename() -> str:
    return "libspire_native.dylib" if platform.system() == "Darwin" else "libspire_native.so"


@cache
def _load_rust_library(lib_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(lib_path)
    lib.sim_create.argtypes = [ctypes.c_int]
    lib.sim_create.restype = ctypes.c_void_p
    lib.sim_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_destroy.restype = None
    lib.sim_reset.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.sim_reset.restype = ctypes.c_char_p
    lib.sim_step_index.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.sim_step_index.restype = ctypes.c_char_p
    # Warm up mimalloc main-thread heap once on library load.
    warmup = lib.sim_create(1)
    if warmup:
        lib.sim_destroy(warmup)
    return lib


@cache
def _load_move_vocabulary(fork_dir: str) -> tuple[dict[str, int], str]:
    """Build deterministic enemy move vocabulary from v0.114.0 actors.json snapshots."""
    versions = Path(fork_dir) / "versions"
    moves: set[str] = {"STUNNED"}
    for path in sorted(versions.glob("*.actors.json")):
        try:
            data = json.loads(path.read_bytes())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        by_monster = data.get("moves")
        if isinstance(by_monster, dict):
            for monster_id, monster_moves in by_monster.items():
                if not isinstance(monster_id, str) or not isinstance(monster_moves, dict):
                    continue
                short_monster = monster_id.removeprefix("MONSTER.")
                for move_id in monster_moves:
                    if isinstance(move_id, str) and move_id:
                        moves.add(f"MOVE:{short_monster}.{move_id}")
    ordered = sorted(moves)
    move_ids = {name: idx for idx, name in enumerate(ordered)}
    digest = hashlib.sha256(("\0".join(ordered)).encode("utf-8")).hexdigest()
    return move_ids, f"rust-v0114-moves-{digest[:16]}"


@dataclass(frozen=True, slots=True)
class _VocabIndex:
    table_size: int
    definitions: dict[str, int]
    categories: dict[str, int]
    definition_tags: dict[int, tuple[int, ...]]

    @classmethod
    def from_wire(cls, message: wire.RecipeVocabulary) -> _VocabIndex:
        def_start = _FIRST_DEFINITION
        defs = {name: def_start + i for i, name in enumerate(message.definitions)}
        cat_start = def_start + len(message.definitions)
        cats = {name: cat_start + i for i, name in enumerate(message.categories)}
        tag_start = cat_start + len(message.categories)
        def_tags: dict[int, tuple[int, ...]] = {}
        for item in message.definition_tags:
            def_tags[def_start + int(item.definition)] = tuple(tag_start + int(t) for t in item.tags)
        table_size = 4096 + 3 + len(message.definitions) + len(message.categories) + len(message.mechanism_tags)
        return cls(table_size=table_size, definitions=defs, categories=cats, definition_tags=def_tags)


def _section_name(entity: Mapping[str, Any]) -> str:
    etype = str(entity.get("entity_type") or "other")
    if etype == "card":
        pile = str(entity.get("pile") or "")
        if pile in ("hand", "draw", "discard", "exhaust", "deck"):
            return f"{pile}_pile" if pile != "hand" else "hand"
        return "cards"
    return _SECTION_FOR_TYPE.get(etype, "other")


def _encode_entity_terms(
    entity: Mapping[str, Any], vocab: _VocabIndex,
) -> tuple[list[int], list[float], list[int]]:
    """Encode one public entity dict into sparse (indices, coefficients, coeff_positions)."""
    indices: list[int] = []
    coeffs: list[float] = []
    coeff_pos: list[int] = []
    seen: set[int] = set()

    def add_idx(idx: int) -> None:
        if 0 <= idx < vocab.table_size and idx not in seen:
            seen.add(idx)
            indices.append(idx)

    def add_num(slot: int, raw: object) -> None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return
        val = float(raw)
        if not math.isfinite(val) or val == 0.0:
            return
        scaled = math.copysign(math.log1p(abs(val)), val)
        pos = len(indices)
        idx = slot % _NUMERIC_SLOTS
        indices.append(idx)
        coeffs.append(scaled)
        coeff_pos.append(pos)

    cid = entity.get("content_id")
    if isinstance(cid, str) and cid:
        def_idx = vocab.definitions.get(cid)
        if def_idx is not None:
            add_idx(def_idx)
            for tag_idx in vocab.definition_tags.get(def_idx, ()):
                add_idx(tag_idx)

    for key in ("entity_type", "card_type", "rarity", "target_type", "pile", "room_type", "character"):
        val = entity.get(key)
        if isinstance(val, str) and val:
            for probe in (val, f"{key}:{val}", f"text:{val}"):
                cat_idx = vocab.categories.get(probe)
                if cat_idx is not None:
                    add_idx(cat_idx)
                    break

    keywords = entity.get("keywords")
    if isinstance(keywords, list):
        for kw in keywords:
            if isinstance(kw, str):
                cat_idx = vocab.categories.get(kw) or vocab.categories.get(f"text:{kw}")
                if cat_idx is not None:
                    add_idx(cat_idx)

    for field_name, slot in _NUMERIC_FIELDS:
        if field_name in entity:
            add_num(slot, entity[field_name])

    if not indices:
        # Ensure every entity row has at least one active feature index.
        indices.append(0)
    return indices, coeffs, coeff_pos


def _encode_packet(
    pkt: Mapping[str, Any],
    *,
    revision: str,
    vocab: _VocabIndex,
    prev_refs: Mapping[str, int] | None,
    prev_revision: str | None,
    collect_critic: bool,
    move_ids: Mapping[str, int],
) -> tuple[DecisionRecipes, dict[str, int], RecipeContinuity | None, CriticInputs | None]:
    pub = pkt.get("public") or {}
    phase = str(pub.get("phase") or "")
    raw_entities: list[Mapping[str, Any]] = list(pub.get("entities") or ())

    # Group entities into canonical contiguous sections (player first, combat marker when in combat).
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for ent in raw_entities:
        sec = _section_name(ent)
        grouped.setdefault(sec, []).append(ent)

    section_order: list[str] = []
    ordered_entities: list[Mapping[str, Any]] = []
    sections: list[tuple[str, int]] = []

    if "player" in grouped:
        section_order.append("player")
    for sec in ("enemies", "hand", "map_nodes", "relics", "potions", "orbs", "powers", "intents", "choices", "rewards", "shop"):
        if sec in grouped:
            section_order.append(sec)
    for sec in grouped:
        if sec not in section_order:
            section_order.append(sec)

    for sec in section_order:
        items = grouped[sec]
        ordered_entities.extend(items)
        sections.append((sec, len(items)))
        if sec == "player" and phase == "combat":
            # Synthetic 1-row combat marker so ("combat", 1) in decision.sections matches C# contract.
            ordered_entities.append({"entity_type": "combat", "phase": "combat"})
            sections.append(("combat", 1))

    if not ordered_entities:
        ordered_entities.append({"entity_type": "player", "phase": phase})
        sections.append(("player", 1))

    ref_to_row: dict[str, int] = {}
    offsets = np.empty(len(ordered_entities) + 1, dtype=np.uint32)
    offsets[0] = 0
    all_indices: list[int] = []
    all_coeffs: list[float] = []
    all_coeff_pos: list[int] = []

    for row_idx, ent in enumerate(ordered_entities):
        ref = ent.get("ref")
        if isinstance(ref, str) and ref and ref not in ref_to_row:
            ref_to_row[ref] = row_idx
        base = len(all_indices)
        idxs, coeffs, cpos = _encode_entity_terms(ent, vocab)
        all_indices.extend(idxs)
        if coeffs:
            all_coeffs.extend(coeffs)
            all_coeff_pos.extend(base + p for p in cpos)
        offsets[row_idx + 1] = len(all_indices)

    rows = RecipeRows(
        row_count=len(ordered_entities),
        offsets=offsets,
        indices=np.asarray(all_indices, dtype=np.uint32),
        coefficients=np.asarray(all_coeffs, dtype=np.float32) if all_coeffs else None,
        coefficient_positions=np.asarray(all_coeff_pos, dtype=np.uint32) if all_coeff_pos else None,
    )

    # Relations: explicit public relations + implicit owner_ref bindings.
    relations: list[RecipeRelation] = []
    for rel in pub.get("relations") or ():
        src = ref_to_row.get(str(rel.get("source") or ""))
        tgt = ref_to_row.get(str(rel.get("target") or ""))
        role = _REL_ROLE_MAP.get(str(rel.get("role") or rel.get("kind") or ""))
        if src is not None and tgt is not None and role is not None:
            relations.append(RecipeRelation(src, tgt, role, None))
    for row_idx, ent in enumerate(ordered_entities):
        owner_ref = ent.get("owner_ref")
        if isinstance(owner_ref, str):
            owner_row = ref_to_row.get(owner_ref)
            rel_kind = _OWNER_ENTITY_RELATION.get(str(ent.get("entity_type") or ""))
            if owner_row is not None and rel_kind is not None:
                relations.append(RecipeRelation(owner_row, row_idx, rel_kind, None))

    # Legal routes from flattened candidates.
    candidates = (pkt.get("legal") or {}).get("candidates") or ()
    is_terminal = pkt.get("boundary") == "terminal" or pkt.get("type") == "terminal" or not candidates
    actions: list[RecipeAction] = []
    if not is_terminal:
        for ordinal, cand in enumerate(candidates):
            verb = str(cand.get("verb") or "")
            op = _VERB_TO_OP.get(verb, "choose")
            operands: list[RecipeOperand] = []
            if op == "travel":
                row_val = 0
                col_val = 0
                for ref in cand.get("source_refs") or ():
                    r = ref_to_row.get(str(ref))
                    if r is not None:
                        operands.append(RecipeOperand("map_node", "row", r))
                        ent = ordered_entities[r]
                        row_val = int(ent.get("floor") or 0)
                        col_val = int(ent.get("col") or 0)
                operands.append(RecipeOperand("row", "scalar", row_val))
                operands.append(RecipeOperand("col", "scalar", col_val))
            else:
                for ref in cand.get("source_refs") or ():
                    r = ref_to_row.get(str(ref))
                    if r is not None:
                        operands.append(RecipeOperand("source", "row", r))
                for ref in cand.get("target_refs") or ():
                    r = ref_to_row.get(str(ref))
                    if r is not None:
                        operands.append(RecipeOperand("target", "row", r))
            actions.append(RecipeAction(op, ordinal, tuple(operands), None))
    routes = RecipeRoutes(tuple(actions), None)
    decision = DecisionRecipes(revision, rows, tuple(sections), tuple(relations), routes)

    # Exact 1-to-1 continuity via stable entity refs.
    continuity: RecipeContinuity | None = None
    if prev_refs is not None and prev_revision is not None:
        pairs = tuple((prev_refs[ref], cur_row) for ref, cur_row in ref_to_row.items() if ref in prev_refs)
        removed = tuple(prev_row for ref, prev_row in prev_refs.items() if ref not in ref_to_row)
        continuity = RecipeContinuity(prev_revision, revision, pairs, removed)

    # Privileged CriticInputs mapping (only attached for substantive non-forced, non-terminal decisions).
    critic_inputs: CriticInputs | None = None
    if collect_critic and not is_terminal and forced_recipe_action(decision) is None:
        priv = pkt.get("privileged") or ()
        draw_defs: list[int] = []
        draw_lvls: list[int] = []
        normal_defs: list[int] = []
        elite_defs: list[int] = []
        enemy_rows_list: list[int] = []
        enemy_moves_list: list[int] = []
        room_rows_list: list[int] = []
        room_kinds_list: list[int] = []

        enemy_section_count = next((c for name, c in sections if name == "enemies"), 0)
        seen_enemy: set[int] = set()
        for item in priv:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "")
            sym = str(item.get("symbol") or "")
            order = int(item.get("order") or 0)
            if kind == "draw" and len(draw_defs) < 8:
                d_idx = vocab.definitions.get(sym)
                if d_idx is not None:
                    draw_defs.append(d_idx)
                    draw_lvls.append(int(item.get("upgrade_level") or 0))
            elif kind == "normal" and len(normal_defs) < 3:
                d_idx = vocab.definitions.get(sym)
                if d_idx is not None:
                    normal_defs.append(d_idx)
            elif kind == "elite" and len(elite_defs) < 3:
                d_idx = vocab.definitions.get(sym)
                if d_idx is not None:
                    elite_defs.append(d_idx)
            elif kind == "selected_move" and 0 <= order < enemy_section_count and order not in seen_enemy:
                m_idx = move_ids.get(sym)
                if m_idx is not None:
                    seen_enemy.add(order)
                    enemy_rows_list.append(order)
                    enemy_moves_list.append(m_idx)

        critic_inputs = CriticInputs(
            revision=revision,
            draw_order=(
                CriticDrawOrder(np.asarray(draw_defs, dtype=np.uint32), np.asarray(draw_lvls, dtype=np.uint32))
                if draw_defs else None
            ),
            normal_definition_indices=np.asarray(normal_defs, dtype=np.uint32) if normal_defs else None,
            elite_definition_indices=np.asarray(elite_defs, dtype=np.uint32) if elite_defs else None,
            enemy_moves=(
                CriticEnemyMoves(np.asarray(enemy_rows_list, dtype=np.uint32), np.asarray(enemy_moves_list, dtype=np.uint32))
                if enemy_rows_list else None
            ),
            unknown_rooms=(
                CriticUnknownRooms(np.asarray(room_rows_list, dtype=np.uint32), np.asarray(room_kinds_list, dtype=np.uint8))
                if room_rows_list else None
            ),
        )

    return decision, ref_to_row, continuity, critic_inputs


def _player_act_floor(pkt: Mapping[str, Any]) -> tuple[int, int]:
    for ent in (pkt.get("public") or {}).get("entities") or ():
        if ent.get("entity_type") == "player":
            return int(ent.get("act") or 1), int(ent.get("floor") or 1)
    return 1, 1


def _terminal_outcome(pkt: Mapping[str, Any]) -> tuple[bool | None, str | None]:
    if pkt.get("boundary") != "terminal" and pkt.get("type") != "terminal":
        cands = (pkt.get("legal") or {}).get("candidates")
        if cands:
            return None, None
    for ev in pkt.get("events") or ():
        if isinstance(ev, dict) and ev.get("type") == "run_completed":
            victory = bool(ev.get("victory"))
            return victory, "run_ended_victory" if victory else "run_ended_defeat"
    return False, "run_ended_defeat"


def build_rust_catalog_profiles(repository: Path) -> list[JSONValue]:
    """Build static catalog profiles matching AutoSpire's definition catalog without sts2.dll."""
    catalog_path = repository / "data" / f"catalog-{GAME_BUILD}.json"
    raw = json.loads(catalog_path.read_bytes())
    profiles: list[JSONValue] = []
    for model_id in raw.get("model_ids", ()):
        if not isinstance(model_id, str) or "." not in model_id:
            continue
        kind = model_id.split(".", 1)[0]
        entry: dict[str, JSONValue] = {"model_id": model_id, "kind": kind}
        if kind == "CARD":
            entry["canonical_variables"] = {"state": "unknown"}
        profiles.append(entry)
    return profiles


class RustEngineSession:
    """In-process Rust simulator session drop-in compatible with EngineSession."""

    def __init__(self, options: EngineOptions, repository: Path, fork: Path, lib: ctypes.CDLL) -> None:
        self.options = options
        self._repository = repository
        self._fork = fork
        self._lib = lib
        raw_handle = lib.sim_create(1)
        if not raw_handle:
            raise EngineError("libspire_native sim_create returned null")
        self._handle: int | None = int(raw_handle)
        self._ffi_lock = threading.Lock()
        self._confirmed_run = False
        self._started_once = False
        self._reuse_count = 0
        self._vocab: _VocabIndex | None = None
        self._vocab_id: str | None = None
        self._collect_critic = False
        self._move_ids, self._critic_move_vocabulary_id = _load_move_vocabulary(str(fork))
        self._critic_move_count = len(self._move_ids)
        self._step_seq = 0
        self._prev_refs: dict[str, int] | None = None
        self._prev_revision: str | None = None
        self._prev_act = 1
        self._prev_floor = 1
        self._lock = asyncio.Lock()

    @classmethod
    async def launch(cls, options: EngineOptions) -> Self:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        lib_path = fork / "target" / "campaign" / "release" / _library_filename()
        if not lib_path.is_file():
            raise EngineError(
                f"missing compiled Rust simulator library: {lib_path} "
                f"(build with: python3 {fork / 'tools' / 'build_campaign.py'})"
            )
        lib = await asyncio.to_thread(_load_rust_library, str(lib_path))
        return cls(options, repository, fork, lib)

    @property
    def is_running(self) -> bool:
        return self._handle is not None

    @property
    def can_reuse(self) -> bool:
        return self._confirmed_run and self.is_running

    @property
    def is_primed(self) -> bool:
        return not self._started_once and self.is_running

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    @property
    def critic_move_count(self) -> int:
        return self._critic_move_count

    @property
    def critic_move_vocabulary_id(self) -> str | None:
        return self._critic_move_vocabulary_id

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, _type: type[BaseException] | None, _value: BaseException | None, _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        await self.retire()

    def _destroy_sync(self) -> None:
        with self._ffi_lock:
            handle = self._handle
            self._handle = None
            self._confirmed_run = False
            if handle is not None:
                self._lib.sim_destroy(handle)

    async def retire(self) -> None:
        await asyncio.to_thread(self._destroy_sync)

    async def load_catalog(self) -> list[JSONValue]:
        return await asyncio.to_thread(build_rust_catalog_profiles, self._repository)

    async def probe_start(self, seed: str, *, target: RunTarget | None = None) -> EffectiveStart:
        character = (self.options.character if target is None else target.character).upper()
        if not character.startswith("CHARACTER."):
            character = "CHARACTER." + character
        ascension = (self.options.ascension if target is None else target.ascension) or 0
        return EffectiveStart(
            seed, character, int(ascension), self.options.act_pool,
            rng_mode=self.options.rng_mode, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
        )

    async def install_recipe_vocabulary(self, vocabulary: wire.RecipeVocabulary, *, critic_inputs: bool = False) -> None:
        async with self._lock:
            self._vocab = _VocabIndex.from_wire(vocabulary)
            self._vocab_id = vocabulary.vocabulary_id
            self._collect_critic = critic_inputs

    def _reset_sync(self, character: str, seed: str, ascension: int) -> tuple[dict[str, Any], float]:
        with self._ffi_lock:
            if self._handle is None:
                raise EngineError("RustEngineSession is closed")
            t0 = perf_counter()
            raw = self._lib.sim_reset(
                self._handle, character.encode("utf-8"), seed.encode("utf-8"), int(ascension),
            )
            pkt = json.loads(raw)
            return pkt, perf_counter() - t0

    def _step_sync(self, route: int) -> tuple[dict[str, Any], float]:
        with self._ffi_lock:
            if self._handle is None:
                raise EngineError("RustEngineSession is closed")
            t0 = perf_counter()
            raw = self._lib.sim_step_index(self._handle, int(route))
            pkt = json.loads(raw)
            return pkt, perf_counter() - t0

    async def start_recipe_run(
        self, seed: str, *, reuse: bool = False, target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async with self._lock:
            if self._vocab is None:
                raise EngineError("RustEngineSession requires install_recipe_vocabulary before start_recipe_run")
            raw_char = (self.options.character if target is None else target.character).upper().removeprefix("CHARACTER.")
            ascension = (self.options.ascension if target is None else target.ascension) or 0
            pkt, elapsed = await asyncio.to_thread(self._reset_sync, raw_char, seed, ascension)
            if "error" in pkt:
                raise EngineError(f"Rust sim_reset failed: {pkt['error']}")
            self._step_seq = 0
            rev = f"rust:{self._reuse_count}:{self._step_seq}"
            decision, refs, _, critic = _encode_packet(
                pkt, revision=rev, vocab=self._vocab,
                prev_refs=None, prev_revision=None,
                collect_critic=self._collect_critic, move_ids=self._move_ids,
            )
            self._prev_refs = refs
            self._prev_revision = rev
            self._prev_act, self._prev_floor = _player_act_floor(pkt)
            char_full = f"CHARACTER.{raw_char}"
            run_start = wire.RunStart(
                seed=seed, character=char_full, ascension=int(ascension),
                act_pool=self.options.act_pool, rng_mode=self.options.rng_mode,
                rng_implementation=NATIVE_RNG_IMPLEMENTATION,
            )
            successor = RecipeWireSuccessor(
                _recipes=None, revision=rev, completed=None, run_start=run_start,
                execution_progress=None, entity_continuity=None, outcome_source=None, victory=None,
                collection_issues=(), recovered_from=None, _direct=(decision, None),
            )
            reply = RecipeWireReply(
                kind=wire.RecipeReply.Kind.DECISION, successors=(successor,),
                start_revision=None, stop=None, failure=None, _critic_inputs=critic,
            )
            effective = EffectiveStart(
                seed, char_full, int(ascension), self.options.act_pool,
                rng_mode=self.options.rng_mode, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
            )
            trace = CommandTrace(
                command="start_run", sequence=0, response_type="decision",
                response_bytes=0, round_trip_ms=elapsed * 1000.0,
                response_decode_ms=0.0, request_encode_ms=0.0, native=None,
            )
            self._confirmed_run = True
            self._started_once = True
            if reuse:
                self._reuse_count += 1
            return StartedRecipeRun(reply, b"", trace, effective, reuse)

    async def publish_recipe_prefix(
        self, decision: DecisionRecipes, route: int, picks: tuple[int, ...], target: int | None = None,
    ) -> tuple[RecipeChoicePrefix, CommandTrace]:
        raise EngineError("Rust simulator publishes flattened candidate routes and does not use multi-step prefixes")

    async def send_recipe_action(
        self, revision: str, route: int, selection: Sequence[int] | None = None,
        *, max_steps: int | None = None,
    ) -> EngineReply:
        _ = (revision, selection, max_steps)
        async with self._lock:
            if self._vocab is None:
                raise EngineError("RustEngineSession requires installed vocabulary")
            pkt, elapsed = await asyncio.to_thread(self._step_sync, route)
            if "error" in pkt:
                raise EngineError(f"Rust sim_step_index({route}) failed: {pkt['error']}")
            self._step_seq += 1
            rev = f"rust:{self._reuse_count}:{self._step_seq}"
            decision, refs, continuity, critic = _encode_packet(
                pkt, revision=rev, vocab=self._vocab,
                prev_refs=self._prev_refs, prev_revision=self._prev_revision,
                collect_critic=self._collect_critic, move_ids=self._move_ids,
            )
            act, floor = _player_act_floor(pkt)
            victory, outcome_source = _terminal_outcome(pkt)

            floors_delta = [0, 0, 0]
            bosses_delta = [0, 0, 0]
            prev_act_idx = max(0, min(2, self._prev_act - 1))
            if act > self._prev_act:
                bosses_delta[prev_act_idx] = 1
                floors_delta[prev_act_idx] = 1
            elif floor > self._prev_floor:
                floors_delta[prev_act_idx] = 1
            elif victory is True:
                bosses_delta[prev_act_idx] = 1
                floors_delta[prev_act_idx] = 1

            if any(floors_delta) or any(bosses_delta):
                progress = wire.ExecutionProgress(
                    change=Oneof(field="delta", value=wire.ProgressByAct(floors_by_act=floors_delta, bosses_by_act=bosses_delta)),
                )
            else:
                progress = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))

            self._prev_refs = refs
            self._prev_revision = rev
            self._prev_act = act
            self._prev_floor = floor

            successor = RecipeWireSuccessor(
                _recipes=None, revision=rev, completed=None, run_start=None,
                execution_progress=progress, entity_continuity=None,
                outcome_source=outcome_source, victory=victory,
                collection_issues=(), recovered_from=None, _direct=(decision, continuity),
            )
            reply = RecipeWireReply(
                kind=wire.RecipeReply.Kind.DECISION, successors=(successor,),
                start_revision=None, stop=None, failure=None, _critic_inputs=critic,
            )
            trace = CommandTrace(
                command="action", sequence=self._step_seq, response_type="decision",
                response_bytes=0, round_trip_ms=elapsed * 1000.0,
                response_decode_ms=0.0, request_encode_ms=0.0, native=None,
            )
            return EngineReply(reply, b"", trace)


_ = GAME_BUILD
