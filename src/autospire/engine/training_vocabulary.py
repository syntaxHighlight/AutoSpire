"""Compile the native observation projection once per training run."""

import ctypes as ct
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import finalize

import numpy as np

from autospire.engine.mechanism_review import reviewed_effects
from autospire.engine.native_inventory import native_inventory
from autospire.recipes import RecipeRows
from autospire.representation.symbols import NATIVE_OPERATIONS, OPERATIONS, RELATIONS, ROLES

SECTIONS = tuple("""
player combat enemies map_nodes relics potions orbs powers intents pets event choices rewards shop parameters
piles hand draw_pile discard_pile exhaust_pile deck play cards bundle_cards memory run_memory selection previews
effects other
""".split())
_KINDS = """
player combat enemy summon map_node relic potion orb orb_slots power intent event event_state event_option
rest_option reward reward_alternative shop_item bundle displayed_variable pile_summary card selection preview
history_rule history_probability tool board_cell known_draw_position previous_intent effect
""".split()
_TWO_HOT_ANCHORS: dict[str, tuple[float, ...]] = {
    "small_cost": (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0),
    "combat_val": (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0, 75.0, 130.0, 250.0, 500.0),
    "economy": (0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0),
}
_SMALL_COST_FIELDS = frozenset("""
cost star_cost base_star_cost energy max_energy stars upgrade_level hits act replay_count remaining_replays
capacity slot available_arrows arrow_capacity cards_played_this_turn attacks_played_this_turn
skills_played_this_turn powers_played_this_turn cards_discarded_this_turn cards_exhausted_this_turn
energy_spent_this_turn stars_gained_this_turn orbs_channeled_this_combat melody_wah_this_turn
melody_cho_this_turn melody_ki_this_turn unblocked_hits_this_turn unblocked_hits_last_player_turn
hp_loss_events_this_combat instance_plays_this_turn instance_plays_last_player_turn
hits_from_player_this_turn hits_from_allies_this_turn selected_count remaining_required min_total max_total
enchantment_amount affliction_amount remaining_steps flashes_this_combat flashes_this_round stats.Cards
""".split())
_COMBAT_VAL_FIELDS = frozenset("""
hp max_hp block damage total_damage amount stacks counter count remaining displayed_block enchantment_block
effect.amount round player_turn_number floor row col position x y draw_order min_position max_position
ascension stats.Damage stats.Block stats.Magic stats.passive stats.evoke
""".split())
_ECONOMY_FIELDS = frozenset(("gold", "price", "stats.Gold"))
_NUMERIC = """
hp max_hp block energy max_energy gold stars floor act round cost star_cost base_star_cost upgrade_level amount
damage hits total_damage price count row col ascension capacity position slot counter stacks remaining replay_count
enchantment_amount affliction_amount displayed_block enchantment_block instance_plays_this_turn
instance_plays_last_player_turn remaining_replays flashes_this_combat flashes_this_round remaining_steps
min_position max_position min_total max_total selected_count remaining_required x y draw_order probability
arrow_capacity available_arrows hits_from_player_this_turn hits_from_allies_this_turn effect.amount
cards_played_this_turn attacks_played_this_turn skills_played_this_turn powers_played_this_turn
cards_discarded_this_turn cards_exhausted_this_turn energy_spent_this_turn stars_gained_this_turn
orbs_channeled_this_combat melody_wah_this_turn melody_cho_this_turn melody_ki_this_turn
unblocked_hits_this_turn unblocked_hits_last_player_turn hp_loss_events_this_combat player_turn_number
""".split()
_NA_NUMERIC_FIELDS = frozenset(("cost",))
_UNKNOWN_NUMERIC_FIELDS = frozenset(("cost", "hp", "max_hp", "counter", "effect.amount"))
_FLAGS = """
known revealed enabled upgraded x_cost stars_x retain exhaust_on_next_play current visited quest_marker complete
order_known can_finish can_cancel order_matters repetition_allowed can_skip counter_visible
lost_hp_this_turn free_travel unlimited_travel turn_end_in_hand is_melted needs_attack needs_skill needs_power used
resolving_post_play history_from_start
""".split()
_ENUMS = {
    "zone": "deck hand draw_pile discard_pile exhaust_pile play reward shop selection treasure",
    "room_type": "Monster Elite RestSite Shop Treasure Event Unknown Boss Ancient Unassigned",
    "rest": "HEAL SMITH DIG LIFT COOK CLONE HATCH EVOLVE KINDLE MEND RESTORE",
    "hp_display": "Normal InfiniteWithNumbers InfiniteWithoutNumbers",
    "relic_status": "Normal Active Disabled",
    "enchantment_status": "Normal Disabled",
    "operation": "move discard upgrade enchant transform remove exhaust unknown",
    "source": "discard_pile hand deck unknown",
    "destination": "discard_pile exhaust_pile hand deck removed unknown",
    "history_rule": "question_previous_shop",
    "history_probability": "potion_drop question_room",
    "scope": (
        "before_block Monster Elite Boss Event "
        "shop_allowed:Monster shop_allowed:Elite shop_allowed:Treasure shop_allowed:Shop shop_allowed:Event "
        "shop_blocked:Monster shop_blocked:Elite shop_blocked:Treasure shop_blocked:Shop shop_blocked:Event "
        "history_course_this_turn history_course_last_player_turn"
    ),
    "hit_scope": "guaranteed if_hit",
    "shop_item": "MerchantCardRemovalEntry",
    "reward": "GoldReward CardReward PotionReward RelicReward SpecialCardReward CardRemovalReward",
    "tool": "Small Big",
    "board_cell": (
        "empty CrystalSphereCardReward CrystalSphereRelic CrystalSpherePotion "
        "CrystalSphereCurse CrystalSphereGold"
    ),
    "event_state": "CRYSTAL_SPHERE",
    "reward_alternative": "Skip SACRIFICE REROLL",
    "facing": "Left Right",
    "rider_effect": "None Sapping Violence Choking Energized Wisdom Chaos Expertise Curious Improvement",
    "growth_scope": "combat run",
    "melodies": "None Wah Cho Ki",
    "intent_origin_slot": "first second third fourth wriggler1 wriggler2 wriggler3 wriggler4",
}


def native_catalog(lib: ct.CDLL, fork: Path) -> dict[str, Any]:
    """Combine embedded public templates with the tables for the exact same build."""
    lib.training_catalog.argtypes = []
    lib.training_catalog.restype = ct.c_char_p
    catalog = json.loads(lib.training_catalog())
    inventory = native_inventory(fork, set())
    for identity in ("game", "adapter"):
        if catalog[identity] != inventory[identity]:
            raise ValueError(f"Rust library and installed snapshots disagree on {identity}")
    definitions = (set(catalog["definitions"]) | inventory["sources"].keys()) - {
        key for key in inventory["sources"] if key.startswith("ACT.")
    }
    catalog["definitions"] = sorted(definitions)
    catalog["moves"] = inventory["critic_moves"]
    catalog["categories"]["intent"] = inventory["intents"]
    catalog["stats"] = sorted(set(catalog["stats"]).union(["passive", "evoke"], *inventory["power_parameters"].values()))
    return catalog


@dataclass(frozen=True, slots=True)
class FrozenVocabulary:
    vocabulary_id: str
    payload: bytes
    table_size: int
    definitions: tuple[str, ...]
    moves: tuple[str, ...]


def compile_vocabulary(
    catalog: dict[str, Any], effects: dict[str, list[dict[str, str]]],
    *, transforms: dict[str, str] | None = None,
) -> FrozenVocabulary:
    definitions = tuple(sorted(set(catalog["definitions"])))
    moves = tuple(sorted(set(catalog["moves"])))
    missing = effects.keys() - set(definitions)
    if missing:
        raise ValueError(f"Effect sources absent from native catalog: {sorted(missing)}")
    numeric: dict[str, str] = {}
    for field in _NUMERIC:
        if field == "probability":
            numeric[field] = "linear"
        elif field in _SMALL_COST_FIELDS:
            numeric[field] = "two_hot:small_cost"
        elif field in _COMBAT_VAL_FIELDS:
            numeric[field] = "two_hot:combat_val"
        elif field in _ECONOMY_FIELDS:
            numeric[field] = "two_hot:economy"
        else:
            numeric[field] = "scaled_signed_log"
    stat_names = set(catalog["stats"])
    for records in effects.values():
        for record in records:
            if (parameter := record.get("parameter")) is not None:
                stat_names.add(parameter)
    for name in sorted(stat_names):
        field = f"stats.{name}"
        if field in _SMALL_COST_FIELDS:
            numeric[field] = "two_hot:small_cost"
        elif field in _COMBAT_VAL_FIELDS:
            numeric[field] = "two_hot:combat_val"
        elif field in _ECONOMY_FIELDS:
            numeric[field] = "two_hot:economy"
        else:
            numeric[field] = "scaled_signed_log"
    if transforms:
        if unknown := transforms.keys() - numeric.keys():
            raise ValueError(f"Unknown numeric fields: {sorted(unknown)}")
        numeric.update(transforms)
    categories = {key: set(values) for key, values in catalog["categories"].items()}
    page_keys = categories.setdefault("page_key", set())
    for definition in definitions:
        if definition.startswith("EVENT."):
            page_keys.add(f"{definition.removeprefix('EVENT.')}.pages.INITIAL")
    for key, domain in _ENUMS.items():
        categories.setdefault(key, set()).update(domain.split())
    for key in _FLAGS:
        categories[key] = {"true", "false"}

    features = {f"kind:{kind}" for kind in _KINDS}
    for key, values in categories.items():
        features.update(f"cat:{key}:{value}" for value in values | {"?"})
    for field, transform in numeric.items():
        features.add(f"num:{field}")
        features.add(f"state:{field}:zero")
        if field in _NA_NUMERIC_FIELDS:
            features.add(f"state:{field}:na")
        if field in _UNKNOWN_NUMERIC_FIELDS or field.startswith("stats."):
            features.add(f"state:{field}:unknown")
        if transform.startswith("two_hot:"):
            profile = transform.removeprefix("two_hot:")
            if profile not in _TWO_HOT_ANCHORS:
                raise ValueError(f"Unknown two_hot anchor profile {profile!r} for {field}")
            features.update(f"num:{field}:bin:{k}" for k in range(len(_TWO_HOT_ANCHORS[profile])))
    for records in effects.values():
        for record in records:
            features.update(f"effect:{key}:{value}" for key, value in record.items())

    # Zero is reserved for unavailable private definitions. Published entity rows use 1..N.
    symbols = [*(f"def:{key}" for key in definitions), *sorted(features)]
    plan = {
        "game": catalog["game"], "adapter": catalog["adapter"], "rules": catalog["rules"],
        "ids": dict(zip(symbols, range(1, len(symbols) + 1), strict=True)),
        "transforms": numeric,
        "anchors": {name: list(vals) for name, vals in _TWO_HOT_ANCHORS.items()},
        "categories": sorted(categories), "effects": effects,
        "sections": {name: i for i, name in enumerate(SECTIONS)},
        "roles": {name: i for i, name in enumerate(ROLES)},
        "relations": {name: i for i, name in enumerate(RELATIONS)},
        "moves": {name: i for i, name in enumerate(moves)},
        "verbs": {verb: OPERATIONS.index(operation) for verb, operation in NATIVE_OPERATIONS.items()},
        "operations": OPERATIONS,
    }
    payload = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return FrozenVocabulary(hashlib.sha256(payload).hexdigest(), payload, len(symbols) + 1, definitions, moves)


class InstalledVocabulary:
    """Own a shared immutable Rust allocation for the lifetime of the policy."""

    def __init__(self, lib: ct.CDLL, plan: FrozenVocabulary) -> None:
        lib.training_install.argtypes = [ct.c_char_p]
        lib.training_install.restype = ct.c_void_p
        lib.training_error.argtypes = []
        lib.training_error.restype = ct.c_char_p
        lib.training_release.argtypes = [ct.c_void_p]
        lib.training_release.restype = None
        lib.training_inspect.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.training_inspect.restype = ct.c_void_p
        lib.training_free_inspection.argtypes = [ct.c_void_p]
        lib.training_free_inspection.restype = None
        self.lib = lib
        self.plan = plan
        self.ptr = lib.training_install(plan.payload)
        if not self.ptr:
            raise ValueError(lib.training_error().decode())
        finalize(self, lib.training_release, self.ptr)

    @property
    def vocabulary_id(self) -> str:
        return self.plan.vocabulary_id

    @property
    def definitions(self) -> tuple[str, ...]:
        return self.plan.definitions

    @classmethod
    def load(cls, lib: ct.CDLL, repository: Path, fork: Path) -> InstalledVocabulary:
        return cls(lib, compile_vocabulary(native_catalog(lib, fork), reviewed_effects(repository)))

    def inspect(self, record: dict[str, Any]) -> RecipeRows:
        """Diagnostic only. Project one record through the installed native encoder."""
        ptr = self.lib.training_inspect(self.ptr, json.dumps(record, allow_nan=False).encode())
        if not ptr:
            raise ValueError(self.lib.training_error().decode())
        try:
            offsets, ids, weights = json.loads(ct.string_at(ptr))
        finally:
            self.lib.training_free_inspection(ptr)
        return RecipeRows(len(offsets) - 1, np.asarray(offsets, np.uint32), np.asarray(ids, np.uint32),
                          np.asarray(weights, np.float32))
