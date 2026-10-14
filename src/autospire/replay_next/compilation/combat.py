"""Track combat instance identities and bind the recorded combat inputs."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay_next.candidates import CompilationError

if TYPE_CHECKING:
    from autospire.replay_next.compilation.session import SourceCompiler


@dataclass(frozen=True)
class Generation:
    cid: int | None
    kind: str | None


class CombatInputs:
    def __init__(self, session: "SourceCompiler") -> None:
        self.session = session
        self.cards: dict[int, str] = {}
        self.enemies: dict[int, str] = {}
        self.spawns: dict[int, tuple[int, dict[str, Any]]] = {}
        self.active: tuple[Any, ...] | None = None
        self.generated_cursor = 0
        self.generations: list[Generation] = []
        self.card_scope: tuple[str, ...] | str | None = None

    def _sync_card_scope(self) -> None:
        evidence = self.session.executor.frame.get('replay_evidence', {})
        opening = tuple(c['ref'] for c in evidence.get('opening_draw_order', []))
        scope = opening or evidence.get('energy_combat_ref')
        if scope is not None and scope != self.card_scope:
            self.cards.clear()
            self.generations.clear()
            self.generated_cursor = 0
            self.card_scope = scope

    def card_bindings(self, sources: list[dict[str, Any]]) -> dict[int, str]:
        """Prove creation identities on use, then reuse them within this combat."""
        self._sync_card_scope()
        ids = {source['c'] for source in sources if 'c' in source}
        for cid in ids:
            if type(cid) is not int:
                raise CompilationError('invalid source card identity')
            self._bind_generated(cid)
        if ('round' in self.session.executor.frame
                or any(source.get('t') == 'play' for source in sources)
                or any(g.cid in ids for g in self.generations)):
            return self.cards
        return self.session.deck

    def target_index(self, event: dict[str, Any]) -> int:
        cid = event["target_cid"]
        frame = self.session.executor.frame
        if cid not in self.enemies and cid in self.spawns:
            ordinal, source = self.spawns[cid]
            native = frame.get("replay_evidence", {}).get("spawned_enemies", [])
            if ordinal >= len(native):
                raise CompilationError("source spawn lacks native combat evidence")
            enemy = native[ordinal]
            if ((enemy["kind"], enemy["slot"], enemy["hp"], enemy["max_hp"]) != (
                "MONSTER." + source["id"], source["slot"], source["hp"], source["max_hp"]
            ) or enemy["ref"] in self.enemies.values()):
                raise CompilationError("spawned source enemy identity mismatch")
            self.enemies[cid] = enemy["ref"]
        targets = [e for e in frame["autospire"]["enemies"]
                   if e["ref"] == self.enemies.get(cid)]
        if len(targets) != 1:
            raise CompilationError("target identity is missing or ambiguous")
        return int(targets[0]["index"])

    def reset(self) -> None:
        self.cards.clear()
        self.enemies.clear()
        self.spawns.clear()
        self.active = None
        self.generated_cursor = 0
        self.generations.clear()
        self.card_scope = None

    def _bind_generated(self, cid: int) -> None:
        positions = [i for i, source in enumerate(self.generations) if source.cid == cid]
        if not positions:
            return  # Ordinary opening/deck choices use their existing bindings.
        if len(positions) != 1:
            raise CompilationError('duplicate generated source card identity')
        ordinal = positions[0]
        if ordinal < self.generated_cursor:
            return
        generated = self.session.executor.frame.get("replay_evidence", {}).get("generated_cards", [])
        declared = {source.cid for source in self.generations}
        # Opening/reward selections can establish a card without a generate row.
        # Their proven objects are not positions in the source generation stream.
        other_refs = {ref for known, ref in self.cards.items() if known not in declared}
        generated = [card for card in generated if card['ref'] not in other_refs]
        # At a consuming input, an unmatched creation can shift every following
        # same-named instance. Never repair that gap by matching the first name.
        if len(generated) != len(self.generations):
            raise CompilationError('generated source card sequence is not aligned at use')
        pending: dict[int, str] = {}
        for position in range(self.generated_cursor, ordinal + 1):
            source, native = self.generations[position], generated[position]
            if (source.cid is None or source.kind is None or native['kind'] != source.kind
                    or source.cid in pending
                    or source.cid in self.cards and self.cards[source.cid] != native['ref']
                    or any(other != source.cid and ref == native['ref']
                           for other, ref in self.cards.items())
                    or native['ref'] in pending.values()):
                raise CompilationError("generated source card identity mismatch")
            pending[source.cid] = native['ref']
        self.cards.update(pending)
        self.generated_cursor = ordinal + 1

    def open_turn_end_selection(self, index: int) -> bool:
        if self.session.executor.frame['decision'] != 'combat_play':
            return False
        end = self.session.alignment.preparation.selection_end_turns.get(index)
        if end is None or end in self.session.consumed:
            return False
        self.session.action('end_turn', source_index=end)
        self.session.consumed.add(end)
        return True

    def process(self, event: dict[str, Any], index: int) -> bool:
        kind = event["t"]
        frame = self.session.executor.frame
        extension = frame["autospire"]
        if kind == "combat_start":
            identity = tuple(event.get(k) for k in ("act", "floor", "combat_id", "attempt_id"))
            if (self.active is not None or identity in self.session.settled_combats
                    or not isinstance(identity[2], str) or not identity[2]
                    or type(identity[3]) is not int or identity[3] < 0):
                raise CompilationError("source combat identity missing or repeated at combat_start")
            self.active = identity
            self._sync_card_scope()
            if self.card_scope is None:
                self.cards.clear()
                self.generated_cursor = 0
                self.generations.clear()
            self.spawns.clear()
            native = frame.get("replay_evidence", {}).get("opening_enemies")
            if native is None:
                raise CompilationError("missing native opening enemy evidence")
            source = event["enemies"]
            if len(native) != len(source) or any(
                (n["kind"], n["hp"], n["max_hp"]) !=
                ("MONSTER." + s["id"], s["hp"], s["max_hp"])
                for n, s in zip(native, source, strict=True)
            ):
                raise CompilationError("opening enemy identity mismatch")
            self.enemies = {s["cid"]: n["ref"] for s, n in zip(source, native, strict=True)}
        elif kind == "spawn" and event.get("side") == "enemy":
            if self.active is None or (event["act"], event["floor"]) != self.active[:2]:
                raise CompilationError("source spawn outside active combat")
            if event["cid"] in self.enemies or event["cid"] in self.spawns:
                raise CompilationError("spawned source enemy identity mismatch")
            # Turn-end effects can precede the recorded end_turn input. Bind
            # from immutable native creation evidence when a target is used.
            self.spawns[event["cid"]] = (len(self.spawns), event)
        elif kind == "draw_order":
            self._sync_card_scope()
            native = frame.get("replay_evidence", {}).get("opening_draw_order", [])
            if len(native) != len(event["order_c"]):
                raise CompilationError("opening card identity mismatch")
            opening = dict(zip(event["order_c"], (n["ref"] for n in native), strict=True))
            if (len(opening) != len(event['order_c']) or any(
                    cid in self.cards and self.cards[cid] != ref for cid, ref in opening.items())):
                raise CompilationError('opening card identity mismatch')
            self.cards.update(opening)
        elif kind == "generate":
            self._sync_card_scope()
            cid, name = event.get('c'), event.get('id')
            self.generations.append(Generation(cid if type(cid) is int else None,
                'CARD.' + name if isinstance(name, str) else None))
        elif kind == "draw":
            pass  # Draw telemetry supplies no identity needed by player inputs.
        elif kind == "play" and classify_source(event, index).kind == "manual_play":
            bindings = self.card_bindings([event])
            matches = [c for c in extension["cards"] if c["zone"] == "hand"
                       and c["ref"] == bindings.get(event["c"])]
            if len(matches) != 1 or (matches[0]["kind"], matches[0]["upgrade"]) != (
                "CARD." + event["id"], event["up"]
            ):
                raise CompilationError("played source card identity mismatch")
            args = {"card_index": matches[0]["index"]}
            if "target_cid" in event:
                args["target_index"] = self.target_index(event)
            self.session.action("play_card", **args)
        elif kind == "end_turn" and event["side"] == "player":
            if not self.session.alignment.confirm_turn_end(event, frame):
                self.session.action("end_turn")
        elif kind == "orb_passive" and frame["decision"] == "combat_play":
            end = next((i for i in range(index, len(self.session.logs))
                        if self.session.logs[i]["t"] in {"combat_end", "header", "room"}), None)
            tail = self.session.logs[index:end] if end is not None else []
            if (end is not None and self.session.logs[end]["t"] == "combat_end"
                    and tail and all(e["t"] in {"orb_passive", "hit", "death", "power_lost", "block"}
                                     for e in tail)
                    and any(e["t"] == "death" and e.get("killed_by") == event["id"] for e in tail)):
                # Recorder may terminate before it writes end_turn. This is
                # one source-constrained candidate; only the boundary can
                # accept it, and the emitted IR contains the chosen action.
                self.session.budget.consume()
                self.session.action("end_turn")
        else:
            return False
        return True
