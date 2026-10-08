"""Replay-only receipt for adjacent repeated navigation of a completed event."""

from dataclasses import dataclass

from autospire.game.actions import ActionSpace


@dataclass
class CompletedEventNavigation:
    room_sequence: int
    last_sequence: int
    last_index: int
    action_count: int
    revision: str
    outcome: dict
    proof: dict

    @staticmethod
    def source_outcome(event):
        return {k: v for k, v in event.items() if k not in {"s", "ms"}}

    @classmethod
    def capture(cls, room, event, index, history, state, proof):
        return cls(
            room_sequence=room["s"],
            last_sequence=event["s"],
            last_index=index,
            action_count=len(history),
            revision=ActionSpace.from_response(state).revision,
            outcome=cls.source_outcome(event),
            proof=dict(proof),
        )

    def repeat(self, *, recorder_version, room, event, index, logs, state, history):
        """Advance only a proven adjacent duplicate, without a native action."""
        if not (
            recorder_version == 6
            and event.get("option_id") == "PROCEED"
            and state["decision"] == "map_select"
            and not state["autospire"].get("rewards")
            and not state["autospire"].get("prompt")
            and room is not None
            and room["s"] == self.room_sequence
            and index == self.last_index + 1
            and logs[index - 1]["s"] == self.last_sequence
            and len(history) == self.action_count
            and ActionSpace.from_response(state).revision == self.revision
            and self.source_outcome(event) == self.outcome
        ):
            return None
        proof = {
            **self.proof,
            "sequence": event["s"],
            "origin": "v6_repeated_completed_event_navigation",
            "first_navigation_sequence": self.proof["sequence"],
        }
        self.last_sequence = event["s"]
        self.last_index = index
        return proof
