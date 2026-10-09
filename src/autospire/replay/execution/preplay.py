from copy import deepcopy

import autospire.replay.evidence.preplay as preplay_adapter


class PreplayLifecycle:
    def __init__(self):
        self.pending = None
        self.recovered = []

    def guard_source(self, run):
        if self.pending is not None:
            proof = self.pending["plan"]
            offset = run.index - proof.source_index
            run.check(
                run.current_room is not None
                and run.current_room["s"] == proof.room_sequence
                and run.creature_ledger is not None
                and run.creature_ledger.combat_ref == proof.combat_ref
                and 0 <= offset < len(proof.trace)
                and run.e == proof.trace[offset],
                "preplay crossed recorded completion trace",
            )

    def bind(self, run, proof, before_preplay, before_ledger):
        native_boundary = preplay_adapter.validate_legacy_preplay(
            proof,
            before_preplay,
            run.state,
            before_ledger,
        )
        self.pending = {"plan": proof, "native_boundary": native_boundary}
        run.checks["v6_preplay_submitted"] += 1

    def require_idle(self, run):
        run.check(self.pending is None, "preplay input before recorded completion")

    def prepare_completion(self, run):
        if self.pending is None:
            return None
        proof = self.pending["plan"]
        run.check(
            run.index == proof.completion_index
            and run.played_cursor == proof.played_cursor
            and run.creature_ledger.cursor == self.pending["native_boundary"],
            "preplay recorded completion mismatch",
        )
        return proof, self.pending["native_boundary"]

    def complete(self, run, completion):
        proof, native_boundary = completion
        self.recovered.append(
            {
                "source_sequence": run.e["s"],
                "early_submission_sequence": proof.trace[0]["s"],
                "source_index": proof.source_index,
                "completion_index": proof.completion_index,
                "native_play_cursor": proof.played_cursor,
                "creature_start_cursor": proof.creature_cursor,
                "creature_end_cursor": native_boundary,
                "trace": deepcopy(proof.trace),
                "completed": True,
            }
        )
        self.pending = None
        run.checks["v6_preplay_completed"] += 1
