from copy import deepcopy

import autospire.replay.evidence.energy as energy_adapter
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

    def start(self, run):
        if (
            self.pending is None
            and run.potions.power is None
            and not run.potions.explicit_starts
            and run.potions.energy is None
            and run.potions.selection is None
            and run.creature_ledger.opening_bound
            and run.creature_ledger.cursor == len(run.creature_ledger.rows)
            and run.passive_turn.command_ready(run, allow_unresolved_energy=True)
        ):
            proof = preplay_adapter.plan_legacy_preplay(
                run.logs,
                run.index,
                recorder_version=run.recorder_version,
                state=run.state,
                room=run.current_room,
                cards=run.cm,
                enemies=run.em,
            )
            if proof is not None:
                if "energy_history_version" in run.state.get("replay_evidence", {}):
                    energy_adapter.require_energy_idle(run.state)
                before_preplay, before_ledger = run.state, deepcopy(run.creature_ledger)
                run.inputs.submit_manual_play(
                    run,
                    proof.trace[-1],
                    proof.completion_index,
                    source_sequence=proof.trace[-1]["s"],
                )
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
