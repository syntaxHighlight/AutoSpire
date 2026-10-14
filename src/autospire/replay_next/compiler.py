"""Compile recorded player inputs; the engine alone executes game rules."""

import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from autospire.game.automatic import AUTOMATIC_POLICY_VERSION
from autospire.game.engine import EngineError
from autospire.replay.profiles import replay_profile
from autospire.replay.validation.admission import admit_replay
from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import ChoiceRequired
from autospire.replay_next.candidates import CompilationError as CompilationError
from autospire.replay_next.compilation.session import SourceCompiler as SourceCompiler
from autospire.replay_next.preparation import SourcePreparation
from autospire.replay_next.recovery import SourceRecovery
from autospire.replay_next.runtime import Executor, ReplayError, replay_program
from autospire.replay_next.schema import FORMAT
from autospire.replay_next.source_names import normalize_names


class VerificationError(CompilationError):
    pass


def has_rune_identifier(value: Any) -> bool:
    if isinstance(value, str):
        return re.fullmatch(r"[A-Z][A-Z0-9_]*_RUNE", value.rsplit(".", 1)[-1]) is not None
    if isinstance(value, dict):
        return any(has_rune_identifier(child) for child in value.values())
    if isinstance(value, list):
        return any(has_rune_identifier(child) for child in value)
    return False


def compile_replay(source: dict[str, Any], engine: Path, *, timeout: float = 30,
                   search_limit: int = 32, time_budget: float = 180,
                   recovery: bool = True, reload_limit: int = 8) -> dict[str, Any]:
    started = time.monotonic()
    data = gzip.decompress(Path(source["path"]).read_bytes())
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise CompilationError("source hash mismatch")
    logs = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(e.get("replay_version") != 7 for e in logs if e.get("t") == "header"):
        raise CompilationError("unsupported_recorder_version: v7 required")
    if has_rune_identifier(logs):
        raise CompilationError("unsupported_mod_identifier: _RUNE")
    logs = normalize_names(logs, engine)
    admission = admit_replay(logs, source.get("build_id"))
    if admission.reason:
        raise CompilationError(admission.reason)
    header = logs[0]
    if any(any(e.get(k) != header.get(k) for k in ("character", "seed", "ascension"))
           for e in logs if e["t"] == "header"):
        raise CompilationError("source run identity changes between headers")
    profile = replay_profile(source)
    if profile["unlock_profile"] != "all":
        raise CompilationError("unsupported unlock profile")
    preparation = SourcePreparation(logs)
    source_recovery = SourceRecovery(logs)
    reward_mode = source_recovery.needs_rewards
    start = dict(cmd="start_run", character=header["character"].title(),
                 ascension=header["ascension"], seed=header["seed"],
                 first_act=next(e["name"] for e in logs if e["t"] == "act"),
                 unlock_profile="all", replay_evidence=True,
                 replay_checkpoints=True, replay_reconstruction=True,
                 replay_reward_checkpoints=reward_mode)
    program: dict[str, Any] = dict(format=FORMAT, automatic_policy=AUTOMATIC_POLICY_VERSION, source=dict(
        id=source["run_hash"], sha256=source["sha256"], version=7,
        environment=admission.environment, character=header["character"],
        ascension=header["ascension"], seed=header["seed"],
        player=source.get("player_token"), win_label=source.get("win")), start=start)
    budget = Budget(search_limit, time_budget)

    def attempt(plan: dict[str, int], proof_after: int | None = None) -> tuple[SourceCompiler, Exception | None]:
        executor = Executor(engine, start, timeout=timeout, retain_observations=False)
        compiler = SourceCompiler(logs, executor, budget, plan, proof_after,
                                  recovery=recovery, reload_limit=reload_limit,
                                  source_recovery=source_recovery, preparation=preparation)
        failure: Exception | None = None
        try:
            resume_index = 0
            while True:
                try:
                    compiler.run(resume_index)
                    break
                except (ValueError, EngineError) as exc:
                    resume = compiler.abandoned_resume(exc)
                    if resume is None:
                        failure = exc
                        break
                    resume_index = resume
        finally:
            executor.close()
        return compiler, failure

    def resolve(choice: ChoiceRequired, plan: dict[str, int]) -> dict[str, int]:
        pending = [plan | {choice.key: option} for option in reversed(choice.options)]
        while pending:
            budget.consume()
            candidate = pending.pop()
            trial, failure = attempt(candidate, choice.index)
            if isinstance(failure, BudgetExceeded):
                raise failure
            if trial.prefix and trial.prefix.source_index > choice.index:
                # Any source-compatible, replayable path is useful. Fix the
                # first successful plan; uniqueness/equivalence of other paths
                # is not required. Publication still independently replays IR.
                return candidate
            elif isinstance(failure, ChoiceRequired):
                # Explore joint choices under the same budget. An unresolved
                # nested choice must not silently eliminate its parent branch.
                pending.extend(candidate | {failure.key: option}
                               for option in reversed(failure.options))
        raise CompilationError("no_verified_candidate: " + choice.key +
                               " (no candidate reaches a source checkpoint)")

    plan: dict[str, int] = {}
    while True:
        compiler, failure = attempt(plan)
        if not isinstance(failure, ChoiceRequired):
            break
        try:
            plan = resolve(failure, plan)
        except (CompilationError, BudgetExceeded) as exc:
            failure = exc
            break
    error = str(failure) if failure else "source_eof"
    if compiler.prefix is None:
        return dict(status="failed", completed_combats=0, error=error, at=compiler.at,
                    search_attempts=budget.used, preparation=preparation.evidence(logs),
                    timings=dict(compile=time.monotonic() - started, verification=0))
    program["instructions"] = compiler.instructions[:compiler.prefix.instruction_count]
    program["end"] = dict(kind=compiler.end_kind, at=program["instructions"][-1]["at"], reason=error)
    compiled_seconds = time.monotonic() - started
    verification_started = time.monotonic()
    failure_at = compiler.at
    while True:
        try:
            verified = replay_program(program, engine, timeout=timeout, retain_observations=False)
            break
        except ReplayError as exc:
            earlier = [p for p in compiler.prefixes
                       if p.instruction_count <= exc.verified_instructions
                       and p.instruction_count < compiler.prefix.instruction_count]
            if not earlier:
                raise VerificationError(f"independent verification failed: {exc}") from exc
            # Retain only an actual source boundary, then replay that shorter IR
            # afresh. Runtime never accepts or hides a failed action guard.
            compiler.prefix = earlier[-1]
            compiler.end_kind = "prefix"
            error = f"independent verification stopped: {exc}"
            failure_at = exc.at
            program["instructions"] = compiler.instructions[:compiler.prefix.instruction_count]
            program["end"] = dict(kind="prefix", at=program["instructions"][-1]["at"], reason=error)
        except Exception as exc:
            raise VerificationError(f"independent verification failed: {exc}") from exc
    if verified["digest"] != compiler.prefix.digest:
        raise VerificationError("fresh replay digest mismatch")
    return dict(verified, program=program, error=error, failure_at=failure_at,
                status="verified_prefix" if compiler.end_kind == "prefix" else "verified_complete",
                search_attempts=budget.used, preparation=preparation.evidence(logs),
                discarded_attempts=[a for a in compiler.discarded_attempts
                                    if any(i['op'] == 'restore' and i['at'] == a['reload']
                                           for i in program['instructions'])],
                timings=dict(compile=compiled_seconds, verification=time.monotonic() - verification_started),
                validation=dict(structure=True, native_actions=True, source_checkpoints=True,
                                independent_replay=True))
