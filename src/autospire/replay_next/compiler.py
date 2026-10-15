"""Compile recorded player inputs; the engine alone executes game rules."""

import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from autospire.game.engine import ActionRejected, EngineError
from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay.profiles import replay_profile
from autospire.replay.validation.admission import admit_replay
from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import BindingError
from autospire.replay_next.candidates import CompilationError as CompilationError
from autospire.replay_next.compilation.session import SourceCompiler as SourceCompiler
from autospire.replay_next.execution import Executor
from autospire.replay_next.ir import FORMAT
from autospire.replay_next.preparation import SourcePreparation
from autospire.replay_next.recovery import SourceRecovery
from autospire.replay_next.source_names import normalize_names
from autospire.replay_next.verification import ReplayMismatch, verify_program


class VerificationError(CompilationError):
    def __init__(self, message: str, failure_kind: str = "nondeterminism") -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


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
                   recovery: bool = True, reload_limit: int = 8,
                   backtrack_limit: int = 256, initialization: str = "off") -> dict[str, Any]:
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
    if initialization not in {"off", "infer"}:
        raise ValueError("unsupported initialization mode")
    preparation = SourcePreparation(logs)
    source_recovery = SourceRecovery(logs)
    reward_mode = source_recovery.needs_rewards
    start = dict(cmd="start_run", character=header["character"].title(),
                 ascension=header["ascension"], seed=header["seed"],
                 first_act=next(e["name"] for e in logs if e["t"] == "act"),
                 unlock_profile="all", replay_evidence=True,
                 replay_checkpoints=True, replay_reconstruction=True,
                 replay_reward_checkpoints=reward_mode)
    program: dict[str, Any] = dict(format=FORMAT, metadata=dict(source=dict(
        id=source["run_hash"], sha256=source["sha256"], version=7,
        environment=admission.environment, character=header["character"],
        ascension=header["ascension"], seed=header["seed"],
        player=source.get("player_token"), win_label=source.get("win"))), start=start)
    if initialization == "infer":
        from autospire.replay_next.initialization import infer_initialization

        locked, evidence = infer_initialization(logs, start, engine, timeout=timeout)
        program['metadata']['initialization'] = dict(evidence, source_sha256=source['sha256'])
        if locked is not None:
            start['replay_locked_epochs'] = locked
    budget = Budget(search_limit, time_budget, started=started)
    if backtrack_limit < 0:
        raise ValueError("backtrack_limit must be nonnegative")
    ranks: list[int] = []
    rank = 0
    for index, event in enumerate(logs):
        rank += classify_source(event, index).role in {"input", "choice_result"}
        ranks.append(rank)

    def attempt(plan: dict[str, int]) -> tuple[SourceCompiler, Exception | None]:
        executor = Executor(engine, start, timeout=timeout, retain_observations=False)
        compiler = SourceCompiler(logs, executor, budget, plan,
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

    plan: dict[str, int] = {}
    best: SourceCompiler | None = None
    backtracks = 0
    search_failures: list[dict[str, Any]] = []
    failure: Exception | None = None
    while True:
        try:
            compiler, failure = attempt(plan)
        except EngineError as exc:
            if best is None:
                raise
            failure = exc
            break
        if compiler.prefix is not None and (best is None or best.prefix is None
                or compiler.prefix.source_index > best.prefix.source_index):
            best = compiler
        if failure is None:
            best = compiler
            break
        if not isinstance(failure, (BindingError, ActionRejected)):
            break  # Infrastructure, protocol and budget errors do not eliminate a candidate.
        eligible = (failure.choice_keys if isinstance(failure, BindingError) else
                    {c.key for c in compiler.choices if c.index == compiler.at['index']})
        search_failures.append(dict(at=dict(compiler.at), reason=str(failure),
                                    choice_keys=sorted(eligible)))
        next_plan = None
        for position in range(len(compiler.choices) - 1, -1, -1):
            choice = compiler.choices[position]
            if ranks[compiler.at['index']] - ranks[choice.index] > backtrack_limit:
                break
            if choice.key not in eligible:
                continue
            selected = compiler.plan[choice.key]
            alternative = choice.options.index(selected) + 1
            if alternative < len(choice.options):
                next_plan = {c.key: compiler.plan[c.key] for c in compiler.choices[:position]}
                next_plan[choice.key] = choice.options[alternative]
                break
        if next_plan is None:
            break
        try:
            budget.consume()
        except BudgetExceeded as exc:
            failure = exc
            break
        plan = next_plan
        backtracks += 1
    failure_at = compiler.at
    if best is not None:
        compiler = best
    error = str(failure) if failure else "source_eof"
    failure_kind = ('budget' if isinstance(failure, BudgetExceeded) else
                    'native_rejection' if isinstance(failure, ActionRejected) else
                    'binding' if isinstance(failure, BindingError) else
                    'source' if isinstance(failure, CompilationError) else
                    'infrastructure' if failure is not None else None)
    if compiler.prefix is None:
        return dict(status="failed", completed_combats=0, error=error, failure_kind=failure_kind, at=compiler.at,
                    search_attempts=budget.used, search_backtracks=backtracks,
                search_failures=search_failures, reload_attempts=budget.reloads, preparation=preparation.evidence(logs),
                    timings=dict(compile=time.monotonic() - started, verification=0))
    program["instructions"] = compiler.instructions[:compiler.prefix.instruction_count]
    program['metadata']['end'] = dict(kind=compiler.end_kind,
                                      at=compiler.instructions[compiler.prefix.instruction_count - 1]
                                      .get('metadata', {}).get('at', compiler.at), reason=error)
    compiled_seconds = time.monotonic() - started
    verification_started = time.monotonic()
    try:
        verified = verify_program(program, engine, timeout=timeout,
                                  expected_digest=compiler.prefix.digest)
    except Exception as exc:
        kind = 'nondeterminism' if isinstance(exc, (ReplayMismatch, ActionRejected)) else 'infrastructure'
        raise VerificationError(f'independent verification failed: {exc}', kind) from exc
    automatic = sum(i['op'] == 'action' and i.get('metadata', {}).get('origin') == 'automatic'
                    for i in program['instructions'])
    return dict(verified, program=program, error=error, failure_kind=failure_kind, failure_at=failure_at,
                native_result=compiler.prefix.native_result,
                external_actions=verified['actions'] - automatic, automatic_actions=automatic,
                status='verified_prefix' if compiler.end_kind == 'prefix' else 'verified_complete',
                search_attempts=budget.used, search_backtracks=backtracks,
                search_failures=search_failures, reload_attempts=budget.reloads, preparation=preparation.evidence(logs),
                discarded_attempts=compiler.discarded_attempts,
                timings=dict(compile=compiled_seconds, verification=time.monotonic() - verification_started),
                validation=dict(structure=True, native_actions=True, independent_replay=True))
