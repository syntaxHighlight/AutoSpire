"""Compile recorded player inputs; the engine alone executes game rules."""

import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import z3  # type: ignore[import-untyped]

from autospire.game.engine import ActionRejected
from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay.profiles import replay_profile
from autospire.replay.validation.admission import admit_replay
from autospire.replay_next.budget import Budget
from autospire.replay_next.candidates import CompilationError as CompilationError
from autospire.replay_next.compilation.session import SourceCompiler as SourceCompiler
from autospire.replay_next.execution import Executor
from autospire.replay_next.host import ReplayEngineHost
from autospire.replay_next.ir import FORMAT, validate_program
from autospire.replay_next.preparation import SourcePreparation
from autospire.replay_next.pruning import retained_positions
from autospire.replay_next.recovery import SourceRecovery
from autospire.replay_next.scheduling import Attempt, BuildPlan, Complete, run_attempt, schedule
from autospire.replay_next.source_names import normalize_names
from autospire.replay_next.verification import ReplayMismatch, verify_program


class VerificationError(CompilationError):
    def __init__(self, message: str, failure_kind: str = "nondeterminism") -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


def verification_failure(error: Exception) -> VerificationError:
    kind = "nondeterminism" if isinstance(error, (ReplayMismatch, ActionRejected)) else "infrastructure"
    return VerificationError(f"independent verification failed: {error}", kind)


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
                   backtrack_limit: int = 256, initialization: str = "off",
                   initialization_history: list[dict[str, Any]] | None = None,
                   verify: bool = False, host: ReplayEngineHost | None = None,
                   cache_adjacent: bool = False, probe_cache: Path | str | None = None,
                   replay_evidence_profile: str = "full",
                   replay_wire_profile: str = "full", search_reuse: bool = False) -> dict[str, Any]:
    if type(search_reuse) is not bool:
        raise ValueError("search_reuse must be boolean")
    if replay_wire_profile not in ('full', 'compact_v1'):
        raise ValueError('unsupported replay wire profile')
    if replay_evidence_profile not in ("full", "core_v1"):
        raise ValueError("unsupported replay evidence profile")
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
    if replay_evidence_profile != "full":
        start["replay_evidence_profile"] = replay_evidence_profile
    program: dict[str, Any] = dict(format=FORMAT, metadata=dict(source=dict(
        id=source["run_hash"], sha256=source["sha256"], version=7,
        environment=admission.environment, character=header["character"],
        ascension=header["ascension"], seed=header["seed"],
        player=source.get("player_token"), win_label=source.get("win"))), start=start)
    if initialization == "infer":
        from autospire.replay_next.initialization import infer_initialization

        probe_options: dict[str, Any] = {}
        if probe_cache is not None:
            from autospire.replay_next.artifacts import identities
            from autospire.replay_next.probe_cache import ProbeCache

            effective = identities(engine)
            probe_options['probe_cache'] = ProbeCache(Path(probe_cache),
                {key: effective[key] for key in ('engine', 'environment')})
        if host is not None:
            probe_options['before_probe'] = host.retire_for_probe
        locked, evidence = infer_initialization(logs, start, engine, timeout=timeout, preparation=preparation,
                                                **probe_options)
        if (locked is not None and initialization_history
                and evidence.get('reason') != 'default_with_content_alternatives'):
            from autospire.replay_next.heuristics import rank_candidates

            ranked = rank_candidates([tuple(c) for c in evidence['candidates']], initialization_history,
                                     character=start['character'], source_sha256=source['sha256'], domain='initial')
            locked = list(ranked[0])
            evidence['selected'] = locked
            evidence['ranking'] = 'historical_success_count_v1_excluding_self'
            evidence['ranking_history_sha256'] = hashlib.sha256(
                json.dumps(initialization_history, sort_keys=True).encode()).hexdigest()
            evidence['ranking_samples'] = sum(r['character'] == start['character'].upper()
                and r['source_sha256'] != source['sha256'] for r in initialization_history)
        program['metadata']['initialization'] = dict(evidence, source_sha256=source['sha256'])
        if locked is not None:
            start['replay_locked_epochs'] = locked
    budget = Budget(search_limit, time_budget, started=started)
    # Z3 global AST state changes model ordering across sources in a warm worker.
    # Preserve source-local search sharing while matching a fresh process context.
    crystal_context = z3.Context()
    crystal_searches: dict[Any, Any] = {}
    if backtrack_limit < 0:
        raise ValueError("backtrack_limit must be nonnegative")
    ranks: list[int] = []
    rank = 0
    for index, event in enumerate(logs):
        rank += classify_source(event, index).role in {"input", "choice_result"}
        ranks.append(rank)

    attempt_costs: list[dict[str, Any]] = []
    from autospire.replay_next.search_reuse import SearchReuse

    reuse = (SearchReuse(source['sha256'], engine, dict(wire=replay_wire_profile,
        recovery=recovery, reload_limit=reload_limit)) if search_reuse else None)
    owned_host = (ReplayEngineHost(engine, timeout=timeout, replay_wire_profile=replay_wire_profile)
                  if reuse is not None and host is None else None)
    attempt_host = host or owned_host

    def attempt(plan: BuildPlan) -> Attempt:
        launches, hits = (attempt_host.launches, attempt_host.hits) if attempt_host else (0, 0)
        attempt_started = time.monotonic()
        restores_before = reuse.restores if reuse is not None else 0
        def create() -> SourceCompiler:
            attempt_start = dict(start)
            if plan.locked is not None:
                attempt_start['replay_locked_epochs'] = list(plan.locked)
            selected = (reuse.begin(reason=plan.reason, start=attempt_start, plan=plan.bindings,
                divergence_index=plan.divergence_index, budget=budget, reload_limit=reload_limit)
                if reuse is not None else None)
            if selected is not None and attempt_host is not None:
                attempt_host.retire_idle('search_import_fresh')
            session_options: dict[str, Any] = (dict(host=attempt_host, deadline=budget.started+budget.seconds)
                                               if attempt_host is not None else {})
            executor = Executor(engine, attempt_start, timeout=timeout, retain_observations=False,
                                replay_wire_profile=replay_wire_profile,
                                **session_options)
            try:
                current = SourceCompiler(logs, executor, budget, plan.bindings,
                                      recovery=recovery, reload_limit=reload_limit,
                                      source_recovery=source_recovery, preparation=preparation,
                                      crystal_searches=crystal_searches, crystal_context=crystal_context,
                                      cache_adjacent=cache_adjacent,
                                      search_capture=reuse.capture if reuse is not None else None)
                if selected is not None and reuse is not None:
                    current.resume_index = reuse.restore(current, selected)
                return current
            except BaseException:
                executor.close()
                raise
        result = run_attempt(create)
        if attempt_host is not None:
            attempt_costs.append(dict(seconds=time.monotonic()-attempt_started,
                search_restores=(reuse.restores-restores_before if reuse is not None else 0),
                launches=attempt_host.launches-launches, hits=attempt_host.hits-hits,
                ending=list(attempt_host.events)[-1] if attempt_host.events else None))
        return result

    initial_locked = tuple(start['replay_locked_epochs']) if 'replay_locked_epochs' in start else None
    alternatives = None
    if initial_locked is not None and initialization == 'infer':
        from autospire.replay_next.initialization import (
            content_candidates,
            rank_content_candidates,
            rank_treasure_candidates,
        )

        def alternatives(locked: tuple[str, ...], domain: str) -> list[tuple[str, ...]]:
            candidates = content_candidates(locked, domain, start['character'], evidence.get('candidates', []))
            if initialization_history:
                from autospire.replay_next.heuristics import rank_candidates

                candidates = rank_candidates(candidates, initialization_history,
                    character=start['character'], source_sha256=source['sha256'], domain=domain)
            if domain == 'relic':
                candidates = rank_treasure_candidates(candidates, evidence.get('treasure_positions', []),
                                                      start['character'])
            return rank_content_candidates(candidates, evidence.get('content_support', {}))
    try:
        scheduled = schedule(attempt, budget=budget, ranks=ranks, backtrack_limit=backtrack_limit,
                             locked=initial_locked, alternatives=alternatives)
    finally:
        if reuse is not None:
            reuse.close()
        if owned_host is not None:
            owned_host.close()
    reuse_evidence = (reuse.evidence() if reuse is not None
                      else dict(version='autospire-search-reuse-v1', enabled=False))
    for trace, cost in zip(scheduled.attempts, attempt_costs):
        trace['process_cost'] = cost
    for trace in scheduled.attempts:
        trace['remaining_reloads'] = reload_limit-trace['reloads_after']
    compiler = scheduled.compiler
    program['start'] = compiler.executor.start
    if compiler.crystal_runs:
        program['metadata']['crystal_spheres'] = compiler.crystal_runs
    if initialization == 'infer' and initial_locked is not None:
        program['metadata']['initialization'].update(
            selected=program['start']['replay_locked_epochs'],
            initial_selected=list(initial_locked),
            content_retries=scheduled.initialization_retries)
        if scheduled.initialization_retries:
            program['metadata']['initialization']['reason'] = 'bounded_consumed_object_conflicts'
            program['metadata']['initialization']['content_conflicts'] = scheduled.conflicts
    failure_at = scheduled.at
    backtracks = scheduled.backtracks
    search_failures = scheduled.conflicts
    outcome = scheduled.outcome
    error = 'source_eof' if isinstance(outcome, Complete) else outcome.reason
    failure_kind = None if isinstance(outcome, Complete) else outcome.kind
    if compiler.prefix is None:
        return dict(status="failed", completed_combats=0, error=error, failure_kind=failure_kind, at=compiler.at,
                    search_attempts=budget.used, search_backtracks=backtracks, search_reuse=reuse_evidence,
                search_failures=search_failures, search_trace=scheduled.attempts,
                reload_attempts=budget.reloads, preparation=preparation.evidence(logs),
                    timings=dict(compile=time.monotonic() - started, verification=0))
    program["instructions"] = compiler.instructions[:compiler.prefix.instruction_count]
    program['metadata']['end'] = dict(kind=compiler.end_kind,
                                      at=compiler.instructions[compiler.prefix.instruction_count - 1]
                                      .get('metadata', {}).get('at', compiler.at), reason=error)
    if retained_positions(program['instructions']) != list(range(len(program['instructions']))):
        raise CompilationError('effective path still contains discarded instructions')
    if compiler.discarded_paths:
        program['metadata']['pruning'] = dict(method='owned_source_intervals',
                                              discarded_paths=compiler.discarded_paths)
    compiled_seconds = time.monotonic() - started
    validate_program(program)
    verified = dict(compiler.prefix.execution, digest=compiler.prefix.digest)
    verification_seconds = 0.0
    independently_verified = verify
    if independently_verified:
        verification_started = time.monotonic()
        if host is not None:
            host.retire_idle('independent_verification')
        try:
            verified = verify_program(program, engine, timeout=timeout,
                                      expected_digest=compiler.prefix.digest,
                                      replay_wire_profile=replay_wire_profile,
                                      cache_adjacent=cache_adjacent)
        except Exception as exc:
            raise verification_failure(exc) from exc
        verification_seconds = time.monotonic() - verification_started
    automatic = sum(i['op'] == 'action' and i.get('metadata', {}).get('origin') == 'automatic'
                    for i in program['instructions'])
    return dict(verified, program=program, error=error, failure_kind=failure_kind, failure_at=failure_at,
                native_result=compiler.prefix.native_result,
                external_actions=verified['actions'] - automatic, automatic_actions=automatic,
                status=('verified_' if independently_verified else 'executed_') + ('prefix' if compiler.end_kind == 'prefix' else 'complete'),
                search_attempts=budget.used, search_backtracks=backtracks, search_reuse=reuse_evidence,
                search_failures=search_failures, search_trace=scheduled.attempts,
                reload_attempts=budget.reloads, preparation=preparation.evidence(logs),
                discarded_attempts=compiler.discarded_attempts,
                timings=dict(compile=compiled_seconds, verification=verification_seconds),
                validation=dict(structure=True, native_actions=True, independent_replay=independently_verified))
