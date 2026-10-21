"""Frozen, source-deduplicated success hints; never change candidate eligibility."""

from pathlib import Path
from typing import Any

from replay.artifacts import DATABASE_NAME, read_json
from replay.package import read_package


def load_successes(batch: Path, engine_identity: str) -> list[dict[str, Any]]:
    rows = read_json(batch / 'status.json')['rows']
    successes: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: str(r.get('package', ''))):
        if row.get('compile_status') != 'complete':
            continue
        package = read_package(Path(row['package']))
        success = package_success(package, engine_identity)
        if success is not None:
            successes.setdefault(success['source_sha256'], success)
    return [successes[key] for key in sorted(successes)]


def package_success(package: dict[str, Any], engine_identity: str) -> dict[str, Any] | None:
    """Extract a hint from an already validated publication."""
    if (package['verification']['identity']['engine'] != engine_identity
            or package['compilation']['status'] not in {'verified_complete', 'executed_complete'}):
        return None
    program = package['program']
    if program['metadata'].get('initialization', {}).get('origin') != 'inferred':
        return None
    return dict(source_sha256=program['metadata']['source']['sha256'],
                character=program['start']['character'].upper(),
                locked_epochs=sorted(program['start']['replay_locked_epochs']))


def discover_successes(parent: Path, engine_identity: str) -> list[dict[str, Any]]:
    """Best-effort warm start from sibling batches, deduplicated across batches."""
    successes: dict[str, dict[str, Any]] = {}
    batches = {path.parent for path in parent.glob(f'*/{DATABASE_NAME}')}
    for batch in sorted(batches):
        try:
            records = load_successes(batch, engine_identity)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # Automatically discovered stale batches are optional hints.
        for record in records:
            successes.setdefault(record['source_sha256'], record)
    return [successes[key] for key in sorted(successes)]


def rank_candidates(candidates: list[tuple[str, ...]], history: list[dict[str, Any]], *,
                    character: str, source_sha256: str, domain: str) -> list[tuple[str, ...]]:
    prefix = character.upper()
    if domain == 'card':
        nodes = {prefix + str(i) + '_EPOCH' for i in (2, 5, 7)}
    elif domain == 'colorless':
        nodes = {f'COLORLESS{i}_EPOCH' for i in range(1, 6)}
    elif domain == 'potion':
        nodes = {prefix + '4_EPOCH', 'POTION1_EPOCH', 'POTION2_EPOCH'}
    elif domain == 'encounter':
        nodes = {f'EVENT{i}_EPOCH' for i in range(1, 4)}
    else:
        nodes = {f'RELIC{i}_EPOCH' for i in range(1, 6)} | {prefix + '3_EPOCH', prefix + '6_EPOCH'}
        if domain == 'initial':
            nodes |= {f'EVENT{i}_EPOCH' for i in range(1, 4)} | {'DARV_EPOCH', 'OROBAS_EPOCH'}
    observed = {r['source_sha256']: frozenset(r['locked_epochs']) & nodes for r in history
                if r['character'] == prefix and r['source_sha256'] != source_sha256}
    # Stable sort preserves the original deterministic tie-breaker.
    return sorted(candidates, key=lambda candidate: -sum(
        value == frozenset(candidate) & nodes for value in observed.values()))
