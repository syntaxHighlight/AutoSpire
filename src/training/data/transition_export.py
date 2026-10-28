"""Export certificates from existing prepared SQL arrays without engine replay."""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from policy.trace_input import PolicyStep
from replay.artifacts import read_bytes
from replay.package import read_package
from replay.source.storage import read_source
from training.data.binary_cache import decode_binary_trajectory_with_orders
from training.data.cache import _read_trajectory
from training.data.sql_cache import _load_sql_entry
from training.data.transitions import certify_prepared, write_transition_sidecar
from training.preprocessing import store
from training.preprocessing.loading import _read


def export_prepared_transitions(directory: Path, output: Path, *,
                                run_hashes: Sequence[str] | None = None,
                                on_progress: Callable[[int, int], None] | None = None
                                ) -> dict[str, Any]:
    """Read a finalized corpus and pinned native packages; publish only the sidecar.

    Selection is explicit for bounded audits. A selected sidecar remains bound to
    the full dataset fingerprint, and consumers must check required membership.
    """
    meta, items = _read(directory)
    successes = [item for item in items if item['state'] == 'succeeded']
    entries = [store.entry_from_item(item) for item in successes]
    fingerprint = hashlib.sha256(store.encode(dict(identity=meta['identity'],
        entries=[entry.to_dict() for entry in entries], vocabulary=meta['vocabulary'])).encode()).hexdigest()
    selected = None if run_hashes is None else set(run_hashes)
    known = {item['run_hash'] for item in successes}
    if selected is not None and (not selected or not selected <= known):
        raise ValueError('selected source is absent from successful prepared trajectories')
    total = len(successes) if selected is None else len(selected)
    if on_progress is not None:
        on_progress(0, total)
    certificates = []
    for item, entry in zip(successes, entries, strict=True):
        if selected is not None and item['run_hash'] not in selected:
            continue
        row = item['row']
        path = Path(row['package'])
        path = path if path.is_absolute() else directory / path
        package_bytes = read_bytes(path)
        if hashlib.sha256(package_bytes).hexdigest() != item['provenance']['package_sha256']:
            raise ValueError(f'package content hash mismatch: {item["run_hash"]}')
        package = read_package(path)
        source = package['program']['metadata']['source']
        if (source['id'] != row['run_hash'] or source['ascension'] != row['ascension']
                or source['sha256'] != row['source']['sha256']
                or hashlib.sha256(source['seed'].encode()).hexdigest() != row['seed_hash']):
            raise ValueError('package source identity mismatch')
        steps: Sequence[PolicyStep]
        if entry.payload_format == 'arrays-v1':
            raw, vocabulary = _load_sql_entry(directory, entry, verify=True)
            if vocabulary is None:
                raise ValueError('unfinalized trajectory vocabulary')
            steps, orders = decode_binary_trajectory_with_orders(raw, vocabulary)
            if len(steps) != entry.steps:
                raise ValueError('array trajectory step count mismatch')
        else:
            from training.preprocessing.loading import _vocabulary

            native, orders = _read_trajectory(directory, entry)
            steps = native
            vocabulary = _vocabulary(meta['vocabulary'])
        certificate = certify_prepared(item, package, steps=steps, orders=orders,
                                       vocabulary=vocabulary)
        # Source journal metadata is audit-only. Its contents never become Scene
        # features or a reward; failure to read it does not change TD eligibility.
        _source_diagnostics(certificate.metadata, row)
        certificates.append(certificate)
        if on_progress is not None:
            on_progress(len(certificates), total)
    write_transition_sidecar(output, certificates, dataset_fingerprint=fingerprint)
    transitions = [t for certificate in certificates for t in certificate.transitions]
    return dict(format='autospire-transition-export-report-v1', output=str(output),
                dataset_fingerprint=fingerprint, trajectories=len(certificates),
                decisions=len(transitions), td_valid=sum(t.td_valid for t in transitions),
                mc_trajectories=sum(c.mc_returns is not None for c in certificates),
                masked_reasons={reason: sum(t.reason == reason for t in transitions)
                                for reason in sorted({t.reason for t in transitions if t.reason})})


def _source_diagnostics(metadata: dict[str, Any], row: dict[str, Any]) -> None:
    import json

    source = row.get('source')
    if not isinstance(source, dict):
        return
    try:
        raw = read_source(source)
    except (OSError, ValueError):
        metadata['source_diagnostics'] = 'unavailable'
        return
    logs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    # Recorder headers repeat on resumed sessions. Preserve the measured counts,
    # rather than equating native IR restores with the player's source reloads.
    headers = sum(log.get('t') == 'header' for log in logs)
    resumes = sum(log.get('t') == 'resume' for log in logs)
    metadata.update(source_reload=max(resumes, headers - 1, 0),
                    source_headers=headers, source_resumes=resumes,
                    source_diagnostics='content-bound-journal')
