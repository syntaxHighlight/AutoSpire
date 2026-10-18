"""Measure real trajectory storage/loading without training or retaining a corpus.

Read mode deliberately isolates the already-built cache from source preflight RSS;
it is a resource probe, never a source-admission or training entry point.
"""

import argparse
import gc
import gzip
import json
import resource
import time
import tracemalloc
import weakref
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from replay.playback.projection import boundary_projection
from training.data.cache import CachedTrajectories, code_version, read_index
from training.data.dataset import TraceDataset


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('prepare', 'read'), default='read')
    parser.add_argument('--indices', type=int, nargs='+')
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--reuse-validated-precheck', action='store_true')
    parser.add_argument('--compare-compression', action='store_true')
    args = parser.parse_args(argv)
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    source: Path = args.dataset
    report: dict[str, Any] = dict(
        mode=args.mode, purpose='measurement only; no source admission or model-quality claim',
        system_page_cache_cleared=False,
        reading_conditions='first application open / repeated reads; system page cache retained')
    started = time.perf_counter()
    if args.mode == 'prepare':
        validation_version = code_version((
            'replay/playback/projection.py', 'training/data/dataset.py')) if (
                args.reuse_validated_precheck) else None
        prepared = TraceDataset.prepare(source,
            boundary=lambda raw, ascension: boundary_projection(raw, ascension=ascension),
            measurement_only=True, validation_version=validation_version)
        report.update(prepare_seconds=time.perf_counter()-started,
                      source_fingerprint=prepared.fingerprint,
                      reusable_precheck_version=validation_version,
                      trajectory_count=len(prepared.trajectories))
        del prepared
        gc.collect()
    cache = source / '.trace-cache'
    tracemalloc.start()
    entries = tuple(read_index(cache).values())
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    report.update(index_file_bytes=(cache / 'index.json').stat().st_size,
                  index_traced_retained_bytes=retained, index_traced_peak_bytes=peak)
    indices = list(range(len(entries))) if args.indices is None else args.indices
    trajectories = CachedTrajectories(cache, tuple(entries[index] for index in indices))
    details: list[dict[str, Any]] = []
    for index, entry in zip(indices, trajectories.entries, strict=True):
        reads = []
        for repetition in range(args.repetitions):
            read_started = time.perf_counter()
            trajectory = trajectories[len(details)]
            elapsed = time.perf_counter()-read_started
            reference = weakref.ref(trajectory[-1])
            steps = len(trajectory)
            del trajectory
            gc.collect()
            if reference() is not None:
                raise RuntimeError('loader retained a released trajectory')
            reads.append(elapsed)
            print(json.dumps(dict(stage='read', index=index, repetition=repetition,
                                  steps=steps, seconds=elapsed)), flush=True)
        detail: dict[str, Any] = dict(index=index, run_hash=entry.run_hash, steps=entry.steps,
            compressed_bytes=entry.compressed_bytes, uncompressed_bytes=entry.uncompressed_bytes,
            application_read_seconds=reads, released_after_every_read=True)
        if args.compare_compression:
            compression = []
            for level in (1, 6, 9):
                compressor = zlib.compressobj(level, wbits=31)
                compressed = 0
                compression_started = time.perf_counter()
                with gzip.open(cache / entry.filename, 'rb') as stream:
                    while chunk := stream.read(1024 * 1024):
                        compressed += len(compressor.compress(chunk))
                compressed += len(compressor.flush())
                compression.append(dict(level=level, bytes=compressed,
                    seconds=time.perf_counter()-compression_started))
            detail['compression'] = compression
        details.append(detail)
    report.update(trajectories=details, elapsed_seconds=time.perf_counter()-started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitation='source preflight still parses one complete JSON-array trajectory at a time')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
