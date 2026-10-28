"""Bounded update timing and a separate allocator diagnostic update."""

import math
import resource
import statistics
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

type UpdateDetails = dict[str, float | int]


def synchronize(device: str) -> None:
    if device not in {'cpu', 'gpu', 'mps'}:
        raise ValueError(f'unsupported MLX device: {device}')
    import mlx.core as mx

    mx.synchronize()


def time_updates(run: Callable[[], UpdateDetails], *, device: str, warmup: int,
                 steps: int, on_progress: Callable[[int], None] | None = None
                 ) -> tuple[dict[str, Any], UpdateDetails]:
    """Cold is the first warmup, or the first formal sample when warmup is zero."""
    if type(warmup) is not int or warmup < 0 or type(steps) is not int or steps < 1:
        raise ValueError('measurement needs nonnegative warmup and positive steps')

    def timed() -> tuple[float, UpdateDetails]:
        synchronize(device)
        started = time.perf_counter()
        details = run()
        synchronize(device)
        return time.perf_counter() - started, details

    cold, details = timed()
    completed = 1
    if on_progress is not None:
        on_progress(completed)
    for _ in range(max(0, warmup - 1)):
        run()
        synchronize(device)
        completed += 1
        if on_progress is not None:
            on_progress(completed)
    samples = [cold] if warmup == 0 else []
    steady: list[float] = []
    while len(samples) < steps:
        elapsed, details = timed()
        steady.append(elapsed)
        samples.append(elapsed)
        completed += 1
        if on_progress is not None:
            on_progress(completed)
    return dict(cold_seconds=cold, warmup_updates=warmup, measured_updates=steps,
                cold_in_measured_samples=warmup == 0, samples_seconds=samples,
                seconds_median=statistics.median(samples), seconds_min=min(samples),
                seconds_max=max(samples), steady_samples_seconds=steady,
                steady_seconds_median=statistics.median(steady) if steady else None,
                steady_seconds_min=min(steady) if steady else None,
                steady_seconds_max=max(steady) if steady else None,
                scope='Synchronized full optimizer updates; excludes corpus selection, disk I/O, '
                      'checkpoint saves and the separate memory diagnostic update.'), details


def _rss() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


class _MlxSampler:
    """Keep aggregate samples only; sampling never synchronizes the accelerator."""

    def __init__(self, interval_ms: float) -> None:
        self.interval = interval_ms / 1000
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name='mlx-memory-sampler', daemon=True)
        self.count = 0
        self.last_time: float | None = None
        self.gaps_count = 0
        self.gaps_sum = 0.0
        self.gaps_min: float | None = None
        self.gaps_max: float | None = None
        self.errors: dict[str, int] = {}
        self.maximum: dict[str, int] = {}

    def sample(self) -> dict[str, int] | None:
        now = time.perf_counter()
        if self.last_time is not None:
            gap = now - self.last_time
            self.gaps_count += 1
            self.gaps_sum += gap
            self.gaps_min = gap if self.gaps_min is None else min(self.gaps_min, gap)
            self.gaps_max = gap if self.gaps_max is None else max(self.gaps_max, gap)
        self.last_time = now
        try:
            import mlx.core as mx

            values = dict(active_bytes=mx.get_active_memory(), cache_bytes=mx.get_cache_memory())
        except (RuntimeError, OSError) as error:
            message = f'{type(error).__name__}: {error}'
            if message not in self.errors and len(self.errors) >= 8:
                message = 'Additional sampling errors omitted'
            self.errors[message] = self.errors.get(message, 0) + 1
            return None
        self.count += 1
        for name, value in values.items():
            self.maximum[name] = max(self.maximum.get(name, 0), value)
        return values

    def _loop(self) -> None:
        while not self.stop.wait(self.interval):
            self.sample()

    def report(self, initial: dict[str, int] | None,
               final: dict[str, int] | None) -> dict[str, Any]:
        return dict(status='sampling_error' if self.errors else 'complete',
                    method='periodic_mlx_allocator_sampling', requested_interval_ms=self.interval * 1000,
                    sample_count=self.count, sampling_errors=self.errors, initial=initial, final=final,
                    sampled_max_bytes=self.maximum, peak_is_lower_bound=True,
                    actual_gap_seconds=dict(count=self.gaps_count, minimum=self.gaps_min,
                                            maximum=self.gaps_max,
                                            mean=self.gaps_sum / self.gaps_count
                                            if self.gaps_count else None),
                    notes='Samples can miss short peaks; Python/GIL and allocator calls can delay '
                          'sampling. Reported maxima are lower bounds, not exact device peaks.')


def measure_memory(run: Callable[[], UpdateDetails], *, device: str,
                   interval_ms: float) -> dict[str, Any]:
    """Run one additional complete update; never include it in timed samples."""
    if not math.isfinite(interval_ms) or interval_ms <= 0:
        raise ValueError('memory sampling interval must be finite and positive')
    synchronize(device)
    rss_before = _rss()
    result: dict[str, Any] = dict(status='complete', diagnostic_updates=1, included_in_timing=False)
    if device in {'gpu', 'mps'}:
        import mlx.core as mx

        mx.reset_peak_memory()
        sampler = _MlxSampler(interval_ms)
        initial = sampler.sample()
        sampler.thread.start()
        try:
            run()
            synchronize(device)
        finally:
            sampler.stop.set()
            sampler.thread.join()
        final = sampler.sample()
        result['device'] = sampler.report(initial, final)
        result['device']['peak_active_bytes'] = mx.get_peak_memory()
        result['device']['peak_scope'] = ('MLX active allocator peak since diagnostic reset; '
                                          'includes already-live model and optimizer arrays, '
                                          'excludes allocator cache and other process memory.')
        result['status'] = result['device']['status']
    else:
        run()
        result['device'] = dict(method='no_device_allocator_peak')
    result['process_rss'] = dict(lifetime_peak_before_bytes=rss_before,
                                 lifetime_peak_after_bytes=_rss(), isolated_update_peak=False,
                                 notes='Process lifetime RSS high-water mark; includes earlier loads, '
                                       'warmups and timed updates. Not an isolated update peak.')
    return result
