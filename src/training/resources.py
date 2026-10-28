"""Sample process/device memory and format terminal resource readings."""

import resource
from collections.abc import Mapping

import torch

from training.process_memory import current_process_memory


def resource_metrics(device: str) -> dict[str, float]:
    import sys

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values = {'resources/process_peak_rss_bytes': float(rss if sys.platform == 'darwin' else rss*1024)}
    values.update({f'resources/process_{key}': float(value)
                   for key, value in current_process_memory().items()})
    if device == 'mps':
        values['resources/mps_allocated_bytes'] = float(torch.mps.current_allocated_memory())
        values['resources/mps_driver_bytes'] = float(torch.mps.driver_allocated_memory())
    elif device == 'cuda':
        values['resources/cuda_allocated_bytes'] = float(torch.cuda.memory_allocated())
    return values


def resource_summary(metrics: Mapping[str, float]) -> dict[str, str]:
    labels = {
        'resources/process_peak_rss_bytes': '主进程峰值 RSS GiB',
        'resources/process_current_rss_bytes': '主进程当前 RSS GiB',
        'resources/process_physical_footprint_bytes': '主进程 footprint GiB',
        'resources/mps_allocated_bytes': 'MPS 张量分配 GiB',
        'resources/mps_driver_bytes': 'MPS 驱动分配 GiB',
    }
    values = {label: f'{metrics[key]/2**30:.2f}' for key, label in labels.items() if key in metrics}
    # TrainingUI keeps previous named metrics. Clear stale "current" readings
    # explicitly if a later native sample is unavailable.
    for key in ('resources/process_current_rss_bytes', 'resources/process_physical_footprint_bytes'):
        values.setdefault(labels[key], '不可用')
    return values


