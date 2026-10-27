"""Parameter ownership and schedules for imitation optimizer updates."""

import argparse
import math
from collections.abc import Sequence

import torch

from policy.scene_trace import SceneTracePolicy


def build_optimizers(model: torch.nn.Module, args: argparse.Namespace, *,
                     output_heads: Sequence[torch.nn.Module] | None = None,
                     ) -> list[torch.optim.Optimizer]:
    """Muon handles hidden linear weights; AdamW handles embeddings and output heads."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adamw":
        return [torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)]
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("Muon requires a PyTorch version with torch.optim.Muon; use uv sync")
    # Select by module role, not ndim alone: embeddings are also matrices.
    if output_heads is None:
        if not isinstance(model, SceneTracePolicy):
            raise TypeError('custom model requires explicit optimizer output heads')
        output_heads = (model.action_head.score_query, model.action_head.score_key,
                        model.value_head.output)
        if model.flow_head is not None:
            output_heads = (*output_heads, model.flow_head.output)
    output_ids = {id(module) for module in output_heads}
    hidden_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear) and id(module) not in output_ids
    }
    hidden_ids.update(id(module.in_proj_weight) for module in model.modules()
                      if isinstance(module, torch.nn.MultiheadAttention)
                      and module.in_proj_weight is not None)
    hidden = [p for p in parameters if id(p) in hidden_ids]
    other = [p for p in parameters if id(p) not in hidden_ids]
    return [
        torch.optim.Muon(
            hidden, lr=args.muon_lr, momentum=args.muon_momentum,
            weight_decay=args.weight_decay, adjust_lr_fn=args.muon_adjust_lr_fn,
        ),
        torch.optim.AdamW(other, lr=args.lr, weight_decay=args.weight_decay),
    ]


def build_schedulers(optimizers: list[torch.optim.Optimizer], args: argparse.Namespace,
                     total_steps: int) -> list[torch.optim.lr_scheduler.LRScheduler]:
    """Native PyTorch schedules, advanced once per completed optimizer update."""
    if args.lr_schedule == "constant":
        return []
    warmup_steps = min(math.ceil(total_steps * args.warmup_ratio), total_steps - 1)
    schedulers: list[torch.optim.lr_scheduler.LRScheduler] = []
    for optimizer in optimizers:
        peak_lr = optimizer.param_groups[0]["lr"]
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps - warmup_steps,
            eta_min=peak_lr * args.min_lr_ratio,
        )
        if warmup_steps:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1 / (warmup_steps + 1),
                end_factor=1.0, total_iters=warmup_steps,
            )
            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps],
            )
        else:
            scheduler = cosine
        schedulers.append(scheduler)
    return schedulers
