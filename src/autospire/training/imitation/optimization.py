"""Parameter ownership and schedules for imitation optimizer updates."""

import math

import torch

from autospire.encoding.tensors import collate


def build_optimizers(model, args):
    """Muon handles hidden linear weights; AdamW handles embeddings and output heads."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adamw":
        return [torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)]
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("Muon requires a PyTorch version with torch.optim.Muon; use uv sync")
    # Select by module role, not ndim alone: embeddings are also matrices.
    output_heads = {id(model.pointer_query), id(model.pointer_key), id(model.symbol_head)}
    hidden_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear) and id(module) not in output_heads
    }
    hidden = [p for p in parameters if id(p) in hidden_ids]
    other = [p for p in parameters if id(p) not in hidden_ids]
    return [
        torch.optim.Muon(
            hidden, lr=args.muon_lr, momentum=args.muon_momentum,
            weight_decay=args.weight_decay, adjust_lr_fn=args.muon_adjust_lr_fn,
        ),
        torch.optim.AdamW(other, lr=args.lr, weight_decay=args.weight_decay),
    ]


def build_schedulers(optimizers, args, total_steps):
    """Native PyTorch schedules, advanced once per completed optimizer update."""
    if args.lr_schedule == "constant":
        return []
    warmup_steps = min(math.ceil(total_steps * args.warmup_ratio), total_steps - 1)
    schedulers = []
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
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps],
            )
        else:
            scheduler = cosine
        schedulers.append(scheduler)
    return schedulers


def update(model, optimizers, observations, spaces, actions, device, *, diagnostics=False):
    """Complete one update; capture diagnostics against the same pre-clip gradients."""
    batch = collate(observations, model.vocabulary).to(device)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss = model.loss(model.encode(batch), spaces, actions)
    loss.backward()
    module_grads = {}
    watched = {}
    if diagnostics:
        for name, module in model.named_children():
            norms = [p.grad.detach().norm().square() for p in module.parameters()
                     if p.grad is not None]
            if norms:
                module_grads["gradient/" + name] = torch.stack(norms).sum().sqrt().item()
            parameter = next((p for p in module.parameters() if p.grad is not None), None)
            if parameter is not None:
                watched[name] = (parameter, parameter.detach().clone())
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for optimizer in optimizers:
        optimizer.step()
    for name, (parameter, before) in watched.items():
        module_grads["update_ratio_sample/" + name] = (
            (parameter.detach() - before).norm() / before.norm().clamp_min(1e-12)
        ).item()
    return loss.item(), float(grad_norm), module_grads
