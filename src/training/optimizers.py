"""MLX parameter-role ownership and schedules counted by committed updates.

``build_optimizers`` returns one optimizer, including when Muon and AdamW are
combined. Call its ``update`` once after each successful accumulated gradient.
Omit frozen leaves from gradients; retain this optimizer across stage changes.
"""

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.layers.linear import Linear
from mlx.optimizers.optimizers import AdamW, MultiOptimizer, Muon, Optimizer
from mlx.optimizers.schedulers import cosine_decay, join_schedules, linear_schedule
from mlx.utils import tree_flatten


def _number(args: argparse.Namespace, name: str) -> float:
    value: object = getattr(args, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _parameters(model: Module, *, trainable: bool = False) -> list[tuple[str, mx.array]]:
    leaves: list[tuple[str, mx.array]] = []
    # MLX returns array trees but does not annotate these methods.
    tree = (model.trainable_parameters() if trainable else model.parameters())  # type: ignore[no-untyped-call]
    tree_flatten(tree, destination=leaves)
    seen: dict[int, str] = {}
    for name, value in leaves:
        previous = seen.get(id(value))
        if previous is not None:
            raise ValueError(f'shared parameter has duplicate paths: {previous}, {name}')
        seen[id(value)] = name
    return leaves


def build_optimizers(model: Module, args: argparse.Namespace, *,
                     output_heads: Sequence[Module] | None = None,
                     total_steps: int | None = None) -> list[Optimizer]:
    """Own each parameter once; only hidden Linear weights use Muon.

    Muon requires explicit output Linear modules, or a model-provided
    ``optimizer_output_heads()``. Ownership includes currently frozen parameters
    so unfreezing does not require rebuilding the optimizer or losing history.
    Shared arrays under multiple paths are rejected instead of updated twice.
    """
    _parameters(model)
    learning_rate, decay = _number(args, 'lr'), _number(args, 'weight_decay')
    if learning_rate < 0 or decay < 0:
        raise ValueError('learning rate and weight decay must be nonnegative')
    schedules = _schedule_specs(args, total_steps) if total_steps is not None else None
    adam_rate = learning_rate if schedules is None else schedules[-1]
    if args.optimizer == 'adamw':
        return [AdamW(adam_rate, weight_decay=decay)]
    if args.optimizer != 'muon':
        raise ValueError(f'unsupported optimizer: {args.optimizer!r}')
    if output_heads is None:
        provider = getattr(model, 'optimizer_output_heads', None)
        if not callable(provider):
            raise TypeError('custom model requires explicit optimizer output heads')
        output_heads = provider()
    if not isinstance(output_heads, Sequence) or any(
            not isinstance(head, Linear) for head in output_heads):
        raise TypeError('optimizer output heads must be a sequence of Linear modules')
    modules: list[tuple[str, Module]] = model.named_modules()  # type: ignore[no-untyped-call]
    module_ids = {id(module) for _, module in modules}
    output_ids = {id(head) for head in output_heads}
    if not output_ids <= module_ids:
        raise ValueError('optimizer output heads must belong to the model')
    hidden_paths = {
        f'{name}.weight' if name else 'weight'
        for name, module in modules if isinstance(module, Linear) and id(module) not in output_ids
    }
    muon_lr, momentum = _number(args, 'muon_lr'), _number(args, 'muon_momentum')
    if muon_lr < 0 or not 0 <= momentum < 1:
        raise ValueError('Muon learning rate must be nonnegative and momentum in [0, 1)')
    muon = Muon(muon_lr if schedules is None else schedules[0], momentum=momentum,
                weight_decay=decay)
    adamw = AdamW(adam_rate, weight_decay=decay)
    return [MultiOptimizer([muon, adamw], [lambda path, _: path in hidden_paths])]


@dataclass(frozen=True)
class LearningRateSchedule:
    """Serializable configuration; ``step`` is the number of completed updates.

    The first update uses step zero. Warmup starts at peak/(warmup+1), reaches
    peak at ``warmup_steps``, and cosine reaches the floor at ``total_steps``.
    Native schedules clamp beyond that boundary. Serialize with ``asdict``;
    optimizer state separately holds the current learning rate and global step.
    """

    peak: float
    total_steps: int
    warmup_steps: int
    min_lr_ratio: float
    kind: str = 'cosine'

    def __post_init__(self) -> None:
        if not math.isfinite(self.peak) or self.peak < 0:
            raise ValueError('schedule peak must be finite and nonnegative')
        if type(self.total_steps) is not int or self.total_steps < 1:
            raise ValueError('total_steps must be a positive integer')
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError('warmup_steps must be in [0, total_steps)')
        if not math.isfinite(self.min_lr_ratio) or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError('min_lr_ratio must be in [0, 1]')
        if self.kind not in {'constant', 'cosine'}:
            raise ValueError(f'unsupported learning-rate schedule: {self.kind!r}')

    def __call__(self, step: mx.array) -> mx.array:
        if self.kind == 'constant':
            return mx.array(self.peak)
        # Native functions reproduce the former LinearLR/SequentialLR boundary
        # convention and clamp at the floor instead of restarting the cosine.
        cosine = cosine_decay(self.peak, self.total_steps - self.warmup_steps,
                              end=self.peak * self.min_lr_ratio)
        if not self.warmup_steps:
            result: mx.array = cosine(step)
            return result
        warmup = linear_schedule(self.peak / (self.warmup_steps + 1), self.peak,
                                 self.warmup_steps)
        result = join_schedules([warmup, cosine], [self.warmup_steps])(step)
        return result


def _children(optimizers: list[Optimizer]) -> list[Optimizer]:
    if len(optimizers) != 1:
        raise ValueError('expected one aggregate optimizer')
    optimizer = optimizers[0]
    if isinstance(optimizer, MultiOptimizer):
        children: list[Optimizer] = optimizer.optimizers
    else:
        children = [optimizer]
    if any(not isinstance(child, (Muon, AdamW)) for child in children):
        raise TypeError('expected native MLX Muon/AdamW optimizers')
    return children


def _schedule_specs(args: argparse.Namespace, total_steps: int) -> list[LearningRateSchedule]:
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError('total_steps must be a positive integer')
    ratio, minimum = _number(args, 'warmup_ratio'), _number(args, 'min_lr_ratio')
    if not 0 <= ratio <= 1:
        raise ValueError('warmup_ratio must be in [0, 1]')
    if not 0 <= minimum <= 1:
        raise ValueError('min_lr_ratio must be in [0, 1]')
    if args.lr_schedule not in {'constant', 'cosine'}:
        raise ValueError(f'unsupported learning-rate schedule: {args.lr_schedule!r}')
    names = ('muon_lr', 'lr') if args.optimizer == 'muon' else ('lr',)
    return [LearningRateSchedule(_number(args, name), total_steps,
                min(math.ceil(total_steps * ratio), total_steps - 1), minimum,
                args.lr_schedule) for name in names]


def build_schedulers(optimizers: list[Optimizer], args: argparse.Namespace,
                     total_steps: int) -> list[LearningRateSchedule]:
    """Describe schedules passed to native constructors by ``build_optimizers``.

    Construct optimizers with ``total_steps`` before assigning saved state. No
    separate schedule step or private scheduler mutation is required: each child
    advances its callable from its checkpointed global update step, including
    updates where that child's gradient tree is empty.
    """
    children = _children(optimizers)
    schedules = _schedule_specs(args, total_steps)
    if len(children) != len(schedules):
        raise ValueError('schedule optimizer ownership differs')
    return schedules


def optimizer_groups(model: Module, optimizers: list[Optimizer]) -> list[dict[str, object]]:
    """Report actual trainable ownership without allocating optimizer leaf state.

    ``parameters`` counts scalar parameters; ``tensors`` counts leaves. Each
    active leaf belongs to exactly one group. Learning rates are those stored in
    native optimizer state (the last applied rate after an update).
    """
    _parameters(model)
    leaves = _parameters(model, trainable=True)
    children = _children(optimizers)
    groups: list[list[tuple[str, mx.array]]] = [[] for _ in children]
    optimizer = optimizers[0]
    for name, value in leaves:
        if isinstance(optimizer, MultiOptimizer):
            for index, predicate in enumerate(optimizer.filters):
                if predicate(name, value):
                    groups[index].append((name, value))
                    break
            else:
                raise ValueError(f'parameter has no optimizer owner: {name}')
        else:
            groups[0].append((name, value))
    return [dict(name='muon' if isinstance(child, Muon) else 'adamw',
                 parameters=sum(value.size for _, value in group), tensors=len(group),
                 learning_rate=float(child.learning_rate),
                 parameter_names=tuple(name for name, _ in group))
            for child, group in zip(children, groups, strict=True)]
