"""Shared numeric storage with the original independently optimized leaf parameters.

Banks are ordinary tensors, never registered Parameters or optimizer entries.
Only initialization, device/dtype conversion and loading can rebuild storage.
Forward exposes views; a small autograd bridge routes gradients to active leaves.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor, nn

from game.numbers import SemanticNumberEmbedding


def numeric_layout(width: int, buckets: int) -> tuple[int, int, int, int, int, int, int]:
    bucket = 12
    boundaries = bucket + buckets * 8
    first = boundaries + 22
    first_bias = first + width * 14
    last = first_bias + width
    last_bias = last + width * width
    return bucket, boundaries, first, first_bias, last, last_bias, last_bias + width


@dataclass(frozen=True)
class ParameterSlice:
    start: int
    stop: int
    shape: torch.Size


class _Context(Protocol):
    slices: tuple[ParameterSlice, ...]


class _ActiveParameters(torch.autograd.Function):
    @staticmethod
    def forward(ctx: _Context, values: Tensor, slices: tuple[ParameterSlice, ...],
                *parameters: Tensor) -> Tensor:
        ctx.slices = slices
        return values.view_as(values)

    @staticmethod
    def backward(ctx: _Context, gradient: Tensor) -> tuple[None, None, *tuple[Tensor, ...]]:
        return None, None, *(gradient[part.start:part.stop].view(part.shape)
                             for part in ctx.slices)


@dataclass
class FieldBank:
    """Parameter-major flat storage with a fixed logical field capacity.

    Each parameter column stores all fields consecutively. CPU vmap can flatten
    the embedding tables without cloning weights; Metal reads the same offsets.
    Individual logical leaves always retain their original contiguous shape.
    """

    values: Tensor
    capacity: int
    modules: tuple[SemanticNumberEmbedding, ...]
    columns: dict[str, tuple[int, int, torch.Size]]

    def active_values(self, modules: Sequence[SemanticNumberEmbedding]) -> Tensor:
        parameters: list[Tensor] = []
        slices: list[ParameterSlice] = []
        for module in dict.fromkeys(modules):
            binding = field_binding(module)
            for name, parameter in module.named_parameters():
                start, stop, shape = self.columns[name]
                offset = start * self.capacity + binding.row * (stop - start)
                slices.append(ParameterSlice(offset, offset + stop - start, shape))
                parameters.append(parameter)
        result = _ActiveParameters.apply(self.values, tuple(slices), *parameters)
        if not isinstance(result, Tensor):
            raise TypeError('field storage must return a tensor')
        return result

    def views(self, modules: Sequence[SemanticNumberEmbedding]) -> tuple[
        dict[str, Tensor], dict[str, Tensor],
    ]:
        """Return a consecutive row range with no parameter gathering or copying."""
        rows = [field_binding(module).row for module in modules]
        if rows != list(range(rows[0], rows[0] + len(rows))):
            raise ValueError('shared field views require consecutive bank rows')
        values = self.active_values(modules)
        parameters: dict[str, Tensor] = {}
        buffers: dict[str, Tensor] = {}
        for name, (start, stop, shape) in self.columns.items():
            destination = buffers if name == 'boundaries' else parameters
            destination[name] = values[start * self.capacity:stop * self.capacity].view(
                self.capacity, *shape)[rows[0]:rows[0] + len(rows)]
        return parameters, buffers


@dataclass(frozen=True)
class FieldBinding:
    storage: 'FieldParameterStorage'
    bank: FieldBank
    row: int


def field_binding(module: SemanticNumberEmbedding) -> FieldBinding:
    binding = getattr(module, '_shared_field_binding', None)
    if not isinstance(binding, FieldBinding):
        raise ValueError('numeric field is not bound to shared storage')
    return binding


class FieldParameterStorage:
    """Bind compatible numeric modules without replacing their logical leaves."""

    def __init__(self, modules: Sequence[SemanticNumberEmbedding]) -> None:
        self.modules = tuple(dict.fromkeys(modules))
        self.banks: tuple[FieldBank, ...] = ()
        self.rebuild()

    def rebuild(self) -> None:
        groups: dict[tuple[torch.device, torch.dtype, int, int],
                     list[SemanticNumberEmbedding]] = {}
        for module in self.modules:
            projection = module.projection[0]
            assert isinstance(projection, nn.Linear)
            key = (projection.weight.device, projection.weight.dtype, projection.out_features,
                   module.buckets.num_embeddings)
            groups.setdefault(key, []).append(module)
        banks: list[FieldBank] = []
        for (device, dtype, width, buckets), members in groups.items():
            bucket, boundaries, first, first_bias, last, last_bias, count = numeric_layout(
                width, buckets)
            starts = (0, bucket, boundaries, first, first_bias, last, last_bias, count)
            names = ('status.weight', 'buckets.weight', 'boundaries', 'projection.0.weight',
                     'projection.0.bias', 'projection.2.weight', 'projection.2.bias')
            exemplar: dict[str, Tensor] = dict(members[0].named_parameters())
            exemplar_boundaries = members[0].boundaries
            assert isinstance(exemplar_boundaries, Tensor)
            exemplar['boundaries'] = exemplar_boundaries
            columns = {name: (start, stop, exemplar[name].shape)
                       for name, start, stop in zip(names, starts[:-1], starts[1:], strict=True)}
            # The fixed group capacity also bounds the fused kernel's field axis.
            capacity = 1 << (max(1, len(members)) - 1).bit_length()
            values = torch.zeros(capacity * count, device=device, dtype=dtype)
            bank = FieldBank(values, capacity, tuple(members), columns)
            for row, module in enumerate(members):
                tensors: dict[str, Tensor] = dict(module.named_parameters())
                module_boundaries = module.boundaries
                assert isinstance(module_boundaries, Tensor)
                tensors['boundaries'] = module_boundaries
                for name, tensor in tensors.items():
                    start, stop, shape = columns[name]
                    offset = start * capacity + row * (stop - start)
                    view = values[offset:offset + stop - start].view(shape)
                    with torch.no_grad():
                        view.copy_(tensor)
                    tensor.data = view
                setattr(module, '_shared_field_binding', FieldBinding(self, bank, row))
            banks.append(bank)
        self.banks = tuple(banks)


def ensure_field_storage(modules: Sequence[SemanticNumberEmbedding]) -> None:
    """Bind standalone fields once; production owners bind their full set at init."""
    missing: list[SemanticNumberEmbedding] = []
    for module in modules:
        binding = getattr(module, '_shared_field_binding', None)
        if not isinstance(binding, FieldBinding):
            missing.append(module)
    if missing:
        FieldParameterStorage(missing)
