"""Bounded vmap execution of independent field-local numeric embeddings."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.func import functional_call, vmap
from torch.nn import functional as F

from game.numbers import PackedDecimal, PackedNumber, SemanticNumberEmbedding

# Bound stacked field rows, including empty fields' parameter stacks. A field
# larger than this limit is sliced; no padding or learned values are cached.
NUMBER_EMBEDDING_FIELD_SLOTS = 8192

type NumberRequest = tuple[SemanticNumberEmbedding, PackedNumber | PackedDecimal]
type NumberGroup = tuple[int, torch.device, torch.dtype, int | None, int,
                         type[PackedNumber] | type[PackedDecimal], tuple[tuple[int, ...], ...]]


def _columns(packed: PackedNumber | PackedDecimal) -> tuple[Tensor, ...]:
    if isinstance(packed, PackedNumber):
        return packed.values, packed.status, packed.digits, packed.sign, packed.quantity
    return packed.status, packed.digits, packed.sign, packed.scale, packed.quantity


class _NumberFeatures(SemanticNumberEmbedding):
    """Reuse the original forward with its final projection replaced by identity.

    This adapter owns no new learned values and does not modify the source
    module. The empty Sequential has the same identity behavior as nn.Identity.
    """

    def __init__(self, source: SemanticNumberEmbedding, indices: Tensor | None) -> None:
        nn.Module.__init__(self)
        self.discrete_max = source.discrete_max
        self.buckets = source.buckets
        self.status = source.status
        boundaries = source.boundaries
        assert isinstance(boundaries, Tensor)
        self.register_buffer('boundaries', boundaries)
        self.register_buffer('_continuous_indices', indices)
        self.projection = nn.Sequential()

    def _continuous_bucket_indices(self, quantity: Tensor) -> Tensor:
        indices = self._continuous_indices
        assert isinstance(indices, Tensor)
        return indices


def _project_number_fields(fields: Sequence[NumberRequest]) -> tuple[Tensor, ...]:
    """Transform the original forward, retaining its sole source of feature rules."""
    if len(fields) == 1:
        module, packed = fields[0]
        return (module(packed),)
    parameter_columns: dict[str, list[Tensor]] = {}
    buffer_columns: dict[str, list[Tensor]] = {}
    for module, _ in fields:
        for name, parameter in module.named_parameters():
            if not name.startswith('projection.'):
                parameter_columns.setdefault(name, []).append(parameter)
        for name, buffer in module.named_buffers():
            buffer_columns.setdefault(name, []).append(buffer)
    parameters = {name: torch.stack(values) for name, values in parameter_columns.items()}
    buffers = {name: torch.stack(values) for name, values in buffer_columns.items()}
    inputs = tuple(torch.stack(values) for values in zip(
        *(_columns(packed) for _, packed in fields), strict=True))
    indices = None
    if fields[0][0].discrete_max is None:
        # The original forward accepts CPU packed values for a device module.
        # Reuse this transfer in its later feature computation as well.
        inputs = (*inputs[:-1], inputs[-1].to(buffers['boundaries'].device))
        # Materialize the scalar column before vmap hides the field dimension.
        # For a one-row field, vmap sees an already-contiguous [1] view even
        # though the physical [fields, 1] column has stride 2. searchsorted
        # would then silently copy it. Its native batched form needs one
        # explicit contiguous column for all fields and supports their own
        # boundaries. Unavailable rows' indices are masked by the original
        # forward, so their unmasked quantity cannot affect outputs or gradients.
        indices = torch.searchsorted(buffers['boundaries'], inputs[-1][..., 0].contiguous())
        buffers['_continuous_indices'] = indices
    template = _NumberFeatures(fields[0][0], indices)
    packed_type = type(fields[0][1])

    def apply(parameters: dict[str, Tensor], buffers: dict[str, Tensor],
              columns: tuple[Tensor, ...]) -> Tensor:
        value = functional_call(template, (parameters, buffers), (packed_type(*columns),), strict=True)
        if not isinstance(value, Tensor):
            raise TypeError('number embedding must return a tensor')
        return value

    features = vmap(apply)(parameters, buffers, inputs)
    first_weights: list[Tensor] = []
    first_biases: list[Tensor] = []
    last_weights: list[Tensor] = []
    last_biases: list[Tensor] = []
    for module, _ in fields:
        first, last = module.projection[0], module.projection[2]
        assert isinstance(first, nn.Linear) and isinstance(last, nn.Linear)
        assert first.bias is not None and last.bias is not None
        first_weights.append(first.weight)
        first_biases.append(first.bias)
        last_weights.append(last.weight)
        last_biases.append(last.bias)
    # Unlike vmap(Linear), baddbmm keeps bias inside the affine operator. Under
    # autocast this matches Linear/addmm's single rounding after adding bias.
    hidden = F.silu(torch.baddbmm(torch.stack(first_biases)[:, None, :], features,
                                  torch.stack(first_weights).transpose(1, 2)))
    result = torch.baddbmm(torch.stack(last_biases)[:, None, :], hidden,
                          torch.stack(last_weights).transpose(1, 2))
    return result.unbind(0)


def forward_many(requests: Sequence[NumberRequest], *,
                 max_field_slots: int = NUMBER_EMBEDDING_FIELD_SLOTS) -> tuple[Tensor, ...]:
    """Run compatible independent fields together with gradients to original weights.

    torch.stack preserves parameter history; stack_module_state would instead
    create detached leaf parameters. Compatibility includes the original forward's
    discrete-bucket branch and packed layout, so feature rules are never copied.
    """
    if type(max_field_slots) is not int or max_field_slots < 1:
        raise ValueError('number embedding field slots must be a positive integer')
    groups: dict[NumberGroup, list[int]] = {}
    for index, (module, packed) in enumerate(requests):
        first = module.projection[0]
        assert isinstance(first, nn.Linear)
        key: NumberGroup = (len(packed.status), first.weight.device, first.weight.dtype,
                            module.discrete_max, first.out_features, type(packed),
                            tuple(tuple(value.shape[1:]) for value in _columns(packed)))
        groups.setdefault(key, []).append(index)
    outputs: dict[int, Tensor] = {}
    for (rows, *_), indices in groups.items():
        fields_per_batch = max(1, max_field_slots // max(1, rows))
        for start in range(0, len(indices), fields_per_batch):
            selected = indices[start:start + fields_per_batch]
            row_limit = max_field_slots // len(selected)
            parts: list[list[Tensor]] = [[] for _ in selected]
            for row_start in range(0, max(1, rows), row_limit):
                fields = [(requests[i][0], type(requests[i][1])(
                    *(value[row_start:row_start + row_limit] for value in _columns(requests[i][1]))))
                          for i in selected]
                for result, value in zip(parts, _project_number_fields(fields), strict=True):
                    result.append(value)
            for index, values in zip(selected, parts, strict=True):
                outputs[index] = values[0] if len(values) == 1 else torch.cat(values)
    return tuple(outputs[index] for index in range(len(requests)))
