"""Bounded ragged execution of independent field-local numeric embeddings."""

from collections.abc import Sequence
from importlib.util import find_spec

import torch
from torch import Tensor, nn

from encoding import number_reference
from encoding.field_storage import FieldBinding, ensure_field_storage, field_binding
from game.numbers import DecimalFeatures, NumberFeatures, SemanticNumberEmbedding

# This bounds real rows (empty fields cost one slot). GPU workspace buckets are
# at most twice that size; no exact row count participates in compatibility.
NUMBER_EMBEDDING_FIELD_SLOTS = 8192

type NumberRequest = tuple[SemanticNumberEmbedding, NumberFeatures | DecimalFeatures]
type NumberGroup = tuple[torch.device, torch.dtype, int | None, int,
                         tuple[tuple[int, ...], ...], int]


def _columns(packed: NumberFeatures | DecimalFeatures) -> tuple[Tensor, ...]:
    if isinstance(packed, NumberFeatures):
        return packed.values, packed.status, packed.quantity
    return packed.status, packed.quantity


def _slice(packed: NumberFeatures | DecimalFeatures, start: int,
           stop: int) -> NumberFeatures | DecimalFeatures:
    return type(packed)(*(value[start:stop] for value in _columns(packed)))


def _project_number_fields(fields: Sequence[NumberRequest]) -> tuple[Tensor, ...]:
    """Fuse compatible ragged fields, preserving each original Parameter owner."""
    from encoding.number_kernel import project_fields
    return project_fields(fields)


def _supports_fusion(requests: Sequence[NumberRequest]) -> bool:
    if not requests:
        return False
    for module, packed in requests:
        first = module.projection[0]
        assert isinstance(first, nn.Linear)
        if (first.weight.device.type != 'mps' or first.weight.dtype != torch.float32
                or packed.quantity.dtype != torch.float32):
            return False
    return (find_spec('tilelang') is not None
            and (not torch.is_autocast_enabled('mps')
                 or torch.get_autocast_dtype('mps') == torch.bfloat16))


def forward_many(requests: Sequence[NumberRequest], *,
                 max_field_slots: int = NUMBER_EMBEDDING_FIELD_SLOTS) -> tuple[Tensor, ...]:
    """Batch different field lengths without sharing learned values or row padding.

    Each oversized field is sliced at the budget. Otherwise whole fields are
    greedily packed together; concatenated rows are mapped to their own weights.
    The GPU implementation uses bounded workspace buckets and runtime offsets.
    """
    if type(max_field_slots) is not int or max_field_slots < 1:
        raise ValueError('number embedding field slots must be a positive integer')
    if not _supports_fusion(requests):
        # Keep the original exact-length groups, vmap/baddbmm arithmetic and
        # chunk boundaries. Replacing this by per-field Linear changes BF16
        # reductions and can change convergence even on CPU FP32 training.
        bindings = [getattr(module, '_shared_field_binding', None) for module, _ in requests]
        shared = bool(requests) and all(isinstance(binding, FieldBinding) for binding in bindings)
        return number_reference.forward_many(requests, max_field_slots=max_field_slots,
                                             shared=shared)
    ensure_field_storage([module for module, _ in requests])
    groups: dict[NumberGroup, list[int]] = {}
    for index, (module, packed) in enumerate(requests):
        first = module.projection[0]
        assert isinstance(first, nn.Linear)
        # Discrete and continuous bucket tables have distinct mathematical rules.
        # Continuous integer/decimal inputs share the same status/quantity layout.
        key: NumberGroup = (first.weight.device, first.weight.dtype,
                            module.discrete_max, first.out_features,
                            (tuple(packed.status.shape[1:]), tuple(packed.quantity.shape[1:])),
                            id(field_binding(module).bank) if isinstance(
                                getattr(module, '_shared_field_binding', None), FieldBinding) else 0)
        groups.setdefault(key, []).append(index)
    outputs: dict[int, list[Tensor]] = {index: [] for index in range(len(requests))}
    for indices in groups.values():
        pending: list[NumberRequest] = []
        owners: list[int] = []
        slots = 0

        def flush() -> None:
            for owner, result in zip(owners, _project_number_fields(tuple(pending)), strict=True):
                outputs[owner].append(result)
            pending.clear()
            owners.clear()

        for index in indices:
            module, packed = requests[index]
            rows = len(packed.status)
            for start in range(0, max(1, rows), max_field_slots):
                count = min(max_field_slots, rows - start)
                cost = max(1, count)
                if pending and slots + cost > max_field_slots:
                    flush()
                    slots = 0
                pending.append((module, _slice(packed, start, start + count)))
                owners.append(index)
                slots += cost
        if pending:
            flush()
    return tuple(parts[0] if len(parts) == 1 else torch.cat(parts)
                 for parts in outputs.values())
