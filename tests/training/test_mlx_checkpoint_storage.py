"""The MLX checkpoint storage boundary preserves resumable state without pickle."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import mlx.core as mx
import pytest
from mlx.nn.layers.base import Module
from mlx.nn.layers.linear import Linear
from mlx.nn.utils import value_and_grad
from mlx.optimizers.optimizers import AdamW, MultiOptimizer, Optimizer

from training.mlx_checkpoint_storage import load, save


def test_round_trip_preserves_nested_state_and_array_dtypes(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    state: dict[str, object] = {
        'model': {'weight': mx.array([[1.25, -2.5]], dtype=mx.float32)},
        'target': [mx.array([0.5, -0.25], dtype=mx.bfloat16), {}],
        'rng': mx.random.key(17),
        'counts': MappingProxyType({'parameter': mx.array(2**32 - 1, dtype=mx.uint32)}),
        'progress': (None, True, False, 123, -7, 2.5, '场景', [], ()),
    }

    save(checkpoint, MappingProxyType(state))
    restored = load(checkpoint)

    model = restored['model']
    target = restored['target']
    assert isinstance(model, dict)
    assert isinstance(target, list)
    assert isinstance(model['weight'], mx.array)
    assert model['weight'].dtype == mx.float32
    assert model['weight'].tolist() == [[1.25, -2.5]]
    assert isinstance(target[0], mx.array)
    assert target[0].dtype == mx.bfloat16
    assert target[0].tolist() == [0.5, -0.25]
    assert target[1] == {}
    rng = restored['rng']
    assert isinstance(rng, mx.array)
    assert rng.dtype == mx.uint32
    assert rng.tolist() == [0, 17]
    counts = restored['counts']
    assert isinstance(counts, dict)
    assert isinstance(counts['parameter'], mx.array)
    assert counts['parameter'].dtype == mx.uint32
    assert int(counts['parameter']) == 2**32 - 1
    assert restored['progress'] == (None, True, False, 123, -7, 2.5, '场景', [], ())


def test_foreign_file_and_foreign_safetensors_are_rejected(tmp_path: Path) -> None:
    old_checkpoint = tmp_path / 'old.pt'
    old_checkpoint.write_bytes(b'PK\x03\x04old torch checkpoint')
    foreign = tmp_path / 'foreign.safetensors'
    mx.save_safetensors(foreign, {'weight': mx.array([1.])})

    for path in (old_checkpoint, foreign):
        with pytest.raises(ValueError, match='invalid or incompatible MLX checkpoint'):
            load(path)


class MiniatureModel(Module):
    def __init__(self) -> None:
        # MLX 0.32.4 does not annotate the base constructor.
        super().__init__()  # type: ignore[no-untyped-call]
        self.layers = [Linear(2, 3), Linear(3, 1)]

    def __call__(self, inputs: mx.array) -> mx.array:
        return self.layers[1](mx.tanh(self.layers[0](inputs)))


def _optimizer(multiple: bool) -> Optimizer:
    first = AdamW(learning_rate=0.01, bias_correction=True)
    if not multiple:
        return first
    return MultiOptimizer([first, AdamW(learning_rate=0.02, bias_correction=True)],
                          filters=[lambda name, _: name.endswith('weight')])


def _parameters(model: MiniatureModel) -> dict[str, object]:
    # MLX's public parameter tree is unannotated; validate it at the boundary.
    parameters: object = model.parameters()  # type: ignore[no-untyped-call]
    assert isinstance(parameters, dict)
    return {name: value for name, value in parameters.items()}


def _step(model: MiniatureModel, optimizer: Optimizer, key: mx.array) -> tuple[mx.array, mx.array]:
    next_key, sample_key = mx.random.split(key)
    inputs = mx.random.normal((4, 2), key=sample_key)
    targets = mx.array([[0.25], [-0.5], [0.75], [1.]])

    def loss(online: MiniatureModel) -> mx.array:
        return mx.mean(mx.square(online(inputs) - targets))

    objective, gradients = value_and_grad(model, loss)(model)
    optimizer.update(model, gradients)
    mx.eval(objective, _parameters(model), optimizer.state)
    return objective, next_key


def _assert_same_tree(expected: object, actual: object) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, mx.array):
        assert isinstance(actual, mx.array)
        assert expected.dtype == actual.dtype
        assert expected.shape == actual.shape
        assert bool(mx.array_equal(expected, actual))
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert expected.keys() == actual.keys()
        for name in expected:
            _assert_same_tree(expected[name], actual[name])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple))
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual, strict=True):
            _assert_same_tree(left, right)
    else:
        assert expected == actual


@pytest.mark.parametrize('multiple', [False, True], ids=['adamw', 'multi-optimizer'])
def test_restored_model_optimizer_and_rng_match_uninterrupted_next_update(
    tmp_path: Path, multiple: bool,
) -> None:
    mx.random.seed(41)
    model = MiniatureModel()
    optimizer = _optimizer(multiple)
    _, key = _step(model, optimizer, mx.random.key(19))
    checkpoint = tmp_path / 'update-1.safetensors'
    save(checkpoint, {'model': _parameters(model), 'optimizer': optimizer.state, 'rng': key})

    expected_loss, expected_key = _step(model, optimizer, key)
    mx.random.seed(71)
    restored_model = MiniatureModel()
    restored_optimizer = _optimizer(multiple)
    restored = load(checkpoint)
    saved_model, saved_optimizer, saved_key = restored['model'], restored['optimizer'], restored['rng']
    assert isinstance(saved_model, dict)
    assert isinstance(saved_optimizer, dict)
    assert isinstance(saved_key, mx.array)
    restored_model.update(saved_model)
    restored_optimizer.state = saved_optimizer
    actual_loss, actual_key = _step(restored_model, restored_optimizer, saved_key)

    _assert_same_tree(expected_loss, actual_loss)
    _assert_same_tree(_parameters(model), _parameters(restored_model))
    _assert_same_tree(optimizer.state, restored_optimizer.state)
    _assert_same_tree(expected_key, actual_key)


@pytest.mark.parametrize('bad_value', [object(), float('nan'), float('inf'), {1: 'bad key'}])
def test_unsupported_state_cannot_replace_committed_checkpoint(
    tmp_path: Path, bad_value: object,
) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'committed': 3})
    committed = checkpoint.read_bytes()

    with pytest.raises(ValueError):
        save(checkpoint, {'unsupported': bad_value})

    assert checkpoint.read_bytes() == committed
    assert load(checkpoint) == {'committed': 3}
    assert [path.name for path in tmp_path.iterdir()] == ['latest.safetensors']


def test_serializer_failure_cleans_temporary_and_retains_committed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'committed': 3})
    committed = checkpoint.read_bytes()

    def fail_serialization(file: object, arrays: Mapping[str, mx.array],
                           metadata: Mapping[str, str]) -> None:
        raise OSError('simulated serialization failure')

    monkeypatch.setattr(mx, 'save_safetensors', fail_serialization)
    with pytest.raises(OSError, match='simulated serialization failure'):
        save(checkpoint, {'next': mx.array([1.])})

    assert checkpoint.read_bytes() == committed
    assert load(checkpoint) == {'committed': 3}
    assert [path.name for path in tmp_path.iterdir()] == ['latest.safetensors']


@pytest.mark.parametrize('operation', ['fsync', 'replace'])
def test_publication_failure_retains_committed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'committed': 3})
    committed = checkpoint.read_bytes()

    def fail_publication(*arguments: object) -> None:
        raise OSError('simulated publication failure')

    monkeypatch.setattr(os, operation, fail_publication)
    with pytest.raises(OSError, match='simulated publication failure'):
        save(checkpoint, {'next': mx.array([1.])})

    assert checkpoint.read_bytes() == committed
    assert load(checkpoint) == {'committed': 3}
    assert [path.name for path in tmp_path.iterdir()] == ['latest.safetensors']


@pytest.mark.parametrize('tree', [
    '{',
    '["str", "not a mapping"]',
    '["dict", [["x", ["unknown", 0]]]]',
    '["dict", [["x", ["array", "missing"]]]]',
    '["dict", [["x", ["bool", 1]]]]',
    '["dict", [["x", ["int", true]]]]',
    '["dict", [["x", ["float", NaN]]]]',
    '["dict", [["x", ["none", null]]]]',
    '["dict", [["x", ["none"]], ["x", ["none"]]]]',
    '["dict", [[1, ["none"]]]]',
    '["dict", [["x", ["list", {}]]]]',
])
def test_corrupt_tree_is_rejected_before_returning_state(tmp_path: Path, tree: str) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'step': 1})
    loaded: object = mx.load(checkpoint, return_metadata=True)
    assert isinstance(loaded, tuple)
    arrays, metadata = loaded
    assert isinstance(arrays, dict)
    assert isinstance(metadata, dict)
    metadata['tree'] = tree
    mx.save_safetensors(checkpoint, arrays, metadata)

    with pytest.raises(ValueError, match='invalid or incompatible MLX checkpoint'):
        load(checkpoint)


def test_missing_and_unreferenced_arrays_are_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'weight': mx.array([1.])})
    loaded: object = mx.load(checkpoint, return_metadata=True)
    assert isinstance(loaded, tuple)
    arrays, metadata = loaded
    assert isinstance(arrays, dict)
    assert isinstance(metadata, dict)
    # mx.load is lazy. Retain real array values before overwriting their backing
    # file while constructing the intentionally inconsistent containers below.
    mx.eval(arrays)
    mx.save_safetensors(checkpoint, {}, metadata)
    with pytest.raises(ValueError):
        load(checkpoint)

    save(checkpoint, {'step': 1})
    loaded = mx.load(checkpoint, return_metadata=True)
    assert isinstance(loaded, tuple)
    _, metadata = loaded
    assert isinstance(metadata, dict)
    mx.save_safetensors(checkpoint, arrays, metadata)
    with pytest.raises(ValueError):
        load(checkpoint)


def test_unrecognized_format_identity_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'step': 1})
    loaded: object = mx.load(checkpoint, return_metadata=True)
    assert isinstance(loaded, tuple)
    arrays, metadata = loaded
    assert isinstance(arrays, dict)
    assert isinstance(metadata, dict)
    metadata['format'] = 'other-model-v1'
    mx.save_safetensors(checkpoint, arrays, metadata)

    with pytest.raises(ValueError):
        load(checkpoint)


def test_excessive_nesting_and_cycles_fail_without_replacing_committed_state(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'step': 1})
    committed = checkpoint.read_bytes()
    nested: object = None
    for _ in range(100):
        nested = [nested]
    cycle: list[object] = []
    cycle.append(cycle)

    for unsupported in (nested, cycle):
        with pytest.raises(ValueError, match='nesting depth'):
            save(checkpoint, {'nested': unsupported})
        assert checkpoint.read_bytes() == committed
    assert [path.name for path in tmp_path.iterdir()] == ['latest.safetensors']

    loaded: object = mx.load(checkpoint, return_metadata=True)
    assert isinstance(loaded, tuple)
    arrays, metadata = loaded
    assert isinstance(arrays, dict)
    assert isinstance(metadata, dict)
    encoded: object = ['none']
    for _ in range(100):
        encoded = ['list', [encoded]]
    metadata['tree'] = json.dumps(['dict', [['nested', encoded]]])
    mx.save_safetensors(checkpoint, arrays, metadata)
    with pytest.raises(ValueError):
        load(checkpoint)


def test_truncated_array_payload_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'latest.safetensors'
    save(checkpoint, {'weight': mx.array([1., 2., 3.])})
    checkpoint.write_bytes(checkpoint.read_bytes()[:-1])

    with pytest.raises(ValueError):
        load(checkpoint)
