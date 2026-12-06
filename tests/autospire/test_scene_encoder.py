import mlx.core as mx
import pytest
from mlx import nn

from autospire.config import SceneCompressionConfig, scene_feed_forward_width
from autospire.mlx_model.scene_encoder import SceneEncoder
from autospire.mlx_model.scene_layout import MapReadout, SceneEncoding, SceneLayout

pytestmark = pytest.mark.metal


def test_default_compression_uses_the_same_stack_for_map_and_deck() -> None:
    mx.random.seed(518)
    encoder = SceneEncoder(16, 2, {"map_child": 0})
    layout = SceneEncoding(5, None, (0,), (range(3, 5),), (), (), (MapReadout(0, ((1, 0), (2, 1))),))
    rows = mx.random.normal((5, 16))

    def objective(module: SceneEncoder, first: int, stop: int) -> mx.array:
        tokens, = module((layout,), rows).tokens
        return mx.sum(mx.square(tokens[first:stop]))

    value_and_grad = nn.value_and_grad(encoder, objective)
    for first, stop in ((0, 1), (1, 3)):
        _, grads = value_and_grad(encoder, first, stop)
        stacks = grads["compression_stacks"]
        assert tuple(stacks) == ("shared",)
        for block in stacks["shared"]["blocks"]:
            assert mx.any(block["self_attention"]["query_proj"]["weight"] != 0).item()


def test_equal_width_compression_inherits_feed_forward_and_needs_no_adapters() -> None:
    inherited = SceneEncoder(16, 2, {"map_child": 0}, feed_forward=24)
    assert isinstance(inherited.compression_in, nn.Identity)
    assert isinstance(inherited.compression_out, nn.Identity)
    assert inherited.compression_stacks["shared"].blocks[0].feed_forward_out.weight.shape == (16, 24)

    narrower = SceneEncoder(16, 2, {"map_child": 0}, SceneCompressionConfig(width=8, heads=1), feed_forward=24)
    assert isinstance(narrower.compression_in, nn.Linear)
    assert isinstance(narrower.compression_out, nn.Linear)
    assert narrower.compression_in.weight.shape == (8, 16)
    assert narrower.compression_out.weight.shape == (16, 8)
    assert narrower.compression_stacks["shared"].blocks[0].feed_forward_out.weight.shape == (
        8, scene_feed_forward_width(8, None),
    )


def test_rollout_work_accounts_for_group_shapes_and_compressor_depth() -> None:
    encoder = SceneEncoder(16, 2, {})
    sparse = SceneEncoder(16, 2, {}, SceneCompressionConfig(layers=1))
    balanced = SceneEncoding(61, None, (), (range(30), range(30, 60)), (), ())
    ragged = SceneEncoding(61, None, (), (range(59), range(59, 60)), (), ())
    empty = SceneEncoding(61, None, (), (), (), ())
    assert encoder.rollout_work(empty) == 0
    assert encoder.rollout_work(ragged) > encoder.rollout_work(balanced)
    assert encoder.rollout_work(ragged) > sparse.rollout_work(ragged)


@pytest.mark.parametrize("device", [mx.gpu, mx.cpu])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_map_readout_learns_owner_conditioned_weights_without_adding_tokens(
    device: mx.DeviceType, dtype: mx.Dtype,
) -> None:
    with mx.stream(device):
        mx.random.seed(517)
        encoder = SceneEncoder(16, 2, {"map_child": 0})
        layout = SceneEncoding(3, None, (0,), (), (), (), (MapReadout(0, ((1, 0), (2, 1))),))
        short = SceneEncoding(2, None, (0,), (), (), (), (MapReadout(0, ((1, 1),)),))
        no_map = SceneEncoding(1, None, None, (), (), ())
        first = mx.random.normal((3, 16)).astype(dtype)
        second = mx.concatenate((mx.random.normal((1, 16)).astype(dtype), first[1:]))
        inputs = (first, second, first[:2], first[:1])
        layouts = (layout, layout, short, no_map)
        packed = mx.concatenate(inputs)
        result = encoder(layouts, packed)

        for scene, rows, tokens in zip(layouts, inputs, result.tokens, strict=True):
            separate, = encoder((scene,), rows).tokens
            assert tokens.shape == (1, 16)
            assert tokens.dtype == dtype
            assert mx.allclose(tokens, separate, atol=1e-6 if dtype == mx.float32 else 0.008).item()
        assert mx.array_equal(result.tokens[-1], inputs[-1]).item()

        # Both contexts see the same nodes. Only their queries can change the map residual.
        left = result.tokens[0].astype(mx.float32) - first[:1].astype(mx.float32)
        right = result.tokens[1].astype(mx.float32) - second[:1].astype(mx.float32)
        assert not mx.allclose(left, right, atol=0.015).item()

        def objective(module: SceneEncoder) -> mx.array:
            tokens = mx.concatenate(module(layouts, packed).tokens).astype(mx.float32)
            return mx.sum(mx.square(tokens))

        loss, grads = nn.value_and_grad(encoder, objective)(encoder)
        assert mx.isfinite(loss).item()
        final_attention = grads["compression_stacks"]["shared"]["blocks"][-1]["self_attention"]
        for name in ("query_proj", "key_proj"):
            gradient = final_attention[name]["weight"]
            assert mx.all(mx.isfinite(gradient)).item()
            assert mx.any(gradient != 0).item()

        def first_summary(rows: mx.array) -> mx.array:
            return mx.sum(encoder(layouts, rows).tokens[0].astype(mx.float32))

        row_gradients = mx.grad(first_summary)(packed)
        assert mx.all(mx.any(row_gradients[1:3] != 0, axis=-1)).item()
        assert mx.all(row_gradients[3:] == 0).item()


@pytest.mark.parametrize("device", [mx.gpu, mx.cpu])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("compression", [
    SceneCompressionConfig(width=8, heads=1, layers=1),
    SceneCompressionConfig(width=8, heads=1, layers=2, sharing="perGroup"),
])
def test_mixed_groups_agree_with_separate_and_sparse_scene_encoding(
    device: mx.DeviceType, dtype: mx.Dtype, compression: SceneCompressionConfig,
) -> None:
    with mx.stream(device):
        mx.random.seed(519)
        encoder = SceneEncoder(16, 2, {"map_child": 0}, compression)
        map_reads = (MapReadout(0, ((1, 0), (2, 1), (3, 1))), MapReadout(1, ((2, 1),)))
        piles = (range(4, 6), range(6, 8), range(8, 10), range(10, 12))
        layout = SceneLayout(13, (0, 12), (0, *([-1] * 11), 1), None, piles, (), (), frozenset({1}), map_reads)
        actor = layout.actor_encoding()
        target = layout.target_encoding((0,), (1, 3))
        assert target.input_rows is not None
        rows = mx.random.normal((13, 16)).astype(dtype)
        target_rows = rows[mx.array(target.input_rows)]
        packed = encoder((actor, target), mx.concatenate((rows, target_rows)))
        real, sparse = packed.tokens
        assert real.shape == (10, 16)
        assert sparse.shape == (9, 16)
        assert real.dtype == sparse.dtype == mx.float32
        assert mx.array_equal(packed.row_keys[0][2:], rows[2:]).item()
        assert mx.any(packed.row_keys[0][1] != rows[1]).item()
        atol = 1e-6 if dtype == mx.float32 else 0.008
        for encoding, values, tokens in ((actor, rows, real), (target, target_rows, sparse)):
            separate, = encoder((encoding,), values).tokens
            assert mx.allclose(tokens, separate, atol=atol).item()
        actor_positions = (0, *layout.pile_positions((1, 3)))
        target_positions = (0, *target.pile_positions((1, 3)))
        assert mx.allclose(real[mx.array(actor_positions)], sparse[mx.array(target_positions)], atol=atol).item()


def test_per_group_stack_gradients_do_not_cross_group_types() -> None:
    mx.random.seed(520)
    compression = SceneCompressionConfig(width=8, heads=1, sharing="perGroup")
    encoder = SceneEncoder(16, 2, {"map_child": 0}, compression)
    layout = SceneEncoding(
        11, None, (0,), (range(3, 5), range(5, 7), range(7, 9), range(9, 11)), (), (),
        (MapReadout(0, ((1, 0), (2, 1))),),
    )
    rows = mx.random.normal((layout.row_count, 16))

    def objective(module: SceneEncoder, first: int, stop: int) -> mx.array:
        tokens, = module((layout,), rows).tokens
        return mx.sum(mx.square(tokens[first:stop]))

    kinds = ("map", "deck", "draw", "discard", "exhaust")
    value_and_grad = nn.value_and_grad(encoder, objective)
    for active, (first, stop) in zip(kinds, ((0, 1), (1, 3), (3, 5), (5, 7), (7, 9)), strict=True):
        loss, grads = value_and_grad(encoder, first, stop)
        assert mx.isfinite(loss).item()
        for name in ("compression_in", "compression_out"):
            gradient = grads[name]["weight"]
            assert mx.all(mx.isfinite(gradient)).item()
            assert mx.any(gradient != 0).item()
        stacks = grads["compression_stacks"]
        assert set(stacks) == set(kinds)
        for kind in kinds:
            for block in stacks[kind]["blocks"]:
                gradient = block["self_attention"]["query_proj"]["weight"]
                assert mx.all(mx.isfinite(gradient)).item()
                assert mx.any(gradient != 0).item() == (kind == active)


def test_known_empty_and_unavailable_piles_read_distinct_learned_statuses() -> None:
    mx.random.seed(521)
    encoder = SceneEncoder(16, 2, {"map_child": 0})
    empty = SceneEncoding(1, None, (0,), (range(1, 1),), (), ())
    unavailable = SceneEncoding(1, None, (0,), (None,), (), ())
    rows = mx.random.normal((2, 16))
    layouts = (empty, unavailable)
    known, hidden = encoder(layouts, rows).tokens
    assert known.shape == hidden.shape == (3, 16)
    assert mx.array_equal(known[:1], rows[:1]).item()
    assert mx.array_equal(hidden[:1], rows[1:]).item()
    assert not mx.allclose(known[1:], hidden[1:]).item()

    def objective(module: SceneEncoder) -> mx.array:
        tokens = module(layouts, rows).tokens
        return mx.sum(mx.square(mx.concatenate([scene[1:] for scene in tokens])))

    _, grads = nn.value_and_grad(encoder, objective)(encoder)
    assert mx.all(mx.any(grads["pile_status"][0] != 0, axis=-1)).item()
    assert mx.all(grads["pile_status"][1:] == 0).item()
    for block in grads["compression_stacks"]["shared"]["blocks"]:
        assert mx.all(block["self_attention"]["query_proj"]["weight"] == 0).item()
