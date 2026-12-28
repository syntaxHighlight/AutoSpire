"""CUDA actor parity with the eager path on ragged, non-power-of-two inputs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.scene_encoder import SceneEncoder
from kernels.v4_ops import liger_swiglu

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@_CUDA
@pytest.mark.parametrize("rows,width", [(0, 64), (7, 67), (79, 672), (257, 1025)])
def test_bf16_swiglu_matches_eager_vjp(rows: int, width: int) -> None:
    from kernels._triton_cuda import swiglu

    torch.manual_seed(711)
    inputs = torch.randn(2 * width, rows, device="cuda", dtype=torch.bfloat16).T.requires_grad_()
    gate, up = inputs.chunk(2, dim=1)
    reference = F.silu(gate) * up
    actual = swiglu(inputs)
    cotangent = torch.randn(width, rows, device="cuda", dtype=inputs.dtype).T
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, cotangent)[0], torch.autograd.grad(reference, inputs, cotangent)[0],
    )


@_CUDA
def test_swiglu_preserves_intermediate_bf16_roundings_in_both_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    # These values change the result, dgate and dup if either intermediate
    # (silu(gate) or dy * up) stays in FP32 until the final store.
    inputs = torch.full((3, 5, 1344), 0.75, dtype=torch.bfloat16, device="cuda")
    inputs[..., 672:] = 1.875
    gate, up = inputs.requires_grad_().chunk(2, dim=-1)
    cotangent = torch.full_like(gate, 2.375)
    reference = F.silu(gate) * up
    grad = torch.autograd.grad(reference, inputs, cotangent)[0]
    full = F.silu(gate.float()) * up.float()
    assert not torch.equal(reference, full.bfloat16())
    assert torch.all(grad != torch.autograd.grad(full, inputs, cotangent.float())[0])

    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    monkeypatch.setattr(F, "silu", lambda *_: pytest.fail("unfused SwiGLU"))
    actual = liger_swiglu(inputs)
    assert torch.equal(actual, reference)
    assert torch.equal(torch.autograd.grad(actual, inputs, cotangent)[0], grad)
    with torch.inference_mode():
        assert torch.equal(liger_swiglu(inputs), reference)


@_CUDA
def test_swiglu_l4_production_tiles() -> None:
    from kernels._triton_cuda import _swiglu_config

    assert _swiglu_config(672, backward=False) == (2, 1024, 8)
    assert _swiglu_config(672, backward=True) == (1, 1024, 8)
    assert _swiglu_config(224, backward=False) == (4, 256, 4)


@pytest.mark.parametrize("rows,down_k", [(512, 64), (1024, 64), (1536, 64), (2048, 32)])
def test_grouped_linear_l4_actor_tiles(
    import_triton_module: Callable[[str], Any], rows: int, down_k: int,
) -> None:
    triton_cuda = import_triton_module("kernels._triton_cuda")
    cfg = triton_cuda._grouped_linear_config

    assert cfg(rows, 256, 1344, sm_major=8) == (64, 128, 32, 4, 2)
    assert cfg(rows, 672, 256, sm_major=8) == (64, 64, down_k, 4, 2)
    assert cfg(rows, 512, 2560, sm_major=8) == (64, 128, 32, 4, 2)
    assert cfg(rows, 1280, 512, sm_major=8) == (64, 64, down_k, 4, 2)
    assert cfg(rows, 512, 2560, sm_major=12) == (64, 128, 64, 4, 3)
    assert cfg(rows, 512, 1280, sm_major=12) == (64, 128, 64, 4, 3)
    assert cfg(rows, 1280, 512, sm_major=12) == (
        (32, 64, 64, 4, 4) if rows <= 1024 else (64, 128, 64, 4, 3)
    )
    assert cfg(rows, 1024, 384, sm_major=12) == (
        (32, 64, 64, 4, 4) if rows <= 1024 else (64, 64, 64, 4, 3)
    )
    # Non-BF16 inputs must not select high-stage SM90/SM120 BF16 tiles.
    assert cfg(rows, 512, 2560, sm_major=12, dtype=torch.float32) == (64, 128, 32, 4, 2)
    assert cfg(rows, 1280, 512, sm_major=12, dtype=torch.float32) == (64, 64, 32, 4, 2)


def test_grouped_linear_no_bias_contract_contiguity_and_dtype_guard(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton_cuda = import_triton_module("kernels._triton_cuda")
    launches: list[tuple[tuple[int, int], tuple[Any, ...], dict[str, Any]]] = []

    class _FakeKernel:
        def __getitem__(self, grid: tuple[int, int]) -> Callable[..., None]:
            def _launch(*args: Any, **kwargs: Any) -> None:
                launches.append((grid, args, kwargs))
            return _launch

    monkeypatch.setattr(triton_cuda, "_triton_grouped_linear_fwd", _FakeKernel())

    # V2 dimensions: k=512, d=1280 (gate + up = 2560), 0-row fast path skips kernel launch.
    x0 = torch.empty((0, 512), dtype=torch.bfloat16)
    w_t = torch.empty((6, 512, 2560), dtype=torch.bfloat16)
    g0 = torch.empty((0,), dtype=torch.int32)
    e0 = torch.arange(6, dtype=torch.int32)
    assert triton_cuda.triton_grouped_linear(x0, w_t, g0, e0).shape == (0, 2560)
    assert triton_cuda.triton_grouped_linear_swiglu(x0, w_t, g0, e0).shape == (0, 1280)
    assert not launches

    # triton_grouped_linear_swiglu rejects non-BF16 x and odd output widths.
    with pytest.raises(ValueError, match="bfloat16"):
        triton_cuda.triton_grouped_linear_swiglu(x0.float(), w_t.float(), g0, e0)
    with pytest.raises(ValueError, match="even"):
        triton_cuda.triton_grouped_linear_swiglu(x0, torch.empty((6, 512, 127), dtype=torch.bfloat16), g0, e0)

    # Non-contiguous group_ids and expert_ids are made contiguous before launch.
    x = torch.zeros((17, 512), dtype=torch.bfloat16)
    groups = torch.arange(34, dtype=torch.int32)[::2]
    experts = torch.arange(12, dtype=torch.int32)[::2]
    assert not groups.is_contiguous() and not experts.is_contiguous()

    out_lin = triton_cuda.triton_grouped_linear(x, w_t, groups, experts)
    assert out_lin.shape == (17, 2560)
    out_swi = triton_cuda.triton_grouped_linear_swiglu(x, w_t, groups, experts)
    assert out_swi.shape == (17, 1280)
    assert len(launches) == 2
    for _, args, _ in launches:
        assert args[2].is_contiguous()
        assert args[3].is_contiguous()
    assert launches[1][2]["SWIGLU"] is True


def test_root_pairs_zero_rows_skips_kernel_launch(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = import_triton_module("kernels._triton_actor")

    class _RejectLaunch:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _fail(*_args: Any, **_kwargs: Any) -> None:
                pytest.fail("_root_pairs must not launch on 0 rows")
            return _fail

    monkeypatch.setattr(actor, "_root_pairs", _RejectLaunch())
    width = 32
    context = torch.zeros((4, width), dtype=torch.float32)
    keys = torch.zeros((4, width), dtype=torch.float32)
    table = torch.zeros((2, width), dtype=torch.float32)
    vec = torch.zeros((width,), dtype=torch.float32)
    empty_pairs = torch.empty((0,), dtype=torch.int32)
    empty_args = torch.empty((0,), dtype=torch.int32)
    out = actor.root_pairs(context, keys, table, table, table, vec, empty_pairs, empty_args)
    assert out.shape == (0, 2 * width)
    assert out.dtype == torch.float32


@_CUDA
@pytest.mark.parametrize("rows,k,n", [(1027, 256, 1344), (1031, 672, 256), (513, 512, 2560), (113, 67, 71)])
@torch.inference_mode()
def test_grouped_linear_strides_and_character_boundaries(rows: int, k: int, n: int) -> None:
    from kernels._triton_cuda import triton_grouped_linear

    # Dyadic inputs keep the FP32 accumulation exact independently of reduction order.
    torch.manual_seed(242)

    def samples(*shape: int) -> torch.Tensor:
        return torch.randint(-13, 14, shape, device="cuda").bfloat16() / 32

    x = samples(rows, k + 1)[:, :k]
    weights = samples(6, n, k)
    starts = (0, 3, 6, 31, 64, rows - 1, rows)
    order = (2, 5, 4, 0, 1, 3)
    groups = torch.empty(rows, device="cuda", dtype=torch.int32)
    expected = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)
    for i, expert in enumerate(order):
        segment = slice(starts[i], starts[i + 1])
        groups[segment] = i
        expected[segment] = x[segment].float() @ weights[expert].float().T
    indices = torch.tensor(order, dtype=torch.int32, device="cuda")
    assert torch.equal(triton_grouped_linear(x, weights.mT, groups, indices), expected)


@_CUDA
@pytest.mark.parametrize("rows,k,d", [(1027, 256, 672), (513, 512, 1280), (113, 67, 71), (0, 512, 1280)])
@torch.inference_mode()
def test_grouped_linear_swiglu_matches_separate_grouped_and_swiglu(rows: int, k: int, d: int) -> None:
    from kernels._triton_cuda import swiglu, triton_grouped_linear, triton_grouped_linear_swiglu

    torch.manual_seed(243)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) * 0.25
    weights = torch.randn((6, 2 * d, k), device="cuda", dtype=torch.bfloat16) * 0.1
    groups = torch.zeros(rows, device="cuda", dtype=torch.int32)
    if rows >= 64:
        for i, pos in enumerate((0, 3, 6, 31, 64, rows - 1)):
            groups[pos:] = i
    indices = torch.tensor((2, 5, 4, 0, 1, 3), dtype=torch.int32, device="cuda")
    expected = swiglu(triton_grouped_linear(x, weights.mT, groups, indices))
    actual = triton_grouped_linear_swiglu(x, weights.mT, groups, indices)
    torch.testing.assert_close(actual, expected)


@_CUDA
@torch.inference_mode()
def test_scene_folds_map_and_relations(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(977)
    scene = SceneEncoding(
        7, None, None,
        (RecipeRelation(0, 5, "intent", 3), RecipeRelation(0, 6, "parameter", 1)),
        _owner_tags=((1, 0, 0, 0), (2, 0, 0, 0), (4, 0, 0, 0)),
    )
    encoder = SceneEncoder(67).cuda()
    encoder.fold_kind_scale.weight.normal_()
    encoder.fold_kind_bias.weight.normal_()
    entities = torch.randn((14, 67), device="cuda")
    plan = encoder.prepare([scene, scene])
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    expected, _ = encoder.encode_prepared(plan, entities)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    actual, _ = encoder.encode_prepared(plan, entities)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@_CUDA
@torch.inference_mode()
def test_empty_actor_inputs() -> None:
    from kernels import _triton_actor as actor

    empty = torch.empty(0, device="cuda")
    indices = empty.long()
    x = torch.randn((3, 7), device="cuda")
    rows = x[:0]
    assert actor.fold_input(x, indices, indices, empty, x, x[0]).shape == (0, 7)
    torch.testing.assert_close(actor.scatter_silu(x, rows, indices, empty), x)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scene_training_matches_eager_for_every_parameter(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    torch.manual_seed(211)
    scene = SceneEncoding(
        7, None, None,
        (RecipeRelation(1, 5, "intent", 2), RecipeRelation(1, 6, "parameter", 1)),
        _owner_tags=((0, 1, 0, 0), (1, 0, 0, 0)),
    )
    encoder = SceneEncoder(67).cuda()
    entities = torch.randn((67, 14), device="cuda", dtype=dtype).T.requires_grad_()
    inputs = (entities, *encoder.parameters())
    grad = torch.randn_like(entities)
    plan = encoder.prepare([scene, scene])
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    expected, _ = encoder.encode_prepared(plan, entities)
    expected_grads = torch.autograd.grad(expected, inputs, grad, allow_unused=True)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    actual, _ = encoder.encode_prepared(plan, entities)
    actual_grads = torch.autograd.grad(actual, inputs, grad, allow_unused=True)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    assert sum(g is not None for g in actual_grads) >= 6
    for a, e in zip(actual_grads, expected_grads, strict=True):
        assert (a is None) == (e is None)
        if a is not None and e is not None:
            torch.testing.assert_close(a, e, atol=3e-5, rtol=3e-5)


@_CUDA
def test_scene_edge_gradients_with_repeated_endpoints() -> None:
    from kernels import _triton_actor as actor

    torch.manual_seed(133)
    src = torch.tensor([0, 0, 0, 0, 2], device="cuda")
    tgt = torch.tensor([0, 1, 1, 2, 0], device="cuda")
    kinds = torch.tensor([1, 1, 0, 0, 1], device="cuda")

    def variable(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda").T.requires_grad_() if len(shape) == 2 else torch.randn(
            *shape, device="cuda", requires_grad=True,
        )

    def check(actual: torch.Tensor, expected: torch.Tensor, *inputs: torch.Tensor) -> None:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        seed = torch.randn_like(expected)
        grads = torch.autograd.grad(actual, inputs, seed)
        reference = torch.autograd.grad(expected, inputs, seed)
        for a, e in zip(grads, reference, strict=True):
            torch.testing.assert_close(a, e, atol=2e-5, rtol=2e-5)

    x = variable(33, 3)
    emb, w = variable(33, 2), variable(33)
    pos, ss = variable(5), variable(5)
    bias = emb[kinds] + pos[:, None] * w
    check(
        actor.fold_input(x, tgt, kinds, pos, emb, w),
        x[tgt] * (1 + bias), x, pos, emb, w,
    )

    up = variable(33, 5)
    update = x.index_add(0, src, F.silu(up + emb[kinds]) * ss[:, None])
    check(
        actor.scatter_silu(x, up, src, ss, kinds=kinds, bias=emb),
        update, x, up, emb, ss,
    )


@_CUDA
@pytest.mark.parametrize("width", [7, 129, 257])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_root_draws_support_mixed_greedy_ties_and_strict_cdf(width: int, dtype: torch.dtype) -> None:
    from kernels._triton_actor import sample_roots

    logits = torch.full((3, width), -100.0, device="cuda")
    logits[0, [2, width - 1]] = 0
    logits[1, [0, 1]] = 0
    logits[2, -1] = 1
    logp = logits.log_softmax(-1)
    draws = torch.tensor([-1.0, 0.5, -1.0], device="cuda")
    starts = torch.arange(4, dtype=dtype, device="cuda") * width
    ordinals, selected = sample_roots(logp.flatten(), draws, starts, width)
    assert ordinals.tolist() == [2, 1, width - 1]
    torch.testing.assert_close(selected, logp[torch.arange(3), ordinals])
