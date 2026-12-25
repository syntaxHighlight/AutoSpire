"""CUDA actor parity with the eager path on ragged, non-power-of-two inputs."""

import pytest
import torch
import torch.nn.functional as F

from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.layers import _swiglu
from autospire.torch_model.scene_encoder import SceneEncoder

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
    actual = _swiglu(inputs)
    assert torch.equal(actual, reference)
    assert torch.equal(torch.autograd.grad(actual, inputs, cotangent)[0], grad)
    with torch.inference_mode():
        assert torch.equal(_swiglu(inputs), reference)


@_CUDA
def test_swiglu_l4_production_tiles() -> None:
    from kernels._triton_cuda import _swiglu_config

    assert _swiglu_config(672, backward=False) == (2, 1024, 8)
    assert _swiglu_config(672, backward=True) == (1, 1024, 8)
    assert _swiglu_config(224, backward=False) == (4, 256, 4)


@_CUDA
@pytest.mark.parametrize("rows,down_k", [(512, 64), (1024, 64), (1536, 64), (2048, 32)])
def test_grouped_linear_l4_actor_tiles(rows: int, down_k: int) -> None:
    from kernels._triton_cuda import _grouped_linear_config

    assert _grouped_linear_config(rows, 256, 1344, sm_major=8) == (64, 128, 32, 4, 2)
    assert _grouped_linear_config(rows, 672, 256, sm_major=8) == (64, 64, down_k, 4, 2)
    assert _grouped_linear_config(rows, 512, 2560, sm_major=12) == (64, 128, 64, 4, 3)
    assert _grouped_linear_config(rows, 1280, 512, sm_major=12) == (
        (32, 64, 64, 4, 4) if rows <= 1024 else (64, 128, 64, 4, 3)
    )
    assert _grouped_linear_config(rows, 1024, 384, sm_major=12) == (
        (32, 64, 64, 4, 4) if rows <= 1024 else (64, 64, 64, 4, 3)
    )


@_CUDA
@pytest.mark.parametrize("rows,k,n", [(1027, 256, 1344), (1031, 672, 256), (113, 67, 71)])
@torch.inference_mode()
def test_grouped_linear_strides_and_character_boundaries(rows: int, k: int, n: int) -> None:
    from kernels._triton_cuda import triton_grouped_linear

    # Dyadic inputs keep the FP32 accumulation exact independently of reduction order.
    torch.manual_seed(242)

    def samples(*shape: int) -> torch.Tensor:
        return torch.randint(-13, 14, shape, device="cuda").bfloat16() / 32

    x = samples(rows, k + 1)[:, :k]
    weights = samples(6, n, k)
    biases = samples(6, 2 * n)[:, ::2]
    starts = (0, 3, 6, 31, 64, rows - 1, rows)
    order = (2, 5, 4, 0, 1, 3)
    groups = torch.empty(rows, device="cuda", dtype=torch.int32)
    expected = torch.empty((rows, n), device="cuda", dtype=torch.bfloat16)
    for i, expert in enumerate(order):
        segment = slice(starts[i], starts[i + 1])
        groups[segment] = i
        expected[segment] = x[segment].float() @ weights[expert].float().T + biases[expert].float()
    indices = torch.tensor(order, dtype=torch.int32, device="cuda")
    assert torch.equal(triton_grouped_linear(x, weights.mT, biases, groups, indices), expected)


@_CUDA
@pytest.mark.parametrize("rows,k,d", [(1027, 256, 672), (113, 67, 71), (0, 256, 672)])
@torch.inference_mode()
def test_grouped_linear_swiglu_matches_separate_grouped_and_swiglu(rows: int, k: int, d: int) -> None:
    from kernels._triton_cuda import swiglu, triton_grouped_linear, triton_grouped_linear_swiglu

    torch.manual_seed(243)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) * 0.25
    weights = torch.randn((6, 2 * d, k), device="cuda", dtype=torch.bfloat16) * 0.1
    biases = torch.randn((6, 2 * d), device="cuda", dtype=torch.bfloat16) * 0.05
    groups = torch.zeros(rows, device="cuda", dtype=torch.int32)
    if rows >= 64:
        for i, pos in enumerate((0, 3, 6, 31, 64, rows - 1)):
            groups[pos:] = i
    indices = torch.tensor((2, 5, 4, 0, 1, 3), dtype=torch.int32, device="cuda")
    expected = swiglu(triton_grouped_linear(x, weights.mT, biases, groups, indices))
    actual = triton_grouped_linear_swiglu(x, weights.mT, biases, groups, indices)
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
