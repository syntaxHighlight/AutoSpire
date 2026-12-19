"""CUDA actor parity with the eager path on ragged, non-power-of-two inputs."""

import pytest
import torch
import torch.nn.functional as F

from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.history import HistoryMinGRU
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

    assert _grouped_linear_config(rows, 256, 1344) == (64, 128, 32)
    assert _grouped_linear_config(rows, 672, 256) == (64, 64, down_k)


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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("steps", [1, 7])
@pytest.mark.parametrize("warm", [False, True])
@torch.inference_mode()
def test_advance_matches_causal_scan(
    device: str, steps: int, warm: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(212)
    model = HistoryMinGRU(137, 2).to(device)
    inputs = torch.randn((steps, 5, 137), device=device, dtype=torch.bfloat16).transpose(0, 1)
    initial = [torch.randn((137, 5), device=device).T for _ in model.layers] if warm else None
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    actual = model.advance(inputs, initial)
    if device == "cuda":
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
        expected = model.advance(inputs, initial)
    else:
        _, expected = model(inputs, initial)
    for state, reference in zip(actual, expected, strict=True):
        assert state.dtype == torch.float32
        torch.testing.assert_close(state, reference, atol=1e-5, rtol=1e-5)


@_CUDA
@pytest.mark.parametrize("cap", [None, 2.5])
@torch.inference_mode()
def test_ragged_decision_scores(cap: float | None) -> None:
    from kernels._triton_actor import decision_log_probs

    torch.manual_seed(122)
    projected = torch.randn((275, 130), device="cuda")
    output = torch.nn.Linear(65, 1, device="cuda")
    starts = torch.tensor([0, 1, 4, 275], device="cuda")
    actual = decision_log_probs(projected, output, starts, cap)
    gate, up = projected.chunk(2, dim=-1)
    scores = output(F.silu(gate) * up).flatten()
    if cap is not None:
        scores = cap * (scores / cap).tanh()
    expected = torch.cat([span.log_softmax(0) for span in scores.split([1, 3, 271])])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@_CUDA
@torch.inference_mode()
def test_fused_normalization_preserves_small_tails_across_tiles() -> None:
    from autospire.torch_model.recipe_policy import _root_uniforms, uniform_from_key
    from kernels._triton_actor import _log_softmax, sample_roots

    parts = []
    for size, peaks in ((64, [0]), (64, [63]), (257, [150]), (257, [1, 150])):
        block = torch.full((size,), -8.35)
        block[peaks] = 8.35
        parts.append(block)
    scores = torch.cat(parts).cuda()
    starts = torch.tensor([0, 64, 128, 385, 642], device="cuda")
    actual = torch.empty_like(scores)
    _log_softmax[(len(parts),)](scores, starts, actual, 128)
    expected = torch.cat([part.double().log_softmax(0) for part in parts]).float()
    torch.testing.assert_close(actual.cpu(), expected, rtol=4e-6, atol=1e-11)
    keys = [1110686, 0, 3, 17]
    draws = torch.from_numpy(_root_uniforms(keys)).cuda()
    sampled, _ = sample_roots(actual, draws, starts, 257)
    assert sampled.tolist() == [
        int((part.double().softmax(0).cumsum(0) <= uniform_from_key(key)).sum())
        for part, key in zip(parts, keys, strict=True)
    ]


@_CUDA
@torch.inference_mode()
def test_scene_folds_map_and_relations(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(977)
    scene = SceneEncoding(
        7, None, None,
        ((RecipeRelation(0, 5, "intent", 3), RecipeRelation(0, 6, "parameter", 1)),),
        (RecipeRelation(1, 2, "power", 1), RecipeRelation(1, 4, "power", 3)),
        owner_tags=((0, 1), (1, 0)), map_edges=((1, 2), (2, 3), (2, 4)), map_hops=3,
    )
    encoder = SceneEncoder(67, {"power": 0, "intent": 1, "parameter": 2}).cuda()
    encoder.fold_kind_scale.weight.normal_()
    encoder.fold_kind_bias.weight.normal_()
    entities = torch.randn((14, 67), device="cuda")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    expected, _ = encoder.encode_raw([scene, scene], entities)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    actual, _ = encoder.encode_raw([scene, scene], entities)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@_CUDA
@torch.inference_mode()
def test_empty_actor_inputs() -> None:
    from kernels import _triton_actor as actor
    from kernels._triton_cuda import advance_interleaved

    empty = torch.empty(0, device="cuda")
    indices = empty.long()
    x = torch.randn((3, 7), device="cuda")
    rows = x[:0]
    assert actor.fold_input(x, indices, indices, empty, x, x[0]).shape == (0, 7)
    torch.testing.assert_close(actor.scatter_silu(x, rows, indices, empty), x)
    assert actor.norm(rows, None, torch.nn.RMSNorm(7).cuda(), torch.bfloat16).shape == (0, 7)
    output = torch.nn.Linear(7, 1).cuda()
    assert actor.decision_log_probs(rows.repeat(1, 2), output, indices, None).shape == (0,)
    assert advance_interleaved(x.new_empty(3, 0, 14), x).shape == (3, 0, 7)


@_CUDA
@torch.inference_mode()
def test_strided_actor_inputs_and_bf16_norm() -> None:
    from kernels import _triton_actor as actor
    from kernels._triton_cuda import advance_interleaved

    x = torch.randn((14, 5), device="cuda").T
    projected = x.unsqueeze(1)
    initial = x[:, ::2]
    gate, candidate = x.chunk(2, dim=1)
    positive = torch.where(candidate >= 0, candidate + 0.5, candidate.sigmoid())
    expected = gate.sigmoid() * positive + (-gate).sigmoid() * initial
    torch.testing.assert_close(advance_interleaved(projected, initial)[:, 0], expected)
    with pytest.raises(ValueError, match="float32"):
        advance_interleaved(projected.bfloat16(), initial)
    with pytest.raises(ValueError, match="shape"):
        advance_interleaved(projected[:, :, :-1], initial)

    layer = torch.nn.RMSNorm(14, eps=1e-5).cuda()
    bf = x.bfloat16()
    actual = actor.norm(bf, bf.flip(0), layer, torch.float32)
    torch.testing.assert_close(actual, layer(bf.float() + bf.flip(0).float()))
    output = torch.nn.Linear(7, 1, bias=False).cuda()
    starts = torch.tensor([0, -1, 5], device="cuda")[::2]
    scores = output(F.silu(gate) * candidate).flatten()
    torch.testing.assert_close(actor.decision_log_probs(x, output, starts, None), scores.log_softmax(0))


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scene_training_matches_eager_for_every_parameter(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    torch.manual_seed(211)
    scene = SceneEncoding(
        7, None, None,
        (RecipeRelation(1, 5, "intent", 2), RecipeRelation(1, 6, "parameter", 1)),
        owner_tags=((0, 1), (1, 0)), map_edges=((1, 2), (1, 3), (2, 4)), map_hops=2,
    )
    encoder = SceneEncoder(67).cuda()
    entities = torch.randn((67, 14), device="cuda", dtype=dtype).T.requires_grad_()
    inputs = (entities, *encoder.parameters())
    grad = torch.randn_like(entities)
    plan = encoder.prepare([scene, scene])
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    expected, _ = encoder.encode_prepared(plan, entities)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    actual, _ = encoder.encode_prepared(plan, entities)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    for a, e in zip(actual_grads, expected_grads, strict=True):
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

    x, y = variable(33, 3), variable(33, 3)
    emb, w = variable(33, 2), variable(33)
    pos, ss, ts = variable(5), variable(5), variable(5)
    bias = emb[kinds] + pos[:, None] * w
    check(
        actor.fold_input(x, tgt, kinds, pos, emb, w),
        x[tgt] * (1 + bias), x, pos, emb, w,
    )

    up, down = variable(33, 5), variable(33, 5)
    update = x.index_add(0, src, F.silu(up + emb[kinds]) * ss[:, None])
    check(
        actor.scatter_silu(x, up, src, ss, kinds=kinds, bias=emb, down=down, children=tgt, child_scale=ts),
        update.index_add(0, tgt, F.silu(down) * ts[:, None]), x, up, down, emb, ss, ts,
    )
    norm = torch.nn.RMSNorm(33, eps=1e-5).cuda()
    check(actor.norm(x, y, norm, torch.float32), norm(x + y), x, y, norm.weight)
    check(actor.norm(x, None, norm, torch.float32), norm(x), x, norm.weight)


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
