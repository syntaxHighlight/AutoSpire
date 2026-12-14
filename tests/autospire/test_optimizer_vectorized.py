from math import sqrt

import pytest
import torch
from torch import nn

from autospire.training.optimizing import CompanionAdamW, MoonlightMuon, MoonlightOptimizer
from autospire.training.rloo import RLOOError, _all_finite, _gradient_norm, _publish_update, _validate_and_publish


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Metal")),
])
def device(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_scales_each_matrix_independently(device: str, nesterov: bool) -> None:
    params = [nn.Parameter(torch.ones(shape, device=device)) for shape in [(3, 5)] * 3 + [(5, 3)] * 2]
    opt = MoonlightMuon(params, lr=0.03, momentum=0.8, nesterov=nesterov, weight_decay=0.2)
    expected = [p.detach().clone() for p in params]
    buffers = [torch.zeros_like(p) for p in params]
    for step in range(3):
        for i, (p, magnitude) in enumerate(zip(params, (1e25, 1e-9, 0.3, 1.2, 0.1), strict=True)):
            if i == 2 and step == 1:
                p.grad = None
                continue
            g = torch.linspace(-1, 1, p.numel(), device=device).roll(step).view_as(p) * magnitude
            p.grad = g
            v = buffers[i].mul_(0.8).add_(g)
            x = g.add(v, alpha=0.8) if nesterov else v
            if p.size(0) > p.size(1):
                x = x.T
            scale = x.abs().max() if magnitude > 1e15 else 1.0
            x = x / (torch.linalg.vector_norm(x / scale) * scale + 1e-7)
            for _ in range(5):
                gram = x @ x.T
                poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                x = torch.addmm(x, poly, x, beta=3.4445)
            expected[i].mul_(1 - 0.03 * 0.2).add_(x if x.shape == p.shape else x.T, alpha=-0.03 * 0.2 * sqrt(5))
        opt.step()
        for i, p in enumerate(params):
            torch.testing.assert_close(p, expected[i], rtol=2e-6, atol=1e-6)
            torch.testing.assert_close(opt.state[p]["v"], buffers[i])


@pytest.mark.parametrize("bias_correction", [True, False])
def test_adam_tracks_individual_expert_steps(device: str, bias_correction: bool) -> None:
    params = [nn.Parameter(torch.ones(i, device=device)) for i in (2, 3, 4)]
    opt = CompanionAdamW(params, lr=0.05, weight_decay=0.2, betas=(0.8, 0.95), eps=0.02, bias_correction=bias_correction)
    expected = [p.detach().clone() for p in params]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    counts = [0] * len(params)
    for step in range(3):
        for i, p in enumerate(params):
            if step == 1 and i == 0:
                p.grad = None
                continue
            counts[i] += 1
            g = torch.linspace(-0.03, 0.04, p.numel(), device=device).roll(step)
            p.grad = g
            m, v = moments[i]
            m.mul_(0.8).add_(g, alpha=0.2)
            v.mul_(0.95).addcmul_(g, g, value=0.05)
            c1 = 1 - 0.8 ** counts[i] if bias_correction else 1.0
            c2 = 1 - 0.95 ** counts[i] if bias_correction else 1.0
            expected[i].mul_(0.99).add_(m / ((v / c2).sqrt() + 0.02), alpha=-0.05 / c1)
        opt.step()
        for i, p in enumerate(params):
            torch.testing.assert_close(p, expected[i])
            assert opt.state[p]["step"].item() == counts[i]
            torch.testing.assert_close(opt.state[p]["m"], moments[i][0])
            torch.testing.assert_close(opt.state[p]["v"], moments[i][1])


@pytest.mark.parametrize("failure", ["slot", "exception"])
def test_publish_rolls_back_existing_and_new_slots(device: str, failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3)).to(device)
    opt = MoonlightOptimizer(
        model, muon_names=frozenset({"0.weight", "1.weight"}), base_lr=0.03, ratio=lambda step: (step + 1) / 3,
        momentum=0.8, weight_decay=0.2, nesterov=True, ns_steps=5, betas=(0.8, 0.95), eps=0.02, bias_correction=True,
    )
    for p in model[0].parameters():
        p.grad = torch.ones_like(p)
    _publish_update(model, opt)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    slots = opt.state_tensors()
    lr = opt.learning_rate
    for name, p in model.named_parameters():
        p.grad = torch.full_like(p, 1e25 if failure == "slot" and name == "1.bias" else 0.5)
    if failure == "slot":
        with pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"):
            _publish_update(model, opt)
    else:
        step = opt.step

        def failed_step() -> None:
            step()
            raise RuntimeError("injected step failure")

        monkeypatch.setattr(opt, "step", failed_step)
        with pytest.raises(RuntimeError, match="injected step failure"):
            _publish_update(model, opt)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
    torch.testing.assert_close(opt.state_tensors(), slots, atol=0, rtol=0)
    assert opt.muon is not None and opt.adamw is not None
    assert opt.learning_rate == opt.muon.learning_rate == opt.adamw.learning_rate == lr


def test_gradient_norm_and_nonfinite_validation(device: str) -> None:
    values = [torch.tensor([0.0, 3e37], device=device), torch.tensor(4e37, device=device)]
    assert _all_finite(values)
    assert _gradient_norm(values) == pytest.approx(5e37)
    for invalid in (float("nan"), float("inf")):
        values[0][0] = invalid
        assert not _all_finite(values)
        with pytest.raises(RLOOError, match="Nonfinite RLOO gradient"):
            _gradient_norm(values)


def test_clipping_subnormal_gradients() -> None:
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3e-40, 4e-40]])
    norm, scale = _validate_and_publish(
        model, torch.optim.SGD(model.parameters(), lr=1), True, max_grad_norm=2.5e-40, debug_validation=False,
    )
    assert norm == pytest.approx(5e-40, rel=1e-5, abs=0)
    assert scale == pytest.approx(0.5, rel=1e-5)
    torch.testing.assert_close(model.weight.grad, torch.tensor([[1.5e-40, 2e-40]]), rtol=1e-5, atol=0)


@pytest.mark.parametrize("nesterov", [True, False])
def test_muon_qkv_matches_three_independent_projections(device: str, nesterov: bool) -> None:
    from autospire.torch_model.layers import PackedMultiHeadAttention
    from autospire.training.optimizing import muon_parameter_names

    torch.manual_seed(117)
    model = PackedMultiHeadAttention(16, 2).to(device)
    weight = model.qkv_proj.weight
    assert weight.shape == (48, 16)
    packed = MoonlightOptimizer(
        model, muon_names=muon_parameter_names(model), base_lr=0.03, ratio=None,
        momentum=0.8, weight_decay=0.2, nesterov=nesterov, ns_steps=5,
        betas=(0.8, 0.95), eps=0.02, bias_correction=True,
    )
    projections = [nn.Parameter(matrix.clone()) for matrix in weight.detach().chunk(3)]
    reference = MoonlightMuon(projections, lr=0.03, momentum=0.8, weight_decay=0.2, nesterov=nesterov)
    for _ in range(3):
        for p, scale in zip(projections, (1e-9, 0.2, 1e20), strict=True):
            p.grad = torch.randn_like(p) * scale
        weight.grad = torch.cat([p.grad for p in projections if p.grad is not None])
        reference.step()
        packed.step()
        slots = packed.state_tensors()
        torch.testing.assert_close(weight, torch.cat(tuple(projections)), rtol=0, atol=0)
        torch.testing.assert_close(slots["muon.qkv_proj.weight.v"],
                                   torch.cat([reference.state[p]["v"] for p in projections]), rtol=0, atol=0)
        packed.load_state_tensors(slots)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_training_weights_reuse_storage_accumulate_fp32_and_skip_absent_experts(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    from autospire.torch_model.layers import TransformerLayer, TransformerStack, refresh_training_weights

    # Isolate the weight layout from the separately tested residual reduction kernels.
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    torch.manual_seed(98)
    stack = TransformerStack(
        32, 4, 2, 64, expert_layers=(0,), shared_hidden=16, expert_hidden=32, characters=("A", "B", "C"),
    ).to(device)
    first = stack.blocks[0]
    assert isinstance(first, TransformerLayer)
    with torch.no_grad():
        for name, p in first.named_parameters():
            if "character_experts" in name:
                p.uniform_(-0.25, 0.25)
    reference = deepcopy(stack)
    refresh_training_weights(stack)
    cache = first.training_weights
    assert cache is not None
    refresh_training_weights(stack)
    assert first.training_weights is cache
    assert set(stack.state_dict()) == set(reference.state_dict())
    assert cache.attention.copies[0].dtype == torch.bfloat16

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (q + k + v) / 3

    for character in ("A", "B", "A"):
        x = torch.randn(37, 32, device=device)
        upstream = torch.randn_like(x)
        for module in (reference, stack):
            result = module.packed(
                x, attend, compute_dtype=torch.bfloat16, layer_order=(0, 1, 0), normalize=False, character=character,
            )
            result.backward(upstream)
        for (name, actual), expected in zip(stack.named_parameters(), reference.parameters(), strict=True):
            if ".character_experts.C." in name:
                assert actual.grad is None
            if actual.grad is not None:
                assert actual.grad.dtype == torch.float32
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-6, atol=1e-6, msg=name)
    assert cache.attention.copies[0].grad_fn is None
    with torch.no_grad():
        first.self_attention.qkv_proj.weight.add_(0.1)
    refresh_training_weights(stack)
    assert first.training_weights is not None and first.training_weights is not cache
    torch.testing.assert_close(first.training_weights.attention.copies[0], first.self_attention.qkv_proj.weight.bfloat16())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_publish_rolls_back_finite_master_overflowing_bf16(device: str) -> None:
    from autospire.torch_model.layers import TransformerLayer, refresh_training_weights

    class Layer(TransformerLayer):
        def refresh_training_weights(self) -> None:
            refresh_training_weights(self)

    layer = Layer(16, 2, 32).to(device)
    layer.refresh_training_weights()
    old = layer.training_weights
    param = layer.self_attention.qkv_proj.weight
    before = param.detach().clone()
    optimizer = torch.optim.SGD(layer.parameters(), lr=1.0, momentum=0.5)
    param.grad = torch.full_like(param, torch.finfo(torch.float32).max)
    with pytest.raises(FloatingPointError, match="Nonfinite BF16"):
        _publish_update(layer, optimizer)
    assert layer.training_weights is old
    torch.testing.assert_close(param, before, atol=0, rtol=0)
    assert not optimizer.state
