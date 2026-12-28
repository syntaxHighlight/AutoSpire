import pytest
import torch
from torch import nn

from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo import RLOOError
from autospire.training.rloo_update import _all_finite, _clip_gradient_groups, _publish_update


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def device(request: pytest.FixtureRequest) -> str:
    return request.param


def test_absent_expert_grad_none_leaves_parameters_and_state_untouched(device: str) -> None:
    model = nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3)).to(device)
    opt = MoonlightOptimizer(
        model, muon_names=frozenset({"0.weight", "1.weight"}), base_lr=0.03, ratio=None,
        momentum=0.8, weight_decay=0.2, nesterov=True, ns_steps=5, betas=(0.8, 0.95), eps=0.02,
    )
    absent_before = {name: p.detach().clone() for name, p in model[1].named_parameters()}
    for p in model[0].parameters():
        p.grad = torch.ones_like(p)
    for p in model[1].parameters():
        p.grad = None
    opt.step()
    for name, p in model[1].named_parameters():
        torch.testing.assert_close(p, absent_before[name], rtol=0, atol=0)
    state = opt.state_tensors()
    assert not any(key.startswith(("muon.1.", "adamw.1.")) for key in state)
    assert "muon.0.weight.momentum_buffer" in state
    assert state["adamw.0.bias.step"].item() == 1.0


class _PublishModel(nn.Sequential):
    def clear_compute_weights(self, scope: str = "all", *, release: bool = False) -> None:
        pass

    def refresh_training_weights(self) -> None:
        pass


@pytest.mark.parametrize("failure", ["slot", "exception"])
def test_publish_rolls_back_existing_and_new_slots(device: str, failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _PublishModel(nn.Linear(3, 3), nn.Linear(3, 3)).to(device)
    opt = MoonlightOptimizer(
        model, muon_names=frozenset({"0.weight", "1.weight"}), base_lr=0.03, ratio=lambda step: (step + 1) / 3,
        momentum=0.8, weight_decay=0.2, nesterov=True, ns_steps=5, betas=(0.8, 0.95), eps=0.02,
    )
    for p in model[0].parameters():
        p.grad = torch.ones_like(p)
    _publish_update(model, opt, debug_validation=False)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    slots = opt.state_tensors()
    lr = opt.learning_rate
    for name, p in model.named_parameters():
        p.grad = torch.full_like(p, 1e25 if failure == "slot" and name == "1.bias" else 0.5)
    if failure == "slot":
        with pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"):
            _publish_update(model, opt, debug_validation=True)
    else:
        step = opt.step

        def failed_step() -> None:
            step()
            raise RuntimeError("injected step failure")

        monkeypatch.setattr(opt, "step", failed_step)
        with pytest.raises(RuntimeError, match="injected step failure"):
            _publish_update(model, opt, debug_validation=True)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
    torch.testing.assert_close(opt.state_tensors(), slots, atol=0, rtol=0)
    assert opt.muon is not None and opt.adamw is not None
    assert opt.learning_rate == opt.muon.param_groups[0]["lr"] == opt.adamw.param_groups[0]["lr"] == lr


def test_gradient_norm_and_nonfinite_validation(device: str) -> None:
    values = [torch.tensor([0.0, 3e37], device=device), torch.tensor(4e37, device=device)]
    assert _all_finite(values)
    assert _clip_gradient_groups(((values, None),), True)[0][0] == pytest.approx(5e37)
    for invalid in (float("nan"), float("inf")):
        values[0][0] = invalid
        assert not _all_finite(values)
        with pytest.raises(RLOOError, match="Nonfinite RLOO gradient"):
            _clip_gradient_groups(((values, None),), True)


def test_clipping_subnormal_gradients() -> None:
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3e-40, 4e-40]])
    norm, scale = _clip_gradient_groups((([model.weight.grad], 2.5e-40),), False)[0]
    assert norm == pytest.approx(5e-40, rel=1e-5, abs=0)
    assert scale == pytest.approx(0.5, rel=1e-5)
    torch.testing.assert_close(model.weight.grad, torch.tensor([[1.5e-40, 2e-40]]), rtol=1e-5, atol=0)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_training_weights_reuse_storage_accumulate_fp32_and_skip_absent_experts(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    from autospire.torch_model.layers import TransformerStack, refresh_training_weights

    # Isolate the weight layout from the separately tested residual reduction kernels.
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    torch.manual_seed(98)
    stack = TransformerStack(
        32, 4, 2, 64, expert_layers=(0,), shared_hidden=16, expert_hidden=32, characters=("A", "B", "C"),
    ).to(device)
    first = stack.blocks[0]
    with torch.no_grad():
        for name, p in first.named_parameters():
            if "character_experts" in name:
                p.uniform_(-0.25, 0.25)
    reference = deepcopy(stack)
    refresh_training_weights(stack)
    qkv_buf = first.self_attention.qkv_proj.frozen_weight
    assert qkv_buf is not None
    qkv_ptr = qkv_buf.data_ptr()
    refresh_training_weights(stack)
    assert first.self_attention.qkv_proj.frozen_weight is qkv_buf
    assert first.self_attention.qkv_proj.frozen_weight.data_ptr() == qkv_ptr
    assert set(stack.state_dict()) == set(reference.state_dict())
    assert qkv_buf.dtype == torch.bfloat16

    def attend(
        qkv: torch.Tensor,
        _q_norm: nn.RMSNorm | None = None,
        _k_norm: nn.RMSNorm | None = None,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        del _q_norm, _k_norm, inplace
        q, k, v = qkv.unbind(1)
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
            if ".character_experts." in name:
                assert actual.grad is not None
                assert torch.count_nonzero(actual.grad[2]) == 0
            if actual.grad is not None:
                assert actual.grad.dtype == torch.float32
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-6, atol=1e-6, msg=name)
    assert qkv_buf.grad_fn is None
    with torch.no_grad():
        first.self_attention.qkv_proj.weight.add_(0.1)
    refresh_training_weights(stack)
    assert first.self_attention.qkv_proj.frozen_weight is qkv_buf
    assert first.self_attention.qkv_proj.frozen_weight.data_ptr() == qkv_ptr
    torch.testing.assert_close(qkv_buf, first.self_attention.qkv_proj.weight.bfloat16())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_publish_rolls_back_finite_master_overflowing_bf16(device: str) -> None:
    from autospire.torch_model.layers import TransformerLayer, refresh_training_weights

    class Layer(TransformerLayer):
        def clear_compute_weights(self, scope: str = "all", *, release: bool = False) -> None:
            pass

        def refresh_training_weights(self) -> None:
            refresh_training_weights(self)

    layer = Layer(16, 2, 32).to(device)
    layer.refresh_training_weights()
    old_ptr = layer.self_attention.qkv_proj.frozen_weight
    assert old_ptr is not None
    old_snap = old_ptr.detach().clone()
    param = layer.self_attention.qkv_proj.weight
    before = param.detach().clone()
    optimizer = MoonlightOptimizer(
        layer, muon_names=frozenset(), base_lr=1.0, ratio=None,
        momentum=0.95, weight_decay=0.0, nesterov=True, ns_steps=5, betas=(0.9, 0.999), eps=1e-8,
    )
    param.grad = torch.full_like(param, torch.finfo(torch.float32).max)
    with pytest.raises((FloatingPointError, RLOOError)):
        _publish_update(layer, optimizer, debug_validation=True)
    assert layer.self_attention.qkv_proj.frozen_weight is old_ptr
    torch.testing.assert_close(old_ptr, old_snap, atol=0, rtol=0)
    torch.testing.assert_close(param, before, atol=0, rtol=0)
    assert optimizer.step_count == 0
