from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.training._support import _cpu_snapshot, _snapshot_device_group
from autospire.training.critic_credit import (
    CriticCreditStep,
    combat_gae_numpy,
    extract_credit_step_arrays,
    policy_advantages_numpy,
)


def test_control_variate_uses_other_runs_and_frozen_opening_value() -> None:
    steps = (CriticCreditStep(False), CriticCreditStep(True, 1), CriticCreditStep(False, 1))
    arrays = extract_credit_step_arrays(steps)
    assert arrays.in_combat.dtype == np.bool_ and arrays.battle.dtype == np.int32
    values = np.array([0.4, 0.3, 0.7])
    raw = policy_advantages_numpy(
        arrays.in_combat, arrays.battle, values,
        terminal_y=1, mean_other_y=0.2, combat_lambda=0.985, between_causal_beta=0.25,
    )
    # Both noncombat residuals get the same +0.05 correction. The battle ends at 0.7.
    assert raw == pytest.approx([0.65, 0.4, 0.35])


def test_tied_group_still_has_credit_when_the_critic_is_imperfect() -> None:
    raw = policy_advantages_numpy(
        np.array([False, True, True]), np.array([0, 1, 1]), np.array([0.4, 0.6, 0.8]),
        terminal_y=0, mean_other_y=0, combat_lambda=0.985, between_causal_beta=0.25,
    )
    assert raw == pytest.approx([-0.3, 0.2 - 0.985 * 0.8, -0.8])


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.985, 1.0])
@pytest.mark.parametrize("outcome", [0.0, 1.0])
def test_combat_gae_matches_single_battle_recurrence(lam: float, outcome: float) -> None:
    rng = np.random.default_rng(198)
    values = rng.uniform(size=1153)
    # Include adjacent battles with no explicit noncombat step and a long terminal fight.
    battle = np.repeat([1, 2, 3, 4], [7, 9, 37, 1100])
    combat = np.ones(len(values), dtype=np.bool_)
    combat[[0, 16, 17, 52]] = False
    actual = combat_gae_numpy(combat, battle, values, terminal_y=outcome, combat_lambda=lam)
    expected = np.diff(values, append=outcome)
    for i in range(len(values) - 2, -1, -1):
        if combat[i] and combat[i + 1] and battle[i] == battle[i + 1]:
            expected[i] += lam * expected[i + 1]
    np.testing.assert_allclose(actual[combat], expected[combat], atol=1e-12)


def test_combat_gae_terminal_value_and_shape() -> None:
    combat = np.array([True, True])
    battle = np.array([1, 1])
    assert combat_gae_numpy(combat, battle, np.ones(2), terminal_y=1).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="one frozen Critic value"):
        combat_gae_numpy(combat, battle, np.ones((2, 2)), terminal_y=1)


def test_cpu_snapshot_multi_dtype_multi_shape_isolation_and_coalescing(tmp_path) -> None:
    from unittest.mock import patch

    non_contig = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not non_contig.is_contiguous()
    grad_tensor = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)

    views: dict[str, torch.Tensor] = {
        "fp32_scalar": torch.tensor(3.5, dtype=torch.float32),
        "fp32_empty": torch.empty((0, 4), dtype=torch.float32),
        "fp32_non_contig": non_contig,
        "fp32_3d_grad": grad_tensor,
        "bf16_weight": torch.randn(4, 5, dtype=torch.bfloat16),
        "fp16_bias": torch.randn(5, dtype=torch.float16),
        "i64_step": torch.tensor(17, dtype=torch.int64),
        "i32_vec": torch.tensor([1, -2, 3], dtype=torch.int32),
        "bool_mask": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
    }

    snap = _cpu_snapshot(views)
    assert list(snap.keys()) == list(views.keys())
    for name, src in views.items():
        dst = snap[name]
        assert dst.device.type == "cpu"
        assert dst.dtype == src.dtype
        assert dst.shape == src.shape
        assert dst.is_contiguous()
        assert not dst.requires_grad
        assert torch.equal(dst, src.detach())

    # Mutating source tensors after snapshot must not affect snapshot values.
    orig_val = snap["fp32_scalar"].clone()
    views["fp32_scalar"].fill_(-99.0)
    assert torch.equal(snap["fp32_scalar"], orig_val)

    # Coalesced group path: test multi-tensor (float32) + multi-tensor (bfloat16) + single-tensor (int64)
    # and verify exact D2H transfer count (one .to(device="cpu", ...) per (device, dtype) group).
    fp32_items = [
        ("a_scalar", torch.tensor(1.25, dtype=torch.float32)),
        ("b_empty", torch.empty((0, 3), dtype=torch.float32)),
        ("c_non_contig", torch.arange(6, dtype=torch.float32).reshape(2, 3).t()),
        ("d_3d", torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)),
    ]
    bf16_items = [
        ("e_bf16", torch.randn(3, 2, dtype=torch.bfloat16)),
        ("f_bf16_1d", torch.randn(7, dtype=torch.bfloat16)),
    ]
    i64_items = [("g_i64", torch.tensor([42, 99], dtype=torch.int64))]

    to_calls: list[tuple[torch.dtype, tuple[int, ...]]] = []
    real_to = torch.Tensor.to

    def recording_to(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if kwargs.get("device") == "cpu" or (args and args[0] == "cpu"):
            to_calls.append((self.dtype, tuple(self.shape)))
        return real_to(self, *args, **kwargs)

    with patch.object(torch.Tensor, "to", recording_to):
        grouped_out: dict[str, torch.Tensor] = {}
        for grp in (fp32_items, bf16_items, i64_items):
            for name, tensor in _snapshot_device_group(grp):
                grouped_out[name] = tensor

    # Exactly 1 coalesced D2H call per (device, dtype) group (3 calls for 7 tensors).
    assert len(to_calls) == 3
    assert to_calls[0] == (torch.float32, (1 + 0 + 6 + 24,))
    assert to_calls[1] == (torch.bfloat16, (6 + 7,))
    assert to_calls[2] == (torch.int64, (2,))

    for name, src in (*fp32_items, *bf16_items, *i64_items):
        dst = grouped_out[name]
        assert dst.device.type == "cpu"
        assert dst.dtype == src.dtype
        assert dst.shape == src.shape
        assert dst.is_contiguous()
        assert torch.equal(dst, src)

    # Verify torch.save / torch.load roundtrip of shared-storage coalesced snapshot.
    ckpt_file = tmp_path / "snap.pt"
    torch.save(grouped_out, ckpt_file)
    reloaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert list(reloaded.keys()) == list(grouped_out.keys())
    for name, expected in grouped_out.items():
        assert reloaded[name].dtype == expected.dtype
        assert reloaded[name].shape == expected.shape
        assert torch.equal(reloaded[name], expected)

    # Empty snapshot returns empty dict.
    assert _cpu_snapshot({}) == {}

    # If a CUDA device is available, exercise full end-to-end CUDA coalescing in _cpu_snapshot.
    if torch.cuda.is_available():
        cuda_views = {
            "w1": torch.randn(3, 4, device="cuda", dtype=torch.float32),
            "w2": torch.randn(2, 5, device="cuda", dtype=torch.float32).t(),
            "b1": torch.randn(4, device="cuda", dtype=torch.bfloat16),
            "b2": torch.randn(2, 2, device="cuda", dtype=torch.bfloat16),
            "cpu_step": torch.tensor(5, dtype=torch.int64),
        }
        cuda_calls: list[torch.dtype] = []

        def rec_cuda_to(self: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            if self.is_cuda and (kwargs.get("device") == "cpu" or (args and args[0] == "cpu")):
                cuda_calls.append(self.dtype)
            return real_to(self, *args, **kwargs)

        with patch.object(torch.Tensor, "to", rec_cuda_to):
            cuda_snap = _cpu_snapshot(cuda_views)
        assert len(cuda_calls) == 2
        assert list(cuda_snap.keys()) == list(cuda_views.keys())
        for name, src in cuda_views.items():
            assert cuda_snap[name].device.type == "cpu"
            assert cuda_snap[name].shape == src.shape
            assert cuda_snap[name].dtype == src.dtype
            assert torch.equal(cuda_snap[name], src.cpu())
