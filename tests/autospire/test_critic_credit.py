from __future__ import annotations

import numpy as np
import pytest
import torch

from autospire.config import RewardConfig
from autospire.training._support import _cpu_snapshot, _snapshot_device_group
from autospire.training.critic_credit import (
    CriticCreditStep,
    auxiliary_targets_numpy,
    continuous_gae_numpy,
    extract_credit_step_arrays,
    step_milestone_rewards_numpy,
)


def test_step_milestone_rewards_exact_totals_and_a10_act3_first_boss_gating() -> None:
    steps = (
        CriticCreditStep(False, battle=0, floor_delta=1, floors_so_far=1),
        CriticCreditStep(True, battle=1, floor_delta=1, act1_boss_delta=1, floors_so_far=2, hp_fraction=0.8),
        CriticCreditStep(False, battle=1, floor_delta=1, floors_so_far=3, hp_fraction=0.8),
        CriticCreditStep(True, battle=2, floor_delta=1, act2_boss_delta=1, floors_so_far=4, hp_fraction=0.6),
        CriticCreditStep(True, battle=3, floor_delta=1, act3_first_boss_delta=1, floors_so_far=5, hp_fraction=0.4),
        CriticCreditStep(True, battle=4, floor_delta=0, floors_so_far=5, hp_fraction=0.3),
    )
    arrays = extract_credit_step_arrays(steps)
    # Default V7 RewardConfig has progress_scale=0.0 (pure victory task reward).
    default_win = step_milestone_rewards_numpy(arrays, victory=True, ascension=10, config=RewardConfig())
    assert float(default_win.sum()) == pytest.approx(4.00)
    assert float(step_milestone_rewards_numpy(arrays, victory=False, ascension=10, config=RewardConfig()).sum()) == 0.0

    cfg = RewardConfig(progress_scale=1.0)

    # A10 victory: 5 floors (0.10) + B1 (0.10) + B2 (0.50) + A10 B3 (1.50) + win (4.00) = 6.20
    a10_win = step_milestone_rewards_numpy(arrays, victory=True, ascension=10, config=cfg)
    assert float(a10_win.sum()) == pytest.approx(5 * 0.02 + 0.10 + 0.50 + 1.50 + 4.00)
    assert a10_win[1] == pytest.approx(0.02 + 0.10)
    assert a10_win[4] == pytest.approx(0.02 + 1.50)
    assert a10_win[5] == pytest.approx(4.00)

    # A9 victory: act3_first_boss_delta is ignored below A10 (no double-counting).
    a9_win = step_milestone_rewards_numpy(arrays, victory=True, ascension=9, config=cfg)
    assert float(a9_win.sum()) == pytest.approx(5 * 0.02 + 0.10 + 0.50 + 4.00)
    assert a9_win[4] == pytest.approx(0.02)

    # A10 loss: victory_reward is not added; progress milestones remain.
    a10_loss = step_milestone_rewards_numpy(arrays, victory=False, ascension=10, config=cfg)
    assert float(a10_loss.sum()) == pytest.approx(5 * 0.02 + 0.10 + 0.50 + 1.50)

    # withhold_progress_until_win=True: losses get 0 total return; wins receive full progress + victory.
    withheld_cfg = RewardConfig(withhold_progress_until_win=True, progress_scale=0.5)
    loss_withheld = step_milestone_rewards_numpy(arrays, victory=False, ascension=10, config=withheld_cfg)
    assert float(loss_withheld.sum()) == 0.0
    win_withheld = step_milestone_rewards_numpy(arrays, victory=True, ascension=10, config=withheld_cfg)
    expected_progress = 0.5 * (5 * 0.02 + 0.10 + 0.50 + 1.50)
    assert float(win_withheld.sum()) == pytest.approx(expected_progress + 4.00)
    assert win_withheld[:-1].sum() == pytest.approx(0.0)
    assert win_withheld[-1] == pytest.approx(expected_progress + 4.00)

    # Cosine progress decay schedule: flat through start_round, cosine down to 0 by end_round.
    scheduled = RewardConfig(progress_scale=0.5, progress_decay_start_round=100, progress_decay_end_round=500)
    assert scheduled.effective_progress_scale(None) == pytest.approx(0.5)
    assert scheduled.effective_progress_scale(1) == pytest.approx(0.5)
    assert scheduled.effective_progress_scale(100) == pytest.approx(0.5)
    assert scheduled.effective_progress_scale(300) == pytest.approx(0.25)
    assert scheduled.effective_progress_scale(500) == pytest.approx(0.0)
    assert scheduled.effective_progress_scale(900) == pytest.approx(0.0)
    base_progress = 5 * 0.02 + 0.10 + 0.50 + 1.50
    assert float(step_milestone_rewards_numpy(
        arrays, victory=False, ascension=10, config=scheduled, round_index=100,
    ).sum()) == pytest.approx(0.5 * base_progress)
    assert float(step_milestone_rewards_numpy(
        arrays, victory=False, ascension=10, config=scheduled, round_index=300,
    ).sum()) == pytest.approx(0.25 * base_progress)
    assert float(step_milestone_rewards_numpy(
        arrays, victory=False, ascension=10, config=scheduled, round_index=500,
    ).sum()) == pytest.approx(0.0)
    assert float(step_milestone_rewards_numpy(
        arrays, victory=True, ascension=10, config=scheduled, round_index=500,
    ).sum()) == pytest.approx(4.00)

    with pytest.raises(ValueError, match="progressDecayStartRound"):
        RewardConfig(progress_scale=0.5, progress_decay_start_round=100)
    with pytest.raises(ValueError, match="progressDecayEndRound"):
        RewardConfig(progress_scale=0.5, progress_decay_start_round=200, progress_decay_end_round=200)


def test_auxiliary_targets_compute_remaining_floors_and_end_of_combat_hp() -> None:
    steps = (
        CriticCreditStep(False, battle=0, floors_so_far=2, hp_fraction=1.0),
        CriticCreditStep(True, battle=1, floors_so_far=3, hp_fraction=0.9),
        CriticCreditStep(True, battle=1, floors_so_far=3, hp_fraction=0.65),
        CriticCreditStep(False, battle=1, floors_so_far=4, hp_fraction=0.65),
        CriticCreditStep(True, battle=2, floors_so_far=5, hp_fraction=0.40),
        CriticCreditStep(True, battle=2, floors_so_far=5, hp_fraction=0.0),
    )
    arrays = extract_credit_step_arrays(steps)
    rem_floors, end_hp = auxiliary_targets_numpy(arrays, victory=False, final_floors=12)
    np.testing.assert_allclose(rem_floors, np.array([10, 9, 9, 8, 7, 7], dtype=np.float32) / 50.0, atol=1e-6)
    # Battle 1 ends at hp 0.65; battle 2 ends at hp 0.0; noncombat steps carry 0.0 (masked out in loss).
    np.testing.assert_allclose(end_hp, np.array([0.0, 0.65, 0.65, 0.0, 0.0, 0.0], dtype=np.float32), atol=1e-6)


@pytest.mark.parametrize("gamma", [0.99, 1.0])
@pytest.mark.parametrize("lam", [0.0, 0.9, 0.99, 1.0])
def test_continuous_gae_spans_battle_boundaries_and_propagates_with_zero_values(gamma: float, lam: float) -> None:
    rewards = np.array([0.02, 0.0, 0.12, 0.02, 4.0], dtype=np.float64)
    values = np.array([0.5, 0.6, 0.8, 1.1, 2.0], dtype=np.float64)
    adv, lam_ret = continuous_gae_numpy(rewards, values, gamma=gamma, gae_lambda=lam)

    expected_adv = np.zeros_like(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        next_v = 0.0 if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v - values[t]
        running = delta + gamma * lam * running
        expected_adv[t] = running
    np.testing.assert_allclose(adv, expected_adv, atol=1e-12)
    np.testing.assert_allclose(lam_ret, expected_adv + values, atol=1e-12)

    # Even when V == 0 everywhere, terminal victory reward reaches step 0 across all battles.
    zero_adv, _ = continuous_gae_numpy(rewards, np.zeros_like(rewards), gamma=1.0, gae_lambda=0.99)
    assert zero_adv[0] > 3.5

    # Monte Carlo mix blends GAE with full return-to-go G_t - V_t.
    mc_adv, _ = continuous_gae_numpy(rewards, values, gamma=1.0, gae_lambda=0.0, monte_carlo_mix=1.0)
    returns_to_go = np.cumsum(rewards[::-1])[::-1]
    np.testing.assert_allclose(mc_adv, returns_to_go - values, atol=1e-12)


def test_continuous_gae_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="one frozen Critic value"):
        continuous_gae_numpy(np.ones(2), np.ones((2, 2)))
    with pytest.raises(ValueError, match="one frozen Critic value"):
        continuous_gae_numpy(np.ones(3), np.ones(2))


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

    orig_val = snap["fp32_scalar"].clone()
    views["fp32_scalar"].fill_(-99.0)
    assert torch.equal(snap["fp32_scalar"], orig_val)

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

    ckpt_file = tmp_path / "snap.pt"
    torch.save(grouped_out, ckpt_file)
    reloaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert list(reloaded.keys()) == list(grouped_out.keys())
    for name, expected in grouped_out.items():
        assert reloaded[name].dtype == expected.dtype
        assert reloaded[name].shape == expected.shape
        assert torch.equal(reloaded[name], expected)

    assert _cpu_snapshot({}) == {}


def test_native_materialization_accumulates_floor_deltas_and_preserves_hp_on_sentinel() -> None:
    from pathlib import Path

    from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
    from autospire.engine.native import default_extension_path, load_native_extension
    from autospire.engine.rollout import NativeRollout
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.rollouts.native_steps import materialize_completed_slot

    root = Path(__file__).resolve().parents[2]
    fork = root / "vendor" / "spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("compiled libspire_native not present")

    vocab = InstalledVocabulary.load(load_native_extension(fork), root, fork)
    engine = NativeRollout.new_batched(
        vocab, [("Ironclad", "SEED1", 0, "r-floor-test", 0, 7, True, False)],
        workers=1, capacity=1, privileged=True, max_steps=600, timeout_ms=10_000, retries=0,
    )
    completed = None
    try:
        while completed is None:
            batch, ended, done = engine.take_batch(1, 1, 65536, 5000)
            if ended:
                completed = ended[0]
                break
            if batch is None:
                assert done
                break
            engine.submit_batch(batch, [0], [0.0], None)
    finally:
        if completed is None:
            engine.close()

    assert completed is not None and completed.failure is None
    try:
        attempt = materialize_completed_slot(
            completed,
            engine=engine,
            policy_id="test",
            privileged=True,
            audit=False,
            diagnostic=False,
            scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH,
        )
    finally:
        engine.close()

    assert attempt.row.get("failure") is None and attempt.run is not None
    credit = attempt.run.critic_credit
    progress = attempt.run.progress
    assert credit is not None and progress is not None and len(credit) > 0
    total_floors = sum(progress.floors_by_act)
    assert total_floors >= 2
    assert sum(step.floor_delta for step in credit) == total_floors
    # floors_so_far must track exact cumulative floors before each step (monotonic 0..total_floors).
    running = 0
    for step in credit:
        assert step.floors_so_far == running
        assert 0.0 <= step.hp_fraction <= 1.0
        running += step.floor_delta
    assert running == total_floors
    # When terminal after-frame emits sentinel -1.0, hp_fraction falls back to before-frame HP (> 0).
    assert credit[-1].hp_fraction > 0.0
    arrays = extract_credit_step_arrays(credit)
    rem_win, hp_win = auxiliary_targets_numpy(arrays, victory=True, final_floors=total_floors)
    _, hp_loss = auxiliary_targets_numpy(arrays, victory=False, final_floors=total_floors)
    assert rem_win[0] == pytest.approx(total_floors / 50.0)
    assert rem_win[-1] <= rem_win[0]
    assert hp_win[-1] == pytest.approx(credit[-1].hp_fraction)
    assert hp_loss[-1] == pytest.approx(0.0)
