---
id: task-061
title: 采样期异步攒批 Critic 估值：彻底消灭 VisibleRound 与 Phase A
status: done
category: enhancement
triage: ready-for-agent
depends_on: [task-057, task-060]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的 Critic 估值数据流重构（US-3）：将冻结 Critic 估值前移至训练采样期异步攒批执行，彻底消灭双槽数 GB 的 `VisibleRound` 显存缓存与 Learner 整个 Phase A GPU 循环，同时消除 Lag-1 下的跨版本表征错位。

## 必要上下文

- 当前 Lag-1 双缓冲流水线中，`VisibleRound`（`visible_round.py` 164 行）在 GPU 常驻缓存整轮上一轮权重 `θ_{r-1}` 算出的 Policy 主干可见行，随后 Learner Phase A 用最新权重 `θ_r` 的 Critic 读取（实为跨版本 `Critic(θ_r) ∘ Policy(θ_{r-1})`），并重复执行 `plan_critic_batch`、H2D 与 `hidden_map` 编码。
- 已确认的硬事实：
  1. `critic_inputs.py` 中全部特权信息（`draw_order`、`encounters`、`enemy_moves`、`unknown_rooms`、`hidden_map`）在采样时刻的原生帧中 100% 已知；
  2. 需要估值的决策步 100% 经过 Actor 采样；
  3. 仅在训练采样开启 `record_critic_values=True` 时，以 `context.detach()` + 特权列单向只读跑 Critic，产出 4 个 float `q1..q4`（16 字节/步），公开策略与 `eval` / `autospire play` 路径完全不接触特权列。
- 依赖 `task-057`（Rust 单通 Critic 打包）与 `task-060`（V4 精简 Critic 模型）。

## 交付范围

- **彻底删除 `VisibleRound` 与 Phase A GPU 循环**：
  - 删除 `src/autospire/torch_model/visible_round.py` 及所有双槽缓存、`visible_bytes` 显存扣除、跨流 `record_stream` 同步、`compare_visible` 审计；
  - 删除 `rloo_plan.py` 中 `plan.critic_batches` / `critic_features` 规划及 `rloo_credit.py` 中 `_prefetch_critic` / `_frozen_credit` 的 GPU 前向循环。
- **采样期异步攒批 Critic 估值**：
  - Actor 采样批次产出 `action_ordinal` 后**立即回传 Rust 推进下一步**，避免阻塞模拟器；
  - 将该批有效步的 `context.detach()` 与原生特权列异步推入攒批队列（默认攒 4–8 个 Actor 批，约 256–512 步，或轮末排空），**直接复用 Learner 同一套 V4 Critic 前向路径**一次性算出每步 `q_probs[N, 4]`（FP32，严格自洽的 `Critic(θ_{r-1}) ∘ Policy(θ_{r-1})`）并按步键写回轨迹；
  - 评估（`autospire eval`）与实机推理（`autospire play`）不启用该路径，保证零特权读取与零额外开销；
  - 扩展 `install_actor_weights` 使用 `_foreach_copy_` 同步刷新 3 层 Critic 权重至 Actor 副本。
- **离线补算入口与列式 NumPy 信用分配**：
  - 为无采样器的纯离线测试/调试入口保留显式 `critic_forward` 补算路径；
  - 重构 `rloo_credit.py`、`critic_credit.py`、`rloo_math.py` 与 `adaptive_schedules.py`，使步级元数据全程以列式 NumPy 数组贯穿（消除每轮 ~10万+ 步 Python 对象属性遍历、元组装箱与 `observe_episode_step_scales` 主线程重遍历），且合并有限性检查消除二次 D2H 同步。

## 验收条件

- [x] `visible_round.py`、双槽 GPU 缓存及 Learner Phase A GPU 前向循环已彻底移除，显存规划不再扣除 `visible_bytes`。
- [x] 训练采样期异步攒批 Critic 估值正常工作：采样回传动作不被 Critic 阻塞，攒批复用 Learner 同款 Critic 产出有效有限的 `q1..q4`；单测验证采样期异步估值与离线同权重 `critic_forward` 数值误差在 BF16 预期容差内。
- [x] 信息隔离测试证明：`eval` 与 `autospire play` 路径完全不触发 Critic 或特权列读取；公开策略前向无任何特权梯度或特征输入。
- [x] `rloo_credit` / `critic_credit` / `rloo_math` / `adaptive_schedules` 已切为列式 NumPy 贯穿，GAE、RLOO 残差控制变量与因果步数自适应 λ 数值与重构前一致。
- [x] 公共校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels`。

## 验证证据

- 已删除 `src/autospire/torch_model/visible_round.py` 与 Learner Phase A GPU 推理循环；`RecipeActor` 采样后立即 `submit_batch` 回传 Rust，再异步攒 6 批（384 步）复用 Learner `CriticHead` 与 `pack_actor_critic_batches_native` 产出 `q1..q4`。
- 新增 `tests/autospire/test_v4_sampling_critic.py`（6 passed）覆盖异步非阻塞顺序、离线等价（`atol=1e-5`）、`eval`/`play` 隔离与 3 层 Critic `_foreach_copy_` 刷新。
- `ruff check`、`ty check` 与全仓 `pytest -q tests/autospire tests/kernels`（1,285 passed, 0 failed）全部通过。
