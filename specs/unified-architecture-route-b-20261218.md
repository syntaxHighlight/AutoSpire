# 统一全流程 Route B、共享主干 Critic 与原生单步多选架构重构

Phase 1A 已通过本地验收 · Phase 1B 已完成 L4 实机验收 · 2026-12-18

## 问题与依据

基于 2048 轮六角色 L4 正式训练（`scene-l12-d256-20261218`，36.19M 决策）与第 2 轮 L4 性能验收报告（[learner-kernels-cohort-20261218.json](../reports/learner-kernels-cohort-20261218.json)），重构前的架构存在四类耦合的算法与系统瓶颈：

1. **RLOO / GAE 交替模式导致 Critic 目标分布剧烈冲突**：前 7 轮 GAE 用截断 `TD(λ)` 自举目标（`gaeHorizon=192`、`betweenCombatLambda=0.90`）将 51-bin HL-Gauss Critic（`sigma_ratio=0.75`）压成极窄分布（战斗 `pred_std=0.042`、局外 `0.015`）；第 8 轮切回 RLOO 的全流程 MC 目标（`std=0.132`）后，长尾样本触发 `-log p` 尖峰，`c_loss` 翻倍、`gnorm` 飙至 `10–18`。同时 Actor 与 Critic 共享单一 `maxGradNorm=3.0`，导致 RLOO 策略梯度被连带压缩超过 80%。
2. **Critic 表征盲区与 `stop_gradient` 限制**：Critic `EV` 长期停在 `0.144`（局外 `0.091`）。现行 `CriticHead` 仅 3 层且六角色完全共享无角色条件化，在主干出口 `H` 处截断梯度（`stop_gradient`），且 `differenceWeight=0.0` 下 12 层主干缺乏稠密价值/动力学监督。
3. **双模式采集与后继打包耦合**：GAE 模式依赖 96 线程 `SegmentCollector` / 暂停局 / `HISTORY_PREFIX` / `bootstrap_value`，造成采集端 GPU 利用率仅 `21.6%`；而第 2 轮新增的快速历史排序 cohort 打包与跨 cohort 角色专家合批条件限定了 `not any(e.covered)`，开启后继预测（`differenceWeight > 0`）时会退回慢路径。
4. **多选前缀打包的历史包袱**：`vendor/spire-sim/spire_native/src/sim/training_actions.rs` 与 `selection.rs` 原生就以单步动作（`SELECT_ONE` / `FINISH_SELECTION` / `CANCEL`）运行，且 `src/training/frame.rs` 已将 `selection` 实体与 `"selected"` 边编码入场景；仅因兼容早期 C# `sts2-cli`，`native_frame.py` 与 `spire_native/src/training/*` 人为将其重新折叠为复合根动作 + `prefix()` 回调，在 Python 侧引入整套 `choice_prefixes` / `prefix_scorer` / `_prefix_executor` / `continuations.clone()` 复杂分支。

## 解决方案与现行契约

遵循开发期主线契约（不保留旧检查点、旧配置兼容或双模式回退分支），直接重构为统一单模式架构：

### A1. 原生单步多选展开（[arch-001](../issues/arch-001.md)）
- 在 `vendor/spire-sim/spire_native/src/training/{session,rollout,frame,trajectory,batch,settle}.rs` 中移除多选前缀打包与 `prefix()` RPC（删除 `training_rollout_prefix`、`spire_prefix_indices`、`Choice::root`、`selection_root`、`Sample`/`Slot` 的 `picks` 及 `training_trajectory_logps` 前缀路径编码）。
- 简化 `session.rs` 的 `automatic()`：保留通用 1-候选强制步自动推进（如必选 1 张或选满后仅剩 `FINISH_SELECTION`），多候选时直接作为普通单步决策返回。保留 `frame.rs` 对 `selection` 实体（`min_total`/`max_total`/`can_cancel`/`can_finish`/`selected_count` 等）与 `"selected"` 边的完整编码，确保单步多选的连续性（`continuity` / `observed`）合法。
- 在 Python 侧彻底删除 `RecipeChoice`、`RecipeChoicePrefix`、`ScoredChoicePrefix`、`choice_prefixes`、`selection`、`prefix_scorer`、`choice_bounds`、`_ChoiceContext`、`_PrefixInputs`、`_prefix_executor`、`continuations.clone()`、`sample_prefixes*` 与 `_prepare_training_prefixes`（覆盖 `engine/`、`rollouts/`、`representation/`、`recipes.py`、`torch_model/`、`bench_frozen.py`）。100% 动作走统一根动作头与 Actor CUDA Graph。
- 重新编译并安装 Rust `spire_native` 动态库与 PyO3 扩展，确认加载新二进制无符号缺失。

### A2. 统一全流程 Route B 信用分配（[arch-002](../issues/arch-002.md)）
- 删除 `src/autospire/rollouts/segments.py` 及全部 GAE 片段池、暂停局、`HISTORY_PREFIX`、`prime_histories`、`bootstrap_value`、`bootstrapRounds`、`rlooEveryRounds`、`gaeHorizon`、`betweenCombatLambda`、`CreditMode` 分支。100% 采集统一走 `NativeRollout` 同种子整局组采集。
- 重写 `src/autospire/training/critic_credit.py` 与 `rloo_math.py`：
  - **局外决策（`not step.in_combat`）**：同种子组内留一法相对优势 $A^{\text{RLOO}}_k = R_k - \frac{1}{K-1}\sum_{j\neq k} R_j$。平局组局外优势为 0，但**不能**跳过整组 Actor 前反向，组内战斗步仍正常产生战斗 GAE 策略梯度。
  - **战斗决策（`step.in_combat`）**：基于冻结 Critic 剩余进度预测 $V_t \in [0, 1]$，令 $P_t = S_t + V_t$。同场战斗内（`steps[t+1].in_combat and steps[t+1].battle == step.battle`）按 $\delta_t = P_{t+1} - P_t$、$A_t = \delta_t + \lambda_{\text{combat}} A_{t+1}$ 递推；战斗末步若后续仍有步 $t+1$（战后状态），$A_t = P_{t+1} - P_t$ 并截断递推；若为真实终局步，$A_t = R - P_t$。
  - **Critic 目标**：全部步（战斗 + 局外）统一为无偏全流程 MC 剩余进度 $y_t = \operatorname{clip}(R - S_t, 0, 1)$。
  - 保持分阶段独立 RMS 归一化（`combat_scale` / `between_scale` + `advantageNormFloor`）与 `balancedByPhase`（战斗/局外策略损失各占 50%）。

### A3. 共享主干联合反传、Critic 补强、独立裁剪与后继打包打通（[arch-003](../issues/arch-003.md)）
- **Critic 补强与 `VisibleRound` BF16**：
  - `CriticHead` 新增轻量角色嵌入（启用 `characterExperts` 时加到 query token），`layers` 默认 `3 -> 4`，HL-Gauss `sigma_ratio` 可配置（`critic.hlGaussSigmaRatio`）默认 `1.25`。
  - `VisibleRound` 默认改为 `torch.bfloat16` 存储。
- **单遍联合管线与解除 `stop_gradient`**：
  - 删除 `_CachingCriticRLOOModel` 及双遍 Critic 缓存/回退分支。
  - **Phase A（冻结估值）**：用 `torch.no_grad()` + BF16 `VisibleRound` + cohort 历史读出跑一遍轻量 `CriticHead` 前向拿到整轮 $V_t$ → 计算战斗 GAE + 局外 RLOO 优势与全局分阶段 RMS 尺度 → **进入反向前立刻释放 `VisibleRound`**。
  - **Phase B（唯一一遍统一前反向）**：所有步按历史长度排序打成共享 cohort，并跨 cohort 按角色专家合批（解除 `not any(e.covered)` 限制，使 `differenceWeight > 0` 同样走统一 shared-cohort 路径）。每个 microbatch 只跑一次 12 层主干得到 `H`，同时喂给：
    1. `ActionHead(H)` → Policy + Entropy；
    2. `CriticHead(_ScaleGrad.apply(H, critic_trunk_grad_scale), private_tokens)` → MC HL-Gauss（零开销自定义 autograd Function `_ScaleGrad`，前向恒等、反向将传向主干 `H` 的梯度乘以 `criticTrunkGradScale` 默认 `0.5`，`CriticHead` 自身参数仍按 `1.0×` 训练）；
    3. `SuccessorHead(H, action)` → `differenceWeight > 0` 时保留独立薄头 `M` + 逐行归一化 EMA 目标 + `H` 出口对策略梯度 `g_pol` 的非对称 PCGrad 与 `differenceGradCap: 0.2`，再合并 `g_critic` 与投影后的 `g_diff`。
  - 无选择步（`has_choice=False`）但有 Critic/后继监督时纳入同一 microbatch，不开辟额外主干 pass。
- **梯度观测与独立裁剪**：
  - 记录主干出口诊断 `criticTrunkGradCos` 与 `criticTrunkGradRatio`。
  - 拆分梯度裁剪：Actor/Trunk/History/Successor 用 `maxGradNorm: 3.0`，Critic 头（`model.critic.*`）用 `criticMaxGradNorm: 1.5`，分别记录 `actorGradientNorm`/`actorGradientClipScale` 与 `criticGradientNorm`/`criticGradientClipScale`。

### A4. 默认配置升级与本地全量验收（[arch-004](../issues/arch-004.md)）
- [configs/training/rloo-all-characters.yaml](../configs/training/rloo-all-characters.yaml)：移除 `bootstrapRounds`/`rlooEveryRounds`/`gaeHorizon`/`betweenCombatLambda`；设为 `groupsPerRound: 32`、`groupSize: 4`、`rolloutConcurrency: 128`、`rolloutBatchSize: 64`、`onlineMaximumInFlight: 128`、`learningRateSchedule: cosine`、`warmupUpdates: 32`、`decayUpdates: 2560`、`minLearningRateRatio: 0.1`、`maxGradNorm: 3.0`、`criticMaxGradNorm: 1.5`、`criticTrunkGradScale: 0.5`、`betweenCombatEntropyWeight: 0.006`、`differenceWeight: 1.0`、`differenceGradCap: 0.2`、`sceneEncoderEmaDecay: 0.98`。
- [configs/models/scene-l12-d256.yaml](../configs/models/scene-l12-d256.yaml)：`critic.layers: 4`、`critic.hlGaussSigmaRatio: 1.25`；升级 `src/autospire/config.py` 中的 `RECIPE_MODEL_ARCHITECTURE`。
- 全量本地验证通过：`cargo test`、`uv run ruff check .`、`uv run ty check`、`uv run pytest -q` 及本机 CPU 小规模 `autospire train --debug-validation`（含真实单步多选、行为 logP 审计、Critic 主干梯度、后继 PCGrad、检查点保存与恢复）。

### A5. L4 实机 A/B 与 `boto3` R2 冒烟（[arch-005](../issues/arch-005.md)，Phase 1B）
- 在 Phase 1A diff 与本地测试复核通过后执行：L4 上跑 `--debug-validation`、128 轮 `differenceWeight: 1.0` vs `0.0` A/B 对照及 `boto3` R2 远端上传冒烟，产出 `reports/unified-route-b-ab-20261218.md` 与 JSON 摘要。

## 验收清单

- [x] **A1（`arch-001`）**：Rust `spire_native` 与 Python 彻底移除 `choice_prefixes` / `prefix_scorer` / `_prefix_executor` / `continuations.clone()`，`cargo test` 与多选单步展开回归通过。
- [x] **A2（`arch-002`）**：`segments.py` 与双模式交替彻底删除，Route B 信用公式（含平局组战斗步保留、战斗出口截断、全流程 MC Critic）单测通过。
- [x] **A3（`arch-003`）**：Critic 角色嵌入 + 4 层 + `sigma_ratio=1.25` + `VisibleRound` BF16 + 共享主干单遍联合反传 + 独立梯度裁剪 + 后继头与 shared-cohort 打包打通，梯度/数值单测通过。
- [x] **A4（`arch-004`）**：默认配置与架构身份更新，`ruff check`、`ty check`、`pytest -q` 与本机 CPU `--debug-validation` 端到端冒烟全绿。
- [x] **A5（`arch-005`）**：L4 `--debug-validation`、128 轮 `differenceWeight` A/B、六角色留出与 `boto3` R2 冒烟完成，记录逐阶段基线并按用户要求保留 `autospire-test` 供 Phase 2 使用。

## Phase 1A 本地验收记录

2026-12-18 在最终 Rust 构建上完成验收。Cargo 测试 46 项通过，`uv run ruff check .`、`uv run ty check` 通过。`uv run pytest -q` 通过 827 项，跳过 139 项，默认筛选排除 59 项。

CPU 小规模新训和恢复均启用 `--debug-validation`，两轮 4 局共 210 个决策，含 12 次单选与 1 次主动确认。最大行为 logP 误差约 `1.19e-7`，9,731 行 BF16 可见数据全部复用并比对。两轮 Critic 主干梯度均非零，后继梯度有效范数比约为 `0.2`。运行参数和逐轮结果见 [arch-004](../issues/arch-004.md)，分批和梯度边界见 [ADR-0013](../docs/adr/0013-unified-route-b.md)。

本地验收未使用云 GPU。

## Phase 1B 实机验收记录

2026-12-18，提交 `5c9a04fc` 通过 L4 两轮 32×4 调试审计。原会话中断后，A 组保留原训第 1–71 轮，从 R2 完整恢复并在 `autospire-test` 续训第 72–128 轮。B 组在该实例从头训练 128 轮。两组种子均为 20261205，六角色留出各 384 局，第一幕 Boss 胜率分别为 28.39% 和 22.14%，均层 18.55 和 17.33。

A 续训与 B 新训均正常退出，已核对 boto3 最终检查点、面板与事件归档。Phase 2 使用第 74–128 轮共同窗口，分阶段耗时和 GPU 遥测见[实机报告](../reports/unified-route-b-ab-20261218.md)与[逐轮数据](../reports/unified-route-b-ab-20261218.json)。按用户要求保留现有 `autospire-test`，由用户自行释放。
