# 长期训练实验记录

本文记录主线长跑实验的版本边界、关键阶段指标与跨版本续训依据，确保后续分析时能准确区分不同游戏版本与架构代际下的训练轨迹。

## 架构代际与版本边界总览

| 代际 | 检查点格式 | 关键架构与算法边界 | 关联 ADR |
| --- | --- | --- | --- |
| **V1–V2（历史）** | `autospire-checkpoint-v4` | Route B 分域信用 + 特权 3 头 Critic；覆盖 STS2 `v0.114.0 -> v0.115.0` 升级 | [ADR-0001](adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0003](adr/0003-rloo-combat-gae-and-privileged-critic.md) |
| **V3–V5（历史）** | `v5` → `v6` → `v7` | 场景 MoE、采样期异步 Critic、离线软标签 Bootstrap、牌堆分组直入主干与单胜率 RLOO | [ADR-0004](adr/0004-v3-scene-moe-and-distillation.md) · [ADR-0005](adr/0005-v4-simplified-architecture.md) · [ADR-0006](adr/0006-v5-rloo-and-value-design.md) · [ADR-0007](adr/0007-direct-pile-groups.md) |
| **V6（历史）** | `autospire-checkpoint-v8` | 从零起步统一 RL、128-bin HL-Gauss 分布 Critic、连续 GAE、EMA 与平滑课程（`v6-l12-d512-rl` 跑至 `R4864` 五角色达 A5–A9，诊断出愚者长视野衰减与选项灭绝问题） | [ADR-0008](adr/0008-v6-from-scratch-rl.md) |
| **V7（历史）** | `autospire-checkpoint-v9` | 双时间尺度 SMDP GAE、去中心化分场景 Softcap、`L_tail`、解耦 `D_lag`/`D_update` 自适应 KL 与零 Token 公开增强 | [ADR-0009](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md) |
| **V8（现行主线）** | `autospire-checkpoint-v10` | Rust 定宽 `32+32` 打包、`StructuredTokenEncoder`、12 层全角色 MoE（无 `sceneExperts`、`ReLU²` FFN）、稠密 `[B, K_max]` SDPA 动作头、2 层 Cross-Attention 4 头 Critic、连续流式采样与 FDR | [ADR-0010](adr/0010-v8-structured-fixed-width-architecture.md) |

---

## V8 主线实验（现行，`autospire-checkpoint-v10` / STS2 `v0.115.0`）

> [!NOTE]
> **版本边界说明**：自 V8 起采用定宽规整化输入契约与 `autospire-checkpoint-v10`（含可选 `ema_model.pt`），不兼容历史 V4–V7 检查点。主线默认配置为 [`scene-l12-d512-v8.yaml`](../configs/models/scene-l12-d512-v8.yaml) + [`ppo-256x1-g4-v8.yaml`](../configs/training/ppo-256x1-g4-v8.yaml)（或高并发流式档位 [`ppo-512x1-g4-v8.yaml`](../configs/training/ppo-512x1-g4-v8.yaml)）。

### 阶段记录模板（待 V8 长跑里程碑归档后填写）

- **实验名 / 硬件 / 存储**：`<exp-name>` · `<GPU>` · `s3://autospire`
- **模型与训练配置**：`configs/models/scene-l12-d512-v8.yaml` + `configs/training/ppo-512x1-g4-v8.yaml`（`asyncPipelineLag: 6`、`restartFraction: 0.25`）
- **运行效率**：总耗时 / 平均 GPU 利用率 / 峰值显存 / 稳态吞吐（`dec/s`）
- **留出贪心评估（EMA 权重，固定 A10 / 课程前沿，每角色 256 种子）**：

| 角色 | 课程前沿 | 课程留出胜率 | 固定 A10 胜率 | 平均楼层 | 关键诊断（`dead_option_frac` / `update_kl`） |
| --- | ---: | ---: | ---: | ---: | --- |
| 故障机器人（Defect） | — | — | — | — | — |
| 铁甲战士（Ironclad） | — | — | — | — | — |
| 储君（Regent） | — | — | — | — | — |
| 静默猎手（Silent） | — | — | — | — | — |
| 亡灵契约师（Necrobinder） | — | — | — | — | — |
| 愚者（Fool） | — | — | — | — | — |

---

## 历史实验归档（V4–V7 阶段结论摘要）

- **V4 / V5（`v4-l12-d384-a8-rl` / `v5-l8-d256-rl`）**：验证了离线软标签 Bootstrap（`12,000` 局 / `7.27M` 步）、采样期异步 Critic 与直接牌堆分组；同时在 A10 暴露出 `1/√L` Critic 偏差与单战截断 GAE 的跨战斗信用断裂（实证分析见 [ADR-0006](adr/0006-v5-rloo-and-value-design.md) 与 [ADR-0008](adr/0008-v6-from-scratch-rl.md)）。
- **V6（`v6-l12-d512-rl`，`R0 → R4864`，STS2 `v0.115.0`）**：从零训练 `L12·D512·H8` + 128-bin HL-Gauss Critic，至 `R4864` 时五角色攀升至 A5–A9（Defect A9 `21.9%`、Ironclad A8 `48.8%`、Regent A7 `52.3%`、Silent A6 `59.0%`、Necrobinder A5 `52.5%`），但愚者长期停滞 A0 `43%–50%`；该实证直接催生了 V7 双时间尺度 SMDP GAE 与防死锁动作头（完整诊断见 [ADR-0009](adr/0009-v7-dual-timescale-rl-and-plateau-escape.md)）。

---

## 历史实验归档（V1–V2）：`g4-l16-d384-48x4-4096-20261223`

- **硬件与存储**：Colab G4（`NVIDIA RTX PRO 6000 Blackwell 96GB`），检查点与在线面板统一托管于 `s3://autospire`。
- **模型配置**：历史 V1 配置 `configs/models/scene-l16-d384-a100.yaml`（`L16-D384`, `heads=6`, 后 8 层角色 MoE，4 层特权 HL-Gauss Critic，总参数 71.8M / 激活参数 42.2M）。
- **训练配置**：历史 V1 配置 `configs/training/rloo-48x4-g4.yaml`（每轮 `48 × 4 = 192` 局并发，`ppoEpochs=2`，`targetKl=0.015`，`lr=4.2e-4` WSD 恒定学习率）。

### Phase 1：Rounds 0 → 4,096（STS2 `v0.114.0`，v1.0.0 之前）

> [!NOTE]
> **版本边界说明**：本实验前 **4,096 轮**均在旧版 **STS2 `v0.114.0`** 规则与机制下完成（早于 `v0.115.0` 平衡性补丁及 AutoSpire `v1.0.0` 仓库清理）。

- **运行效率**：总耗时 `74,109 s`（约 **20.6 小时**），平均 GPU 利用率 **95.5%**，峰值显存 **71.9 GiB**，终轮吞吐 **5,525 dec/s**。
- **Round 4,096 训练指标**：`mean_floors = 44.27`，`win_rate = 56.25%`，`act1_boss_win_rate = 96.88%`，`critic_ev = 0.693`，`difference_loss = 0.0110`。
- **Round 4,096 留出贪心评估**（每角色 64 局，共 384 局，按当前课程进阶）：

| 角色 | 课程进阶 | 胜率（胜场/64） | 平均楼层 | Act 1 Boss 胜率 |
|---|---:|---:|---:|---:|
| 故障机器人（Defect） | **A7** | **59.4%**（38/64） | 44.73 | 96.9% |
| 铁甲战士（Ironclad） | **A6** | **65.6%**（42/64） | 42.14 | 93.8% |
| 储君（Regent） | **A4** | **73.4%**（47/64） | 45.75 | 96.9% |
| 静默猎手（Silent） | **A4** | **57.8%**（37/64） | 43.02 | 95.3% |
| 亡灵契约师（Necrobinder） | **A4** | **53.1%**（34/64） | 40.91 | 89.1% |
| 愚者（Fool） | **A0** | **50.0%**（32/64） | 42.30 | 92.2% |

在 `v0.114.0` 版本中，其余五角色均已稳步推进至 **A4–A7** 且胜率维持在 **53%–73%**，而愚者因旧版数值偏弱仅停留在 **A0**（刚触及 50.0% 晋级线）。

---

### Phase 2：Rounds 4,096 → 8,192（AutoSpire `v1.0.0` / STS2 `v0.115.0`）

- **续训方式**：在 Round 4,096 检查点（`autospire-checkpoint-v4`）上无缝续训至 **8,192 轮**，保持 `ppoEpochs=2`。
- **版本升级与兼容性**：切换至 AutoSpire `v1.0.0` 与 **STS2 `v0.115.0`**（含 18 张愚者卡牌加强与 4 张亡灵契约师调整）。升级前后词表不变量完全一致（`table_size == 4302`，`critic_move_count == 330`，招式 ID 映射零变化），可直接复用 Phase 1 全部模型与优化器状态。
