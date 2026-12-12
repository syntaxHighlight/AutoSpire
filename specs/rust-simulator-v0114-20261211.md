# 集成规格：进程内 Rust 模拟器（STS2 v0.114.0）与 C# 引擎收敛

- 关联工单：[sim-000](../issues/sim-000.md)、[sim-001](../issues/sim-001.md)、[sim-002](../issues/sim-002.md)、[sim-003](../issues/sim-003.md)、[sim-004](../issues/sim-004.md)
- 参考仓库：`https://github.com/Nastu-Koi/Spire-model`（`native_sim/`）
- 上游纯 Rust 引擎：`https://github.com/tfriedel/spire-mentor.git` @ `7d6d9e97d5a21e307c4afcd0b2d3eca1c4fecbbb`

---

## 1. 架构决策：单主线高速引擎 + 轻量原版 DLL 真值源

| 角色 | 实现载体 | 职责边界 |
|---|---|---|
| **唯一高速训练与大规模评估引擎** | 进程内 Rust 模拟器（`sts2-core` + `sts2-content` + `spire-campaign` + AutoSpire 适配层） | 承担全部自玩采样、多并发 rollout、本地 M4 Pro 与 Colab L4/A100 训练与评估；运行时**零 `.NET 9`、零 `sts2.dll`、零跨进程 IPC** |
| **轻量真值源（Oracle）** | 收敛后的原版 `sts2.dll` 访问工具（见 [sim-004](../issues/sim-004.md)） | 仅保留单局启动、动作执行、静态目录/词表导出与同种子规则对拍；退役高并发进程池、Colab `.NET 9` 打包与 C# 性能热路径 |

---

## 2. 上游 Rust 模拟器剖析（`Nastu-Koi/Spire-model/native_sim/`）

### 2.1 依赖与构建链路

1. **核心 Crate**：
   - `sts2-core`、`sts2-content`、`sts2-srchash`：来自 `tfriedel/spire-mentor` 固定 commit `7d6d9e97d5a21e307c4afcd0b2d3eca1c4fecbbb`（`sts2-rs/crates/*`），并按 `native_sim/tools/build_campaign.py` 自动打上 `native_sim/campaign/patches/` 中的 v0.114.0 规则与观测补丁（含 `critic-monster-ai.patch`、`rng-state.patch`、`combat-selector-*.patch` 等）。
   - `spire-campaign`：封装 `sts2_core::RunManager`，提供完整整局推进、公开状态投影（`actors_public`、`cards_public`、`items_public`、`map_public`、`memory_public`、`action_inputs`、`phase_inputs`、`reward_rerolls`）以及特权价值头观测（`privileged.rs` + `critic_moves.rs`）。
   - `versions/*.json`：v0.114.0 静态内容快照（`actors.json`、`cards.json`、`characters.json`、`rewards.json`、`rooms.json`、`public-*.json.gz`）。
2. **跨平台构建**：
   - 标准 Rust 工具链（`cargo build --release`），**构建与运行均不依赖原版游戏文件**。
   - macOS ARM64 产出 `.dylib`，Colab Linux x86_64 产出 `.so`；`scripts/prepare_colab.sh` 在 `sim-002` 中新增 Rust 构建路径（或预编译产物缓存），`sim-004` 后彻底移除 Colab `.NET 9` 安装步骤。
   - 需注意线程局部 `ModifierArena::ACTIVE` 清理（参考 `spire_native` 的 `ClearActiveGuard`），避免多线程池复用 OS 线程时跨局污染能量修改器状态。

### 2.2 游戏版本与内容升级（`v0.111.0` → `v0.114.0`）

- 当前 AutoSpire：`v0.111.0+41cef1ea`（build `24724944`），5 角色（`Ironclad`, `Silent`, `Defect`, `Regent`, `Necrobinder`）。
- 目标 Rust 模拟器：**`v0.114.0`**，支持 **6 角色**（新增第 6 角色 `Fool` / 愚者）以及 v0.112–v0.114 的卡牌、遗物、事件、药水与敌人机制更新。
- **词表与配置影响**：
  - 按 `AGENTS.md` 开发阶段单主线契约，不保留旧 v0.111.0 存档或旧词表兼容分支；
  - 从 v0.114.0 静态快照重新生成 `data/catalog-v0114.json`（保留原版 `sts2.dll` 导出核对）；
  - 现有 5 角色模型配置（`scene-20m-mingru-critic.yaml`、`scene-52m-mingru-critic.yaml`）可直接运行于 v0.114.0，后续按需在 `characterExperts.characters` 中加入 `Fool`。

---

## 3. AutoSpire 协议契约映射与缺口清单

AutoSpire 的模型与训练栈通过 `src/autospire/engine/session.py` 消费三大结构：`PublicReply` 控制面、`DecisionRecipes`（实体配方 + 关系边 + 合法动作 + 嵌套多选前缀）以及 `CriticInputs`。

| AutoSpire 契约项 | `spire-campaign` 现状 | 缺口与 `sim-002` 改造方案 |
|---|---|---|
| **整局生命周期与种子 RNG**（`start_run` / `exact`） | `RunManager` + `rng-state.patch` 支持确定性种子与 6 角色、A0–A10 | 在适配层暴露 `standard_unlocked` 幕池开局，并与原版 v0.114.0 DLL 抽样核对同种子首幕/开局一致性 |
| **公开场景实体与关系边**（`DecisionRecipes`） | `spire-campaign` 已完整投影公开实体（手牌/牌堆/敌人/意图/遗物/药水/地图/事件/商店/奖励） | 编写轻量 Rust/Python 转换层，直接产出 AutoSpire 的 `DecisionRecipes` 结构（实体配方行、段偏移、关系边），不引入 `Spire-model` 的 v7 专用编码器 `enc/` |
| **合法动作与嵌套多选前缀**（`RecipeChoice` / `publish_prefix`） | `action_inputs.rs` + `combat-selector-*.patch` + `ConfirmGrant` 已覆盖全部单选与多选交互 | 在适配层映射为 AutoSpire 的根动作序数 + 增量前缀合法集（`add` / `submit` / `cancel`），覆盖选牌、弃牌、升级、商店、事件与多目标选择 |
| **特权价值头输入**（`CriticInputs`） | `privileged.rs` + `critic_moves.rs` 已按 `DRAW` / `NORMAL_ENCOUNTER` / `ELITE_ENCOUNTER` / `ENEMY_MOVE` / `UNKNOWN_ROOM` 导出特权行 | 字段语义与 AutoSpire `CriticTokenKind`（5 类）高度一致，直接映射并核对敌人招式符号表对齐 |
| **并发采样与隔离** | `RunManager` 单实例无全局可变状态（配合 `ClearActiveGuard`） | 通过 C ABI（`ctypes`）或 PyO3 暴露多句柄进程内接口，直接在 Python 3.14t 自由线程（`PYTHON_GIL=0`）下并发执行，彻底告别 `.NET` 子进程与 Protobuf 编解码 |

---

## 4. 退役范围预清点（留待 [sim-004](../issues/sim-004.md) 执行）

在 `sim-002` 与 `sim-003` 验收通过后，以下旧 C# 高速路径可安全退役：
1. `scripts/prepare_colab.sh` 中的 `.NET 9` SDK/Runtime 安装与 `Sts2Headless` 构建步骤；
2. `src/autospire/engine/transport.py` 与 `session.py` 中仅服务于高并发 C# 子进程池与 Protobuf 长连接吞吐的复杂逻辑；
3. `vendor/sts2-cli` 中仅为训练吞吐维护的并发/批处理热路径（如 `autospire_grpo_start` 批量并发优化），仅保留最小单局 `sts2.dll` 启动、动作执行、目录导出与对拍入口。
