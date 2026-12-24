# 规格：全仓代码审查、Rust 模拟器、训练词表与运维链路修复

> **状态**：已发布（Published / Ready for Implementation）  
> **审查基点**：`v1.0.0..HEAD`（`8ece4f13`）+ 全仓库扩展审查（模型/内核/RLOO/引擎/存储/CLI/Bench/CI/Rust 热路径与补丁/Dashboard/C# Bridge）  
> **关联文档**：[系统架构](../docs/architecture.md) · [领域术语表](../GLOSSARY.md) · [ADR-0001 引擎与桥接](../docs/adr/0001-rust-sim-and-thin-csharp-bridge.md) · [ADR-0002 无状态配方策略](../docs/adr/0002-stateless-markov-recipe-policy.md) · [ADR-0003 信用分配与特权 Critic](../docs/adr/0003-rloo-combat-gae-and-privileged-critic.md)

## 问题陈述

多角色在线训练中出现部分角色进度异常落后，经三轮全仓静态审查与实测（含全量 CPU `pytest`、Rust `spire_native` 单测、Node Worker 单测、C# `sts2.dll` 反射与 `Headless`/`encode_public_frame` 实测），确认存在跨训练词表、Rust 模拟器与热路径并发、PyTorch/CUDA 管线、CLI/存储/Bench、Dashboard/Worker 安全、CI/Docker 构建及 C# Bridge 七大类缺陷。

## 已确认决策（取代草案阶段待决项）

1. **不保证对在线检查点的兼容**：遵循 `AGENTS.md` 开发阶段主线契约策略，将 `SC-1`/`SC-2`/`SC-4`/`SC-5` 的全部词表扩充合并为一次主线更新，同步更新测试断言（移除硬编码旧词表 `4302`），不保留历史兼容负担。
2. **`previous_intent` 字段对齐**：在 `!pi.applicable` 时保留首回合 `intent_origin_slot` 与 `history_from_start`，并使 `rows.rs` 发出的所有字段与 `schema.rs` 一一对应，通过自动契约单测防止静默丢特征回归。
3. **Worker Access 鉴权**：在 `deploy/dashboard-worker/wrangler.jsonc` 禁用 `workers_dev`（`"workers_dev": false`），并在 `index.mjs` 中基于 `CF_ACCESS_TEAM_DOMAIN` 与 `CF_ACCESS_AUD` 执行真实 Cloudflare Access JWKS RS256 JWT 签名与声明校验。
4. **`Calculated*` 零值参数**：在 `data/static/v115-mechanisms.json` 中省略 12 张 `Calculated*` 卡牌的静态 `0/0` `parameter`，避免发射误导性的 `state:effect.amount:zero`，由实时 `target_damage`/`displayed_block` 预览承担动态数值。
5. **全仓一次性拆票并行修复**：将三轮审查确认的全部问题按互不重叠的文件所有权拆分为 `issues/task-001.md` 至 `issues/task-008.md` 并行推进，修复完成后由空白上下文独立审查代理执行全仓复审。

## 解决方案与场景清单

### A. 训练词表与观测编码完整性（`SC-1`–`SC-5`）
- **SC-1**：`schema.rs` 按 JSON 对象解析 `actors["powers"][id]["stats"]`，补齐 16 个能力专属数值字段，使 `actors_public.rs` 全部 `stat_overrides` 生效。
- **SC-2**：在 `schema.rs` 的 `NUMERIC_FIELDS` 与 `DEFAULT_NUMERIC_RULES` 中补齐 `rows.rs::player()` 发出的全部 19 个缺失玩家战斗计数器，并新增 `rows.rs` ↔ `schema.rs` 全字段契约单测。
- **SC-3**：`rows.rs::skip_stats` 加入 `POWER.ENNUI_POWER`/`POWER.ENNUI` 的 `Cards`；`actors_public.rs` 测试路径 `push_powers` 补齐 `ENNUI`。
- **SC-4**：`memory_public.rs` 将 `act1_variant` 修正为 `rs.act_index == 1`；`rows.rs::previous_intent` 保留首回合 `intent_origin_slot`/`history_from_start` 并对齐注册表；`public_cards.rs` 暴露 `ShowOff`/`Dowsing` 的 `VarKey::Generic`。
- **SC-5**：`data/static/v115-mechanisms.json` 补齐 `QUIVER`/`RECALL`/`THE_SMITH`/`DISLIKE_YOU`/`KI_VERSE` 与 `forge` 语义、更新元数据至 `v0.115.0`、移除 `Calculated*` 静态 `0/0` 参数；`public_items.rs::offered()` 为提供物遗物附加目录 `stats`。

### B. Rust 模拟器、补丁与热路径内存安全（`SC-6`–`SC-8`, `SC-15`–`SC-16`）
- **SC-6**：`selection.rs::combat_selector` 支持 `DualWield`（`CloneChosenCardNextTurn`）。
- **SC-7**：`fool.rs.patch` 使 `Florescence` 单牌变化按 `state.game_version` 生成 v0.115.0 `TheShot`；`misc.rs.patch` 修正 `anguish_damage` 为 v0.115.0 数值并移除 `action_inputs.rs` 整除绕过。
- **SC-8**：`action_inputs.rs` 传 `live.dealer` 给 `modify_hp_lost`、修复 `Mimic` 格挡预览；修正 `Splash` 单人攻击池。
- **SC-15**：修复自由线程 Python 下 `Rollout::close` 与 `take`/`take_batch` 的 `Pool` UAF（改为 `Arc<Pool>`）及 `take_outputs` 悬空指针 UAF（锁内拷贝/增引用）；修复 `pool.rs` worker panic 时的 `Arc<Published>`/`Budget` 泄漏与 UTF-8 截断；加固 `batch.rs`/`slab.rs`/`py_ext.rs` FFI 边界/位宽/空指针/对齐检查与 `pack_static_into` 切片检查；`spire_native/Cargo.toml` 继承 `[lints] workspace = true`。
- **SC-16**：修复 `crystal_sphere.rs.patch` 在卡牌奖励分支必 panic；修复 `uncommon.rs.patch` 使 `Pantograph` 在 v0.115.0 保留 Boss 父节点 `Active` 状态并记录 flash；`cards.rs.patch` 在 `transform_card_in_pile`（抽牌堆）同步更新 `public_draw.ordered`。

### C. 模型、训练管线、控制台与中间表示（`SC-9`, `SC-13`–`SC-14`）
- **SC-9**：`evaluate.py` 与 `play.py` 透传 `scene_visibility` `vocab_overrides` 并检查 `criticMoveVocabularyID`；`checkpoint.py` 在招式词表变化但 `old_moves is None` 时显式抛 `CheckpointError`。
- **SC-13**：修复 `online.py` `install()` → `commit()` 的 CUDA 跨流 WAR 竞态；修复 `rloo.py` 在 `frozen_weights(critic_only=False)` 退出后恢复 Learner `compute_weights`；修复 `recipe_runtime.py` 取消/异常/fallback 时的 `_Host` slab 泄漏与乱序；修复 `scene_encoder.py` `_owner_tag_table` 缺 `inference_mode(False)`；`actor_graph.py::prepare` 校验 `_frozen_cache_valid`。
- **SC-14**：修复 `console.py` 交互终端首条 `rloo_started` 必崩（移除过期 `optimizer`/`historySlots`/`historyLayers`）并更新单测 fixture；补齐 `representation/{packing,recipe_steps,scene_schema}.py` 边界校验与 `recipes.py` 死字段清理。

### D. CLI、存储、采样并发与 Bench（`SC-17`–`SC-19`）
- **SC-17**：修复 `cli/play.py` 远端 S3 恢复目标目录已存在必败与实验名校验，加固 XSS 转义、`Content-Length` 边界、Origin/CSRF 校验、`daemon_threads`/超时、锁保护 `status()` 与成功后扣减 `_step_tokens`，更新 `test_play_server.py`。
- **SC-18**：修复 `resume --rounds` 同步持久化到本地 `CheckpointStore` 与原地 `checkpoints/training.json`；`storage.py` 纳入 `dashboard/models/` 清理并拒绝 `NaN`/`inf` 超时；`native_round.py`/`engine/rollout.py` 同步 3.14t 共享状态与幂等 `close()`；`recipe_collection.py` 妥善处理 0 步完成轨迹。
- **SC-19**：迁移 `bench/frozen.py` 与 `bench/timeline.py` 到 `drive_native_rollout` 接口；`bench/cuda_profile.py` 阻断 `.env` 恢复 S3 上传；修复 `bench/profiling.py` mid-run VRAM 基线统计。

### E. Dashboard / Worker 安全与文档（`SC-10`–`SC-12`, `SC-20`）
- **SC-10**：Worker 禁用 `workers_dev` 并启用真实 Cloudflare Access JWKS RS256 JWT 校验；收紧 `SAFE_ARCHIVE_FILE`；修复 `handleCheckpointFile` `Content-Range` 边界。
- **SC-11**：本地 `dashboard.py` URL 解码 `/api/model-preview/<run>.json`、补传 `vocabulary_sizes` 与 `allow_nan=False`；修复 `publish_model_preview_from_remote` 使用 `list_prefixes` 发现嵌套 `round-N/checkpoint.json` 并允许失败重试。
- **SC-12 & SC-20**：`DashboardPublisher` 捕获 `zlib.error`/`TypeError` 并保护 `close()` 回退路径；`RunCache` 修复 `max_points=2` 除零、稀疏索引越界与 `_ingest_started` `_finite()` 过滤；前端修复 `Object.hasOwn(CHAR_COLORS, ch)`、空 `config` 下载页签、`?open_checkpoints=` 刷新主图、DAG 缩放与 `by_progress/*/critic_count` 路由；同步 `sync-ui.sh` 并更新 `docs/r2-dashboard.md`。

### F. 构建、CI 与 C# Bridge（`SC-21`–`SC-22`）
- **SC-21**：修复 `Dockerfile` 与 `scripts/env_defaults.sh` 过期导入；修复 `scripts/prepare_colab.sh` 非软链 `.so`；修复 `.github/workflows/{cleanup-ghcr,ci,native-release,docker}.yml`；加固 `vendor/spire-sim/tools/build_campaign.py` `_verify_native`、下载超时/staging 与 `--allow-unstamped`。
- **SC-22**：对齐 `PublicStateExporter.cs`/`GameActionExecutor.cs` 与 `py_ext.rs::encode_public_frame` 规范契约（动词/角色/分区/关系/`deck`/`map`/敌人意图/药水/Orbs/Osty/`StartingMapPoint`/`TargetType`/`CanPlayTargeting`）；修复 `HeadlessBootstrap` `LocManager` 与 `InlineSynchronizationContext` 死锁；修复 `LiveMod` `mod_manifest.json`（`has_dll: true`）、`[ModInitializer]` 与并发/异常健壮性；修正 `GodotStubs` `Godot.Bridge` 命名空间与 `setup.sh`。

## 并行任务拆分（`issues/`）

| 工单 | 主题 | 前置依赖 | 独占文件边界 |
|---|---|---|---|
| [task-001](../issues/task-001.md) | Rust 模拟器补丁、选牌/预览与机制表 | 无 | `vendor/spire-sim/campaign/patches/**`, `spire_native/src/sim/**`, `data/static/v115-mechanisms.json` |
| [task-002](../issues/task-002.md) | Rust 词表/编码器、UAF/FFI 安全与 `encode_public_frame` | 无 | `spire_native/Cargo.toml`, `spire_native/src/training/**`, `spire_native/src/py_ext.rs` |
| [task-003](../issues/task-003.md) | 模型/CUDA 同步/Actor 管线/控制台/中间表示 | 无 | `src/autospire/torch_model/**`, `training/{online,rloo,evaluate,checkpoint,console}.py`, `representation/**`, `recipes.py` |
| [task-004](../issues/task-004.md) | CLI `play`/`resume`、存储、Rollout 并发与 Bench | 无 | `cli/{play,experiment}.py`, `training/{checkpoint_store,publication}.py`, `storage.py`, `rollouts/**`, `engine/rollout.py`, `bench/**` |
| [task-005](../issues/task-005.md) | Dashboard Worker JWT 安全、本地/远端面板与文档 | 无 | `deploy/dashboard-worker/**`, `training/{dashboard,dashboard_publish,run_metrics}.py`, `dashboard_ui.html`, `configs/dashboard.json`, `docs/r2-dashboard.md` |
| [task-006](../issues/task-006.md) | Docker、Bootstrap、CI 工作流与 `build_campaign.py` | 无 | `Dockerfile`, `scripts/**`, `.github/workflows/**`, `vendor/spire-sim/tools/build_campaign.py` |
| [task-007](../issues/task-007.md) | C# Bridge (`Core`/`Headless`/`LiveMod`/`GodotStubs`) | `task-002` | `tools/sts2-bridge/**`, `tests/autospire/test_sts2_bridge.py` |
| [task-008](../issues/task-008.md) | 原生扩展重编、全量集成验证、收口与空白上下文全仓复审 | `task-001`..`task-007` | 集成验证、状态关闭与复审 |

## 测试与验收

- [ ] (`SC-1`–`SC-5`) 词表包含 16 个能力数值与 19 个玩家计数器；`rows.rs` ↔ `schema.rs` 契约测试通过；`ENNUI`/`act1_variant`/`previous_intent`/`ShowOff`/`Dowsing`/`v115-mechanisms.json`/`offered()` 均已修复。
- [ ] (`SC-6`–`SC-8`, `SC-15`–`SC-16`) `DualWield`/`Florescence`/`Anguish+`/`Mimic`/`Splash`/`CrystalSphere`/`Pantograph` 与 Rust UAF/FFI/panic 修复全部通过 `build_campaign.py --test` 且 0 warning。
- [ ] (`SC-9`, `SC-13`–`SC-14`) CUDA 跨流事件同步、Phase B 权重缓存、`RecipeActor` slab 释放、`console.py` 交互渲染、`evaluate`/`checkpoint` 与 `representation/` 测试全绿。
- [ ] (`SC-17`–`SC-19`) `cli/play.py` 远端恢复与安全测试、`resume --rounds` 持久化、`storage.py`、3.14t 并发与 `bench/` 测试全绿。
- [ ] (`SC-10`–`SC-12`, `SC-20`) Worker JWT RS256 校验与 Range 单测全绿，`sync-ui.sh` 零漂移，`test_dashboard.py` 与 `test_model_preview.py` 全绿。
- [ ] (`SC-21`) `Dockerfile`、`scripts/`、`.github/workflows/` 与 `build_campaign.py` 检查全绿。
- [ ] (`SC-22`) `dotnet build tools/sts2-bridge/Sts2Bridge.sln -c Release` 通过，`test_sts2_bridge.py` 与 `test_play_server.py` 端到端对齐通过。
- [ ] (`task-008`) 重编 `_spire_native.so` 后全量 `ruff`、`ty`、CPU `pytest`（0 failed）、Rust test、Worker test 全绿，且空白上下文独立审查无未解决 P0/P1 缺陷。
