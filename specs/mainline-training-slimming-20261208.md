# 主线训练收束、遗留清理与跨机轻量化规格

已发布并验收（本机 Apple Silicon + 原生引擎，Linux/CUDA 留待实机复验）· 2026-12-08  
关联工单：[cleanup-001](../issues/cleanup-001.md) · [cleanup-002](../issues/cleanup-002.md) · [cleanup-003](../issues/cleanup-003.md) · [cleanup-004](../issues/cleanup-004.md) · [cleanup-005](../issues/cleanup-005.md)

## 问题陈述

当前仓库以 `autospire train` 为唯一活跃训练主线（v8 可见场景交互架构 + MinGRU 历史 + HL-Gauss 特权 Critic + RL v2 + Moonlight Muon，通过 `--protobuf --public-decisions` 消费 C# 嵌入配方），但代码库仍背负大量历史演进遗留与过度防御设计：

1. **大块非主线协议与工具链拖累维护与启动**：约 6,600 行 Python v5 精确公开观察/动作栈仅服务于零测试的 `inspect-frame`，却被 `engine/catalog.py` 和 `engine/transport.py` 的少量工具函数寄生拉入 `autospire train` 启动图，并让每个并发训练引擎 worker 分配无用的 `PublicAssets()`；`record`/`replay`/`.public.pb` 归档链（约 950 行 Python + C# `NativePublicArchive`）每次改模型或 Critic 都要同步修改且已与 `online.py` 漂移。
2. **模型与训练内部存在大量不可达/历史消融分支**：联合 Actor+Critic 同批训练路径（`separate_critic=False` / `joint`）、向量化前的非打包前向（`CriticHead.__call__`、`predict_next_rows`、`SceneEncoder.__call__`、在线多选长期滞留整批 `_packed_residuals`）、`adaptiveRollout`、RL v1 单侧截断、无 Critic / 纯 Adam / `critic.layers==0` / v7 跨 `|` 共享后继块、`mlx_affine_scan` 恒为 0/1 的 `reset`/`valid` 掩码、旧 YAML 配置和孤立空目录长期堆积。
3. **C# 引擎在在线训练热路径上做大量无用计算，且存在跨平台 Bug**：引擎在 `WantsRecipes && !WantsPublicAssets` 模式下仍为每步构造本地化 `Face`（SmartFormat + 正则去 BBCode）、`IntentTips`、`OrbInspection`、`TopBarBoss`、`ShopRelicInspection`、`RewardRowText`、整套 `Disclosures` 捕获（25+ Harmony prefix）与地图/水晶球 SHA-256，随后在 `RecipeWireReply.Project` 全部丢弃；同时继续维护上游 `play.py` / JSON 行 / 存档加载及 12+ 文件的 `!PublicDecisions` 双轨分支。
4. **跨机/Colab 迁移摩擦大且存在过度防御 SHA 校验**：`experiment_id` 混入本机 `dotnet` 路径导致换机器无法续训；`dotnet` 7 路径死白名单拦住合法环境；`prepare_colab.sh` 安装未使用的 Rust 1.95.0；`MapPruning.cs` 硬编码 macOS SHA-256 导致 Linux 静默失去地图剪枝加速；CUDA 在线采样将变长 `_static_starts` 放入 `mx.compile` LRU key 导致缓存击穿；`checkpoint_store.py`（371 行）对 Google Drive 同步做第二层封装、目录洁癖报错与写后全量读回重算 SHA；全仓存在 10 类无实质防错收益的 SHA-256 / `rfc8785` 仪式性校验。

## 解决方案

按 [AGENTS.md](../AGENTS.md)“开发阶段只维护主线现行契约，不保留旧版适配、探测和拒绝分支”的原则，将代码库彻底收束到最新主线在线训练，同时保留最小必要辅助工具并重构跨机器（Colab / 其他 Mac 或 Linux+NVIDIA 机器）运行边界：

1. **模型与内核主线收束（P1）**：移除所有不可达联合 Critic 路径、非打包旧前向、死类/死字段、`EntityVocabulary.fields`、合成 `after=None` 分支、v7 共享后继块、`critic.layers==0`、`mlx_affine_scan` 冗余 `reset`/`valid` 掩码及 GQA/FP16 回退；将 Critic 设为模型必备项；修复 CUDA 在线采样编译缓存击穿并将 CUDA 显存估算收成单一安全边际。保留 `precision: float32`（数值基准/单测）与正常数值超参。
2. **训练、CLI、配置瘦身与跨机低维护化（P2）**：保留 `train`、`dashboard`、`model-info`、`preview`、`restore-checkpoint` 与**极简诊断 `collect`**（去除 `.public.pb` 归档与 `--checkpoint`，仅做新机器引擎/词表/真实对局冒烟）；淘汰 `record`、`replay`、`profile`（含 `RLOODeviceProfile`）、`inspect-frame`、`adaptiveRollout`、RL v1 单侧截断、纯 `adam` 优化器分支、两份旧 YAML、`curriculum-round-N.json` 兼容、`AUTOSPIRE_CRYSTAL_APPEARANCE` 与 `native_profile`/`AUTOSPIRE_PROGRESS_FILE`。将配置默认值切齐 RL v2 + Moonlight Muon。将 `checkpoint_store.py` 收缩为 ~50 行单向 `round-N/` 镜像且在 `online.py` 仅留 1 处 `publish` 后回调；修复 `dotnet` 自动发现、`prepare_colab.sh`（删 Rust）与跨机续训路径解耦。
3. **清理过度防御 SHA 校验、保留最小真边界（P3）**：移除 DLL/`dotnet`/静态目录 4 文件嵌套 SHA、`_NativeFile` 5 元组 `stat()`、`autospire_runtime_identity`、`checkpoint.py` 全文件重哈希与 `ctypes` 重命名、`checkpoint_store.py` 写后读回重哈希与隐藏 lineage 标记、`online_policy_id` SHA 包装、同进程 `GrpoGroupPlan`/`LiveArchiveIdentity` 三层自证、`experiment_id` 不透明哈希、`DecisionRecipes.vocabulary_id` 逐帧校验，以及 `rfc8785` 外部依赖和 `identity.py`。仅保留 4 类低成本真边界校验（见实现决策）。
4. **移除 Python v5 精确公开栈与归档代码（P4）**：抽离 `catalog.py` 与协议所需的 ~55 行公共工具，在 `engine/transport.py` 直接解码 `PublicReply.control` 与 `PublicReply.recipe`（不再创建 `PublicAssets`），整块删除 `actions.py`、`observation.py`、`publication.py`、`typed_publication.py`、`combat_action_ir.py`、`engine/card_parameters.py`、归档回放模块、旧 `session.start_run`/`legacy_diagnostic`、9+ 个孤立测试文件及未跟踪空目录。
5. **C# 引擎单一 Recipe 契约收束与热路径减负（P5）**：将 `vendor/sts2-cli` 收束为单一 `--protobuf --public-decisions` 配方协议，移除上游 `play.py`/JSON 行/存档加载/`!PublicDecisions` 双轨、死命令、旧磁盘补丁 IL 探测、`MapPruning.cs` SHA 门控、`NativePublicArchive`、`CrystalAppearance`、`ProfileStart`、`Disclosures` 及在线无用展示 `Face`/本地化/HoverTip 计算；保留 `Deck`/`card_select` 的 `AfterUpgrade` 数值、`HoverCards` 卡牌提取、`AutoSpireCompatibility.cs`、`autospire_grpo_start`、`Training/` 特权 Critic 与原生测试 fixture。

## 调用场景

1. **US-1（本机在线训练与续训）**：作为训练者，我运行 `autospire train <exp>` 使用默认五角色 v8 + HL-Gauss Critic + RL v2 + Muon 配置进行本地 Apple Silicon 训练，在中断后能从最新 `round-N/` 无缝续训；模型或词表不兼容时能看到具体差异字段报错，调整 `rounds`、学习率或本机 `dotnet` 路径时不误报冲突。
2. **US-2（跨机器 / Colab / 朋友电脑迁移与续训）**：作为部署者，我把仓库与游戏原版 `sts2.dll` 送到另一台 Mac、Linux+NVIDIA 机器或 Colab，执行精简后的环境准备并运行 `autospire collect` 冒烟确认引擎与词表正常，再用 `--checkpoint-store` 同步或直接复制 `round-N/` 即可在新机器继续训练，不受 `.DS_Store`、系统 `dotnet` 路径或 Linux `MapPruning` 失效影响。
3. **US-3（训练观测与模型检查）**：作为研究者，我继续使用 `autospire dashboard` 直读 `events.jsonl` 观察训练指标，使用无需加载 MLX/引擎的 `autospire model-info` 与 `autospire preview` 检查参数拆分和 Netron 结构图。
4. **US-4（高吞吐、低内存引擎与采样热路径）**：作为训练系统，C# 引擎每步只构建配方、动作路由与特权 Critic 所需的最小数据，跳过本地化文案、SmartFormat、正则与披露捕获；Python 在线多选不再滞留整批 `_packed_residuals`，`mlx_affine_scan` 不再分配恒定 bool 掩码，CUDA 采样不触发 `mx.compile` 缓存击穿。
5. **US-5（低认知负担的代码库与回归验证）**：作为维护者，修改模型、Critic 或 RL 算法只需维护唯一现行路径，不再为联合 Critic、非打包前向、无 Critic、纯 Adam、v5 精确公开协议、归档回放或双轨 C# 字典做重复同步。

## 实现决策

### 1. 保留的最小 CLI 与配置契约
- **保留子命令**：`train`、`dashboard`、`model-info`、`preview`、`restore-checkpoint`、`collect`（仅诊断随机策略冒烟，去除 `--checkpoint`、`--rng-mode` 和原生归档写出）。
- **删除子命令**：`inspect-frame`、`profile`、`record`、`replay`。
- **配置文件**：仅保留 [autospire.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/f55ab44a3523cbe9bbbba9379bb3ae2c27f9defd/configs/autospire.yaml)、[scene-20m-mingru-critic.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/f55ab44a3523cbe9bbbba9379bb3ae2c27f9defd/configs/models/scene-20m-mingru-critic.yaml) 与 [rloo-all-characters.yaml](https://github.com/syntaxHighlight/AutoSpire/blob/f55ab44a3523cbe9bbbba9379bb3ae2c27f9defd/configs/training/rloo-all-characters.yaml)；删除 `rloo-critic.yaml`、`rloo-local-256.yaml` 与 `configs/.DS_Store`。
- **配置强契约与默认值**：
  - `ModelConfig.critic` 为必填配置，移除 `critic: None` 与 `critic.layers == 0` 池化分支；`sceneLayers` 竖线右侧独立后继块不再允许复用左侧主干块；保留 `precision: bfloat16 | float32`。
  - 训练优化器统一为 Moonlight Muon（隐藏线性层用 Muon，其余参数用伴随 AdamW），移除纯 `adam` 分支；默认 `policyReduction: balancedByPhase`、`criticValueReduction: balancedByPhase`；启用 `maxPolicyLag > 0` 或 `updateEpochs > 1` 时必须配置正的 `ppoClipEpsilon`，彻底删除 RL v1 单侧 detached 截断。

### 2. 最小真边界校验契约（替代过度防御 SHA）
- **删除以下校验与依赖**：
  - Python 与 C# 双端对 `Sts2Headless.dll`、`sts2.dll`、`dotnet`、`AUTOSPIRE_PROGRESS_FILE`、`AUTOSPIRE_CRYSTAL_APPEARANCE` 的 SHA-256 哈希、`_NativeFile` 5 元组 `stat()` 轮询、`approved_hosts` 7 路径白名单、`autospire_runtime_identity` IPC、C# `RunSimulator.Initialization.cs:23-29` 旧补丁 IL 探测、`sts2.dll.original` 旧备份探测及 `MapPruning.cs` SHA-256 门控。
  - `engine/catalog.py` 启动时对 4 份静态 JSON（含 4.4 MB `definition-inventory.json`）的嵌套 SHA 互验、`_REVIEWED_MANIFEST` 与 `catalog_id`（保留 `data/` 4 个静态文件在仓库中用于词表构造与离线审计，但启动仅读取构建 `EntityVocabulary` 与 `canonical_card_parameters` 所需的最小字段）。
  - `checkpoint.py` 存/读权重与优化器文件的全量 SHA-256（`_DigestWriter`、读前重哈希）、`policy_id`/`optimizer_id` 内容哈希、`_POLICY_BINDING` 自检及 `ctypes` 调 `renamex_np`/`renameat2`（改用 `ExperimentLock` + 临时目录 `fsync` + `os.replace`）。
  - `checkpoint_store.py` 的 `snapshot.json` 外层包装与自哈希、`_Owner` 双向隐藏标记、目录洁癖扫描、写后读回重算 SHA 与 `evaluation/` 面板打包。
  - `online.py` 的 `online_policy_id` SHA 包装（改为 `f"{session}:{updates}"`）、`curriculum-round-N.json` 旧恢复分支，以及同进程内存对象 `GrpoGroupPlan`/`LiveArchiveIdentity` 的 `plan_id`/`start_id`/`publication_id` 自证和 `grpo-plan.json` 落盘。
  - `rfc8785` 第三方依赖（从 `pyproject.toml` 与 `uv.lock` 移除）与 `src/autospire/identity.py`（日志与 JSON 统一用标准库 `json.dumps`）。
- **明文与一次握手简化**：
  - `checkpoint.json` 保存明文 `model` 结构配置与 `optimizer` 类型，续训时直接做结构字段比对并在不匹配时报错指出差异字段（本机 `engine.dotnet`/`fork`/`timeoutSeconds`、`rounds`、学习率等执行/调度项不阻断续训）。
  - `DecisionRecipes.vocabulary_id` 改为仅在 `install_recipe_vocabulary` 握手时确认一次，每帧 wire 不再重复比对。
- **明确保留的 4 项真边界校验**：
  1. 续训时核对模型结构配置、优化器类型，并通过 `model.load_weights(..., strict=True)` 校验参数名与形状；
  2. 续训启动时做一次实体词表（`RecipeVocabulary` 指纹与 `table_size`）及 Critic 招式词表（`critic_move_count`、`critic_move_vocabulary_id`）一致性比对，防止纯整数 token ID 静默错位；
  3. 跨进程非 SHA 边界检查：`revision` 连续性、recipe `indices < table_size` 与 `isfinite(coefficients)`、`effective_start` 的 `seed`/`character`/`ascension` 核对；
  4. 实验目录 `ExperimentLock`（`flock`）独占锁与临时目录 `fsync` 原子目录切换。

### 3. 跨机/Colab 轻量化边界（沿用 [ADR-0010](../docs/adr/0010-shared-mlx-training-backends.md)）
- **计算后端**：保留 `mlx_device.py`、4 个自定义算子的纯 MLX 回退、Linux `MLX_ENABLE_TF32=0` 与 `pyproject.toml` `cuda` extra；删除 `recipe_batching.py`/`recipe_policy.py` 中 4 个 `*_recipe_terms` 字段，改用集中式 CUDA 显存安全边际（覆盖 Scene 与 Critic）；CUDA 下 `recipe_policy.py` 不再把变长 `_static_starts` 写入 `mx.compile` 的 64 槽 LRU 缓存键。
- **环境与持久化**：`session.py` 使用显式配置路径或 `shutil.which("dotnet")` + 可执行权限检查；`scripts/prepare_colab.sh` 移除 Rust 1.95.0 与 `file` 命令依赖，兼容复用已有 `.NET 9.0.x` 与 `uv`；`checkpoint_store.py` 收缩为 ~50 行单向镜像（`round-N/` 内先写 `.safetensors` 最后写 `checkpoint.json`，保留最近 2 份有效 `round-*`，忽略 `.DS_Store` 等无关文件；`online.py` 仅在 `publish()` 成功后触发一次同步）。

### 4. 协议与 C# 引擎边界（沿用 [ADR-0006](../docs/adr/0006-csharp-engine-python-mlx.md)、[ADR-0011](../docs/adr/0011-visible-scene-interactive-policy.md)）
- **协议切分顺序**：Python 清理先解除对 `actions.py`/`observation.py`/`publication.py`/`typed_publication.py`/`combat_action_ir.py`/`card_parameters.py` 的全部依赖；`combat_action_pb.py` 仅因 `public_decision_pb.py` 生成代码引用而暂留至 C# 精简 `public_decision.proto` 并重生成 Python stub 时一并删除。
- **C# 必须保留的核心组件**：`AutoSpireCompatibility.cs`（6 个 `TestMode` 原生 Harmony 适配）、`autospire_grpo_start`（每轮开组 preflight）、`Training/`（4 个特权 Critic 文件）、`Deck`/`card_select` 的 `AfterUpgrade` 数值计算、`HoverCards` 卡牌提取（供 `disclosed_cards` 行），以及原生回归测试所需的 `set_player`/`enter_room`/`autospire_debug_obtain_relic`/`autospire_debug_rewards`。
- **检查点兼容性**：本次清理改变词表（裁剪 `EntityVocabulary.fields` 与旧协议常量）及 `checkpoint.json` 格式，按 [AGENTS.md](../AGENTS.md) 不保留旧版检查点迁移或兼容层，清理后使用新实验目录开跑。

## 测试与验收

验证入口沿用 [.gnosis/project.json](../.gnosis/project.json)、[README.md](../README.md) 与 [docs/engine.md](../docs/engine.md)：
- 内核数值检查：`uv run --project . --locked python -m pytest -q tests/kernels`
- Python 回归套件：`uv run --project . --locked python -m pytest -q tests/autospire`
- CLI 冒烟：`autospire model-info`、`autospire preview`、`autospire collect <tmp> SMOKE01 --budget 60`、`autospire train <tmp> --debug-validation`（短轮次真局采样 + 更新 + 中断/续训）
- C# 原生构建与检查：`dotnet build -c Release vendor/sts2-cli/src/Sts2Headless/Sts2Headless.csproj` 及更新后的 `Observation.Checks` / `Operations.Checks`

验收条件：

- [x] **A1（模型与内核收束，US-1/US-4/US-5）**：`mlx_model/` 与 `kernels/` 无联合 Actor+Critic、非打包前向、`RecipePolicyDecision._packed_residuals`、v7 共享后继块、`critic.layers==0`、`EntityVocabulary.fields`、`RecipeStep.after is None`、`mlx_affine_scan` `reset`/`valid` 掩码、GQA/FP16 及 4 个 `*_recipe_terms` 残留；CUDA 采样路径不把 `_static_starts` 作为 `mx.compile` 缓存键；`tests/kernels` 与模型相关 `tests/autospire`（含 `test_preview_parameters.py`、`test_model_preview.py`）全绿。
- [x] **A2（训练、配置与跨机轻量化，US-1/US-2/US-3）**：`cli.py` 仅保留 `train`、`dashboard`、`model-info`、`preview`、`restore-checkpoint`、`collect`（无归档无 `--checkpoint`）；旧配置、`profile`、`record`、`replay`、`adaptiveRollout`、RL v1 单侧截断、纯 `adam`、无 Critic、`AUTOSPIRE_CRYSTAL_APPEARANCE`、`native_profile` 全部移除；`checkpoint_store.py` 收缩为 ~50 行单向 `round-N/` 镜像且容忍目录内 `.DS_Store` 等无关文件，`online.py` 仅保留 1 处 `publish` 后同步；修改 `engine.dotnet`/`rounds`/学习率不影响同实验续训；`prepare_colab.sh` 不再安装 Rust 或依赖 `file`。
- [x] **A3（清理过度防御 SHA 校验，US-1/US-2/US-5）**：`rfc8785` 与 `identity.py` 已移除；启动与续训不再计算 DLL/`dotnet`/静态目录 4 文件/权重文件 SHA-256、不执行写后读回重哈希、不跑 `_NativeFile` 5 元组 `stat()` 与 `autospire_runtime_identity` IPC、不写 `grpo-plan.json`；修改模型结构、优化器类型或词表时续训明确报出差异字段并拒绝加载，非 SHA 协议边界检查（`revision`、`indices` 越界、`isfinite`、`effective_start`、`flock`）单测覆盖通过。
- [x] **A4（移除 Python v5 精确公开栈与残留文件，US-4/US-5）**：`actions.py`、`observation.py`、`publication.py`、`typed_publication.py`、`combat_action_ir.py`、`engine/card_parameters.py`、归档回放模块及孤立测试与空目录全部删除；`engine/transport.py` 直接解码 `control`/`recipe` 且不再分配 `PublicAssets`；`autospire train` 启动模块图零引用旧 v5 协议栈。
- [x] **A5（C# 引擎单一契约与热路径减负，US-2/US-4/US-5）**：`vendor/sts2-cli` 移除 `!PublicDecisions` 双轨、`Utf8JsonLineWriter`、`PublicReadout`、`Persistence`、`NativePublicArchive`、`Disclosures`、`CrystalAppearance`、`ProfileStart`、死命令、旧 IL 探测、`MapPruning` SHA 门控与在线无用展示 `Face`/本地化计算，保留 `Deck`/`card_select` 升级数值、`HoverCards`、`AutoSpireCompatibility.cs`、`autospire_grpo_start`、`Training/` 与原生测试 fixture；`dotnet build -c Release` 与更新后的原生检查通过，且 `MapPruning` 在非 macOS 哈希（Linux）下不再被 SHA 门控跳过。
- [x] **A6（端到端主线验收与文档同步，US-1/US-2/US-3）**：全量 `tests/kernels` 与 `tests/autospire` 通过；`autospire model-info`、`preview`、`collect` 冒烟和短轮 `autospire train --debug-validation`（含续训与 `--checkpoint-store` 恢复）通过；[README.md](../README.md)、[docs/engine.md](../docs/engine.md) 与 [docs/colab.md](../docs/colab.md) 已同步现行命令、配置与校验契约，无失效路径或已删命令引用。

## 范围之外

- 不修改 v8 模型数学结构、RL v2 损失/优势公式或 `native_progress_score` 奖励定义（见 [rl-algorithm-v2-20261208.md](rl-algorithm-v2-20261208.md)）。
- 不引入 PyTorch 等第二套训练框架，也不编写专用 CUDA FlashAttention 内核。
- 不提供旧检查点或旧 `.public.pb` 归档的迁移脚本与向后兼容。
- 本轮不在远端 Colab GPU 上执行在线实测（保留为验证盲区，待下次启 GPU 会话时复验 `prepare_colab.sh` 无 Rust 安装及 CUDA 吞吐）。

## 补充说明

- **实施就绪状态**：已就绪（全部边界均已与用户确认，可直接按 `cleanup-001` → `cleanup-005` 顺序推进）。
- **切片路线**：采用“准备性清理 → 逐层收缩”顺序（模型/内核独立先行 → 训练/CLI/SHA/跨机收束 → Python v5 协议栈整块切除 → C# 子模块同步收束并去热路径浪费 → 文档与端到端验收），保证每张工单完成后都有可独立执行的 `pytest` / `dotnet` 绿灯基线。
- **验证盲区**：本机为 Apple Silicon macOS，Linux/CUDA 路径（`MapPruning` 实际生效、`prepare_colab.sh` 无 Rust 实装、CUDA 编译缓存行为）在本机只能靠静态核对与单测模拟，需在下次 Linux/CUDA 会话补跑实测；C# 跳过本地化/展示/披露后的实际端到端加速幅度亦待实测确认。
