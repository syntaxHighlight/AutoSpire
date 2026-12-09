---
id: cleanup-002
title: 收束训练/CLI/配置、轻量化跨机持久化并清理 Python 过度防御 SHA 校验
status: done
category: enhancement
triage: ready-for-agent
depends_on:
  - cleanup-001
---

规格见 [主线训练收束、遗留清理与跨机轻量化规格](../specs/mainline-training-slimming-20261208.md)（P2、P3 / A2、A3）。

## 目标与范围

改造 `src/autospire/training/`、`src/autospire/cli.py`、`src/autospire/config.py`、`src/autospire/engine/session.py`、`src/autospire/engine/catalog.py`、`src/autospire/rollouts/trajectory.py`、`src/autospire/rollouts/qualification.py`、`src/autospire/rollouts/recipe_collection.py`、`src/autospire/recipes.py`、`src/autospire/recipe_wire.py`、`configs/`、`scripts/prepare_colab.sh`、`pyproject.toml` / `uv.lock` 及对应测试。前置 `cleanup-001` 已将模型侧收束为 Critic 必填与无联合 Critic 路径。

## 实施内容

1. **CLI、配置与训练循环收束**：
   - `cli.py` 仅保留 `train`、`dashboard`、`model-info`、`preview`、`restore-checkpoint` 与精简诊断 `collect`（移除 `--checkpoint`、`--rng-mode` 和原生归档写出，仅作引擎/词表/真实整局冒烟）；删除 `inspect-frame`、`profile`、`record`、`replay` 入口及 `training/profile.py`、`training/replay.py`、`training/capture.py`。
   - 删除 `configs/training/rloo-critic.yaml`、`configs/training/rloo-local-256.yaml` 与 `configs/.DS_Store`；将 `config.py` / `rloo.py` 默认值切齐 RL v2 + Muon（`policyReduction: balancedByPhase`、`criticValueReduction: balancedByPhase`、移除纯 `adam` 路径与 `adam_comparison_configuration`、移除 RL v1 单侧 detached 重要性截断、移除 `critic: None` 无 Critic 分支）。
   - 删除 `online.py` 中的 `_RolloutTuner` / `adaptiveRollout`、旧 `curriculum-round-N.json` 恢复分支（`L824-852`）、`RLOODeviceProfile` 同步埋点、重复键 `sceneCompileAfterCapture`、历史多后端硬编码常量、单 RNG 回退分支、仅单测调用的 `critic_advantages` 与 `load_checkpoint_policy`。
   - 删除 Python 侧 `AUTOSPIRE_CRYSTAL_APPEARANCE` 与 `native_profile` / `AUTOSPIRE_PROGRESS_FILE` 支持（固定 `standard_unlocked`）。
2. **轻量化跨机持久化与 Colab 环境准备**：
   - 将 `checkpoint_store.py` 从 ~371 行重构为 ~50 行薄单向镜像：直接复制 `round-N/`（先写 `.safetensors`、最后写 `checkpoint.json`）及 `model.json`/`training.json` 到目标目录，保留最近 2 份有效 `round-*`，忽略 `.DS_Store` 等无关文件；删除 `snapshot.json` 外层包装、自哈希、双向隐藏 lineage 文件、目录洁癖扫描、写后读回重算 SHA 与 `evaluation/` 面板打包。
   - `online.py` 仅在 `publish()` 成功后保留 1 处同步回调（当 `evaluate()` 触发课程晋升时通过一次 `publish()` 落盘同步，不再单独读写 `evaluation/`）。
   - `engine/session.py` 移除 7 路径 `approved_hosts` 白名单，改用配置路径或 `shutil.which("dotnet")` + 可执行权限检查。
   - `scripts/prepare_colab.sh` 删除未使用的 Rust 1.95.0 安装与 `file` 命令依赖，兼容复用已有 `.NET 9.0.x` 与 `uv`。
3. **清理全仓过度防御 SHA 校验与 `rfc8785` 依赖**：
   - 移除 `EngineRuntime` 对 `Sts2Headless.dll`、`sts2.dll`、`dotnet`、`progress`、`crystal` 的 SHA-256 哈希、`_NativeFile` 5 元组 `stat()` 轮询与 `autospire_runtime_identity` IPC 调用。
   - 简化 `engine/catalog.py`：删除 4 文件嵌套 SHA 互验、`_REVIEWED_MANIFEST`、`catalog_id` 与启动期解析/核对 4.4 MB `definition-inventory.json`，仅提取构建 `EntityVocabulary` 与 `canonical_card_parameters` 所需的最小数据。
   - 简化 `checkpoint.py`：删除 `_DigestWriter`、权重/优化器全文件 SHA-256（含加载前重读哈希）、`policy_id`/`optimizer_id`、`_POLICY_BINDING` 自检及 `ctypes` 调 `renamex_np`/`renameat2`（保留 `ExperimentLock` + 临时目录 `fsync` + `os.replace`）。
   - 将 `experiment_id` 64-hex SHA 替换为 `checkpoint.json` 明文结构比对（模型结构 + 优化器类型），续训不匹配时直接指出差异字段；剔除 `engine.dotnet`/`fork`/`timeoutSeconds`、`rounds`、学习率等非结构项，确保跨机换 `dotnet` 路径可无缝续训。
   - `online_policy_id` 改为普通字符串 `f"{session}:{updates}"`；移除同进程内存对象的 `plan_id`/`start_id`/`publication_id` 自证与 `grpo-plan.json` 落盘；移除 `ArchiveScoreTarget.VICTORY_BINARY`；将 `DecisionRecipes.vocabulary_id` 校验收口到 `install_recipe_vocabulary` 一次握手。
   - 移除 `rfc8785` 依赖（更新 `pyproject.toml` 与 `uv.lock`）和 `src/autospire/identity.py`，日志/JSON 全部改用标准库 `json.dumps`。
   - 明确保留 4 项真边界校验：续训模型/优化器匹配 + `strict=True` 权重加载、启动续训一次实体词表与 Critic 招式词表一致性比对、跨进程非 SHA 边界检查（`revision`、`indices < table_size`、`isfinite(coefficients)`、`effective_start`）、`flock` 独占锁与原子落盘。

## 验收

- [x] `cli.py` 仅存在 6 个保留子命令，旧配置文件与已删模块无残留引用（主线已清零 `identity.py`/`rfc8785` 引用，`identity.py` 与 `pyproject.toml`/`uv.lock` 移除随 `cleanup-003` 删 v5 模块一并完成）。
- [x] `checkpoint_store.py` 精简为薄单向镜像（126 行）；单测验证目标目录含 `.DS_Store` 等无关文件时同步与恢复正常，且不发生写后读回重哈希。
- [x] 单测验证修改 `engine.dotnet`、`rounds` 或学习率后仍可恢复同实验检查点；修改模型结构、优化器类型或词表时明确指出差异字段并拒绝恢复。
- [x] `uv run --project . --locked python -m pytest -q tests/autospire` 全部通过（全量 652 passed, 26 skipped，含修复 `test_optimizing.py`/`test_recipe_policy.py` 后复跑 `86 passed`）。
- [x] `bash -n scripts/prepare_colab.sh` 通过且脚本不含 `cargo`/`rustup`/`file` 调用。
