---
id: cleanup-005
title: 同步项目文档并执行主线端到端集成验收
status: done
category: enhancement
triage: ready-for-agent
depends_on:
  - cleanup-004
---

规格见 [主线训练收束、遗留清理与跨机轻量化规格](../specs/mainline-training-slimming-20261208.md)（A6）。

## 目标与范围

在 `cleanup-001` 至 `cleanup-004` 全部完成后，同步面向读者的项目文档并执行全套主线集成验证，确保代码、测试、配置、C# 引擎与文档一致。

## 实施内容

1. **文档同步**：
   - 更新 `README.md`、`docs/engine.md`、`docs/colab.md`：移除已删命令（`inspect-frame`、`profile`、`record`、`replay`）、已删旧配置文件（`rloo-critic.yaml`、`rloo-local-256.yaml`）、已删功能（`adaptiveRollout`、`AUTOSPIRE_CRYSTAL_APPEARANCE`、`native_profile`、`AUTOSPIRE_PROGRESS_FILE`、`autospire_runtime_identity`、旧 DLL 补丁提示与归档 `.public.pb` 说明）及已删 SHA/Rust 描述；补充精简后的 `collect` 冒烟、明文续训校验与薄 `checkpoint_store` 同步说明。
   - 检查全仓文档中指向已删源码或测试文件的死链接并修正。
2. **全量主线集成验收**：
   - 运行内核测试与 Python 全量回归套件。
   - 使用新编译的 C# 引擎执行 CLI 冒烟与真实在线训练短跑（`--debug-validation`），验证正常采样、更新、行为 logP 审计、本地检查点续训及 `--checkpoint-store` + `restore-checkpoint` 恢复流程。
   - 记录实际验证命令、结果与遗留盲区（如远端 Linux/CUDA 实测），并在证据齐备后更新规格 [mainline-training-slimming-20261208.md](../specs/mainline-training-slimming-20261208.md) 的验收勾选。

## 验收

- [x] `uv run --project . --locked python -m pytest -q tests/kernels` 通过（`112 passed, 1 skipped`）。
- [x] `AUTOSPIRE_NATIVE_TESTS=1 uv run --project . --locked python -m pytest -q tests/autospire` 通过（`559 passed, 1 skipped`，含独立审查修复后的复跑验证）。
- [x] `autospire model-info`、`autospire preview` 与 `autospire collect <tmp> SMOKE01 --budget 120` 通过（且默认配置省略 `engine.dotnet` 时自动发现 `.local/runtime/dotnet/dotnet` 冒烟通过）。
- [x] 短轮 `autospire train <tmp>/run1 --debug-validation --checkpoint-store <store>` 完成真实采样与参数更新，行为 logP 审计通过；在 `<store>` 放入 `.DS_Store` 后经 `restore-checkpoint` 恢复至新目录并调整 `rounds=2` 续训第 2 轮通过（临时目录已清理）。
- [x] `README.md`、`docs/engine.md`、`docs/colab.md`、`docs/profiling.md` 无失效命令、配置或文件链接引用（脚本校验 4 份文档 0 断链、0 旧命令残留）。
