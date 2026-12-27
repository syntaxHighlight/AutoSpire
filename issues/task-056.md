---
id: task-056
title: 落地离线软标签 Bootstrap 导出器并完成 V4 算子环境实测
status: todo
category: enhancement
triage: ready-for-agent
depends_on: []
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的前置门控（US-1 / US-5）：
1. 在现行主线尚未删除 V3/V2 代码前，建立架构无关的离线软标签语料契约 `autospire-bootstrap-v1` 及导出入口，以便把既有强模型成果沉淀为可长期复用的轻量数据集；
2. 在当前锁定环境（`CPython 3.14t` + `torch==2.15.0`）实测验证 `liger-kernel`、`torch._grouped_mm` 与区域 `torch.compile` 的兼容性与微基准，为 `task-059` 和 `task-060` 锁死底层算子选型。

## 必要上下文

- 现行 V3 主线即将推进破坏权重结构的 V4 重构并彻底删除在线 `distill.py` 与 V2/V3 兼容分支。
- 因为进程内 Rust `spire-sim`（`v0.115.0`、`exact` RNG）完全确定，离线语料只需保存开局元数据 `(seed, character, ascension, sim_version)` 与每步紧凑软标签 `(chosen_ordinal: uint16, action_counts: uint16, log_probs: float16[K], q_probs: float16[4])`（约 25–35 字节/步），彻底解耦模型结构。
- 当前依赖锁定见 `pyproject.toml`（`requires-python = ">=3.14,<3.15"`、`torch==2.15.0`）。

## 交付范围

- 设计并实现 `autospire-bootstrap-v1` 紧凑二进制/分片读写格式与 CLI 导出子命令（支持从现行本地或 S3/R2 检查点批量采集 6 角色、指定进阶范围与局数并写出本地或 S3/R2 语料）。
- 导出期同时记录合法动作数校验信息，确保重放侧可 Fail-Fast 校验 `len(legal_actions) == K` 且 `chosen_ordinal < K`。
- 在当前环境执行算子可行性与微基准验证，并将明确结论记录在本工单验证证据栏（不提交临时脚本到源码树）：
  1. `liger-kernel` 安装、3.14t 导入、SwiGLU / RMSNorm / 融合残差前反向及 CUDA Graph 捕获兼容性；
  2. `torch._grouped_mm` vs L2-hot cuBLAS 在 V4 典型 3D 权重（`[6, 768, 256]`、`[4, 512, 256]`）与 `Shared` 独立 GEMM（`B=4..64` 小桶及大微批）下的表现；
  3. 区域 `torch.compile` 在 `CPython 3.14t + torch 2.15` 下的可用性与冷启/重编译边界。

## 验收条件

- [ ] 离线语料读写模块与导出入口完成，导出文件包含完整头部元数据（`format_version="autospire-bootstrap-v1"`、`sim_version`、`rng_mode="exact"`、源检查点溯源）与逐局 `(seed, character, ascension, outcome, cleared_act3_first_boss, chosen_ordinal, action_counts, log_probs_f16, q_probs_f16)`。
- [ ] 单测验证：用随机/现行模型导出多角色对局语料后，经 `spire-sim` 确定性重放，100% 决策步满足 `len(legal_actions) == K`、`chosen_ordinal < K` 且终局 `outcome` / `cleared_act3_first_boss` 与导出记录完全一致；损坏动作数或版本不匹配时 Fail-Fast 报错。
- [ ] 记录 `liger-kernel`、`torch._grouped_mm` 与区域 `torch.compile` 在锁定环境下的清晰实测结论，明确 `task-059` 与 `task-060` 的落地方案。
- [ ] 提醒并支持用户在切入 `task-058` 删旧代码前，用该导出器从目标强 V3/V2 检查点完成正式语料存档（如适用）。
- [ ] 公共校验通过：`ruff check`、`ty check`、`pytest -q tests/autospire`。
