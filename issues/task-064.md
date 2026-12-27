---
id: task-064
title: V4 基准剖析调优、ADR-0005 与文档同步、全仓集成验收与独立复核
status: todo
category: enhancement
triage: ready-for-agent
depends_on: [task-063]
parent: architecture-and-training-v4
---

## 目标

落实规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 的收官验证与文档沉淀（US-5）：在目标 GPU 上对统一后的 V4 单栈运行基准剖析与定向调优，验证全部待验证假设，沉淀 `ADR-0005` 及更新项目文档，完成全仓多语言校验与独立空白上下文 `reviewer` 审查。

## 必要上下文

- 依据用户确认的推进策略：先完成 `task-056`–`task-063` 的 V4 架构减法与单栈统一，再在本工单基于真实 `bench online` / `nsys` 剖析数据对剩余热点做实测仲裁与定向调优。
- 规格中明确列出的 4 项待验证假设须在本工单全部闭合记录：
  1. `liger-kernel` + 区域 `torch.compile` 在目标 GPU 上的端到端表现与 CUDA Graph 兼容性；
  2. `StaticMoEBranch`（`Shared` 独立 GEMM + 角色/场景 3D 静态路由）在 Actor 小桶与 Learner 大微批的实测延迟；
  3. 采样期异步攒批 Critic 估值（4–8 批窗口）对 Lag-1 Capture 关键路径的实测影响与最优窗口大小；
  4. 按 `(character, scene)` 聚簇切批与单 Slab 合并后的端到端吞吐与显存峰值。

## 交付范围

- **目标卡剖析与定向调优**：运行 `autospire bench online --rounds 8 --warmup 3 --timeline --cpu-profile --gpu-telemetry`（及必要 `nsys` 采样），确认零静默降级、零 OOM/alloc retries，按实测数据调优攒批窗口/批切分边界并记录前后对比数据。
- **架构决策与文档同步**：
  - 新建 `docs/adr/0005-v4-simplified-architecture.md`，完整记录 V4 架构减法、统一 `StaticMoEBranch`、共享条件化 `ActionHead`、采样期异步 Critic 估值（消灭 `VisibleRound` & Phase A）、CUDA Fail-Fast 单栈与离线软标签 Bootstrap 决策，并与 `ADR-0002` / `ADR-0003` / `ADR-0004` 建立双向演进关联；
  - 同步更新 `README.md`、`docs/architecture.md`、`docs/training-guide.md`、`docs/lessons-learned.md`（追加 V4 实测数据与教训）、`GLOSSARY.md`。
- **全仓验收与独立复核**：
  - 执行全仓校验（Rust 构建/单测、`ruff`、`ty`、`pytest tests/autospire tests/kernels`、Dashboard UI/Worker 测试）；
  - 派发独立空白上下文 `reviewer` 子代理对全部 V4 改动做代码与设计复核，修复所有确认问题并复验；
  - 勾选并关闭规格 [architecture-and-training-v4.md](../specs/architecture-and-training-v4.md) 及全部关联工单。

## 验收条件

- [ ] 目标 GPU 上 `autospire bench online` 稳态剖析完成，4 项待验证假设均有实测结论并回写至 `docs/lessons-learned.md` 与本工单，确认零静默降级、零 alloc retries。
- [ ] `docs/adr/0005-v4-simplified-architecture.md` 已创建并与 `ADR-0002`/`0003`/`0004` 建立双向引用；`README.md`、`docs/architecture.md`、`docs/training-guide.md`、`GLOSSARY.md` 与 V4 现行实现完全一致。
- [ ] 全仓校验全部通过：Rust `build_campaign.py --offline && --test --offline`、`ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels`、Dashboard `sync-ui.sh` & `node --test`。
- [ ] 独立空白上下文 `reviewer` 审查通过且无未解实质缺陷，规格与全部关联工单状态准确收口。
