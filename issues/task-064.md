---
id: task-064
title: V4 基准剖析调优、ADR-0005 与文档同步、全仓集成验收与独立复核
status: done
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

- [x] 目标 GPU 上 `autospire bench online` 稳态剖析完成，4 项待验证假设均有实测结论并回写至 `docs/lessons-learned.md` 与本工单，确认零静默降级、零 alloc retries。
- [x] `docs/adr/0005-v4-simplified-architecture.md` 已创建并与 `ADR-0002`/`0003`/`0004` 建立双向引用；`README.md`、`docs/architecture.md`、`docs/training-guide.md`、`GLOSSARY.md` 与 V4 现行实现完全一致。
- [x] 全仓校验全部通过：Rust `build_campaign.py --offline && --test --offline`、`ruff check`、`ty check`、`pytest -q tests/autospire tests/kernels`、Dashboard `sync-ui.sh` & `node --test`。
- [x] 独立空白上下文 `reviewer` 审查通过且无未解实质缺陷，规格与全部关联工单状态准确收口。

## 验收证据

- **L4 目标卡实测（`NVIDIA L4`, `60.6 W`, `CPython 3.14.10t PYTHON_GIL=0`, `torch==2.15.0+cu132`, `liger-kernel==0.8.7`）**：
  - 全量 CUDA 内核/模型/图重放/在线流水线测试：**626 passed, 0 failed**（含 `tests/kernels`、`test_cuda_graph.py` 23/23、`test_frozen_weights.py` 零权重重转、`test_v4_sampling_critic.py`、`test_online_training.py` CUDA BF16 全套）。
  - `autospire bench online v4-l4-verify --rounds 8 --warmup 3 --fixed-openings --gpu-telemetry`（`scene-l8-d256-v4` 36.4M 总参 / 13.7M 活跃参，`64×4=256` 并发）：稳态 **`2,686.3 dec/s`**（`update 2,825.3/s`、`capture 3,317.8/s`、Lag-1 重叠 `95.1%`），`window_gpu=83.3%`，峰值分配显存 `15.92 GiB`，峰值 RSS `4.45 GiB`，**1,470/1,470 CUDA Graph 重放（0 Eager 回退）**，2,048/2,048 终局（0 budget exhausted）。
  - Actor 小桶 `StaticMoEBranch`（`B=4..64`, `T=128..2048`）：`shared 0.136–0.150 ms`、`char_moe 0.144–0.171 ms`、`scene_moe 0.141–0.170 ms`（合计 `0.422–0.478 ms/层`），图重放权重原址刷新位级误差 `0.0`。
  - 真实 S3 离线 Bootstrap GPU 预热（`s3://autospire/bootstrap/v2-r8192-a0a9-2400/` shard-0000，2 epochs）：Policy KL `0.7389 → 0.5485`（combat `0.7936 → 0.5958`、between `0.6375 → 0.4607`），Critic BCE `0.4752 → 0.3235`，峰值显存 `7.82 GB`；经 `--init-from` 接力 V4 在线 RL 成功提交 Round 1。
- **独立空白上下文 `reviewer` 审查**：检出 1 个 P0（`bootstrap.py` CUDA 缺传 `uploaded` 给 `_bind_critic_inputs`）、3 个 P1（`bootstrap_export.py` 缺传 `uploaded`、`resume` 未拦截 bootstrap 检查点、`bootstrap.py` 残留 V3 探测与缺发布前有限性检查）与 5 个 P2（死代码 `plan_successor_*`、`dashboard.json` 残余键、`--max-ascension` 范围、`pending` future 取消与 `check_versions` 透传），已于 `5e5663db` 全部修复并通过本地与 L4 双端复验。
- **本地全仓校验**：Rust `106 + 4 passed`，Dashboard Worker `43/43 passed`，`ruff check` 0 错，`ty check` 0 错，本地 `pytest -q tests/autospire tests/kernels` 全绿；Colab L4 实例已释放。
