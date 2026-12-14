---
id: pymlx-004
title: 归拢 Python MLX 原语和共享 Metal 资源
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-001]
parent: pymlx-000
---

**2026-12-14 取消。** PyTorch 已替代 MLX，不再迁移 Swift 的 MLX 资源或补做原安装包验收。依赖该资源布局的 pymlx-006 同步取消。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

已发布 · 2026-11-23

从 Python 安装包运行现有 Metal 路径，并提供记录、字段、打包布局与稀疏场景关系所需原语。当前 Python 内核横跨 `swift/` 读取 Metal 源码，影响最后退役。 [规格 B4、A4](../specs/python-mlx-migration-20261123.md) · [既有 Python 内核](../src/kernels/mlx_scene_attention.py) · [数值诊断](../tests/kernels/check_sparse_attention.py)

- [ ] 迁移实际使用的 `Common.h`、`Forward.metal`、`Backward.metal`、`EdgeBackward.metal`，更新共享头的间接引用、打包路径和资源测试。
- [ ] CPU 布局与 Metal 执行的验证分别可复跑。在没有 Swift 树的环境中从已安装包加载资源，覆盖变长前反向、场景隔离和稀疏关系梯度。
- [ ] 复用 Python 记录嵌入，以固定输入评估可提取的旧 NumPy 布局叶子，核对现行模型所需的字段、掩码、归属索引、重复关系边和精度边界。

123 项真实 Metal 内核与 10 项 CPU 内核/布局单元验证通过，1003 个布局元数据样本一致。安装包包含四个物理 Metal 资源。冻结 GRU 和 Transformer 的 FP32 与 BF16 共有 24 个逐张量对照，均逐元素一致。完整多选动作仍需额外跨语言审计。 [内核](../src/kernels/) · [对照脚本](../.local/backbone-parity.jyc0IK/check.py)
