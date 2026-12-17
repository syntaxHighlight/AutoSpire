---
id: hybrid-004
title: 训练集成、清理旧入口并验证恢复
status: done
depends_on: [hybrid-001, hybrid-002, hybrid-003]
parent: null
---

# 训练集成、清理旧入口并验证恢复

对应[同步混合训练规格](../specs/synchronous-rloo-gae-20261217.md)的 A4。集成 [hybrid-001](hybrid-001.md)、[hybrid-002](hybrid-002.md)、[hybrid-003](hybrid-003.md)，清理异步组池和旧优势路径，更新基准、训练面板和运行文档。

## 验收

- [x] 从训练入口切换模式，评估和 RLOO 不推进暂停局。进程重启时保留已提交轮号和课程，使用新游戏。
- [x] 每轮记录采集和更新耗时、优势来源、策略决策及真实终局。基准按模式核算，训练入口和面板不依赖旧开关。

## 验证证据

2026-12-17 在本地项目环境运行 `ruff check`、`ty check` 和 `git diff --check`，均通过。启用锁定版本的 Z3 后，`python -m pytest -q -m 'slow or not slow' tests/autospire tests/kernels` 通过 858 项，因本机无 CUDA 跳过 111 项。

[训练集成测试](../tests/autospire/test_online_training.py)覆盖评估、两次启动共七轮、未提交目录、整局预算耗尽和中断保存。[基准测试](../tests/autospire/test_bench_online.py)按轮核对行为策略和片段连续性。

另用 Rust 模拟器、CPU、五角色小模型从零训练 41 轮。训练种子 22170041，模型宽 32、两头、FP32，RLOO 每轮一组四局，GAE 五槽各 192 步。第 32 轮后每角色评估一局。启用行为概率审计，41 次提交和 41 次优化器更新均成功。第 41 轮五个槽接回了第 39 轮的游戏。检查点回读核对了 118 个权重张量和 273 个优化器状态项。两种模式各自的学习器回放也通过了概率审计。生产规模显存、吞吐和收敛未测。
