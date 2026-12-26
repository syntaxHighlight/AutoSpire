---
id: task-024
title: 按消费者裁剪原生轨迹和后继监督
status: done
depends_on: []
parent: online-pipeline-performance
category: enhancement
---

# 按消费者裁剪原生轨迹和后继监督

评估只需摘要。普通训练的后继监督确定关闭时仍生成目标。调整内部原生采集契约及物化边界。

关联[在线训练与评估性能规格](../specs/online-pipeline-performance.md)。

## 验收条件

- [x] 普通评估释放过期帧并跳过轨迹解码、行为概率回读与后继目标。保留终局、有效步数、失败和进度证据，审计仍走完整路径。
- [x] 后继关闭时跳过目标编码与目标配方，保留下一步布局、训练行为和连续性证据。启用、审计和退火交界不漏目标。

## 验证

原生引擎、轨迹、取消与回合调度测试。

补充运行 `test_bench_frozen.py` 的单局 CLI 测试，复现基准依赖未保留的 `step.prepared`。现改为直接读取调度器已计算的形状，并在采集后只准备回放抽样。单局终局决策数、Actor 请求数、形状分布与回放采样计数一致。测试改查当前分布与采样耗时字段，移除了早已不生成的 `workload` 和 `native_and_host_totals` 断言。

Rust 离线测试 83 项通过。`test_native_capture_modes.py` 验证普通评估释放帧、摘要计数、预算拒绝、审计重读与后继开关。`test_recipe_actor.py`、`test_cuda_graph.py` 在 CPU 测试 eager 和图回读缓冲区只取动作，训练和审计缺少概率仍被拒绝。三轮延迟更新测试确认采集开关 `[开, 开, 关]`，实际后继计数 `[4, 0, 0]`。设备端异常概率标记有 CUDA 用例，本机无目标设备，未执行该用例。
