# 05 完整策略训练集成与固定配置验收

## What to build

统一验收[规格](../spec.md)中的新输入架构及执行优化，通过既有公开策略生命周期和训练update/evaluate入口验证完整动作、因果性、梯度、保存恢复与在线状态。对固定默认配置做有界资源测量；不选择参数或启动长训练。整理相关模型文档、版本和剩余风险，避免把局部数学优化与输入架构变化混为数值等价。

## Blocked by

[01 普通 Scene 的所属对象属性编码](01-owner-attributes.md)

[02 水晶球轻量输入与工具坐标完整动作](02-crystal-specialization.md)

[03 字段参数共享连续存储](03-contiguous-field-parameters.md)

[04 候选分桶与训练评估直接归约](04-bucketed-supervision.md)

[普通动作：01 固定阶段评分与等价验收](../../staged-action-scoring/issues/01-fixed-stages.md)

[Packed Trace：03 Packed Trace 主干与策略集成](../../packed-trace/issues/03-backbone-integration.md)，其01／02依赖也须已验收。

## Status

ready-for-agent

## 验收标准

- [x] 普通／水晶球／多选混合轨迹，全部合法动作、条件概率、完整动作分母和价值归约正确。
- [x] 当前标签／未来／跨轨迹扰动隔离，Scene与完整Action交替，每个真实动作只占一个位置。
- [x] checkpoint、packed GDN及SDPA原路径、在线追加／crop／事务回滚、保存加载后更新回归通过。
- [x] 一／两对象槽位与可配置宽度的最小功能检查完成，不运行训练参数网格或替用户择优。
- [x] 固定配置有界更新的梯度／参数有限，成本报告区分物理容量、活跃张量、驱动分配和进程内存；未测项明确。
- [x] 原生水晶球执行或环境欠项、架构压缩的质量风险、旧权重限制与用户后续参数入口均准确交付。
- [x] 检查完整差异，保留既有工作区改动；所有相关ADR／配置／架构和资源说明反映最终实现。

## Comments

2026-10-23：此任务的ready-for-agent不表示依赖完成。主要验收seam沿用用户此前确认的策略／训练入口；新输入无需与旧架构logits等价，执行优化需与固定新架构参考一致。

2026-10-23：已完成。代码、公开策略／训练入口、CPU及真实MPS验证已验收；依赖亦已完成。完整测试、原生执行、容量与独立资源测量及限制见[统一验收记录](../../../docs/validation/model-input-compute.md)。Status保留triage语义，完成情况以勾选和本条记录为准。
