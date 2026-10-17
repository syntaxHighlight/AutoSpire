# 03 — Trace 共享循环与统一架构配置

## What to build

Trace 因果堆栈支持共享权重循环，Scene／Trace 分别通过 layers、loops 配置。只接受新字段，不保留旧配置、模型或训练检查点的迁移兼容；不接入 KV cache。

## Blocked by

02 — Scene 共享权重循环与 YAML 架构配置（已完成）。

## Status

ready-for-agent

## 验收标准

- [x] Trace 每轮复用参数、保留梯度与因果／padding mask，位置编码只加入一次。
- [x] YAML、CLI、Python 构造、模型 JSON 和训练签名统一使用 scene_layers／trace_layers。
- [x] 旧字段、旧模型版本、缺失配置字段和不匹配训练签名明确拒绝，不自动迁移。
- [x] 新配置保存加载及续训通过；更改 loop 次数拒绝续训。
- [x] 示例、文档、相关调用点及验证同步。

## Comments

2026-10-17：用户明确要求“不保留旧兼容”，覆盖任务 02 的兼容方案。SceneTrace 模型及训练检查点版本升级为 v2。独立 legacy 策略仍保留，其训练入口也改用统一的新配置名称。

完成日期：2026-10-17。策略、Trace 训练及架构测试 58 passed、1 skipped；配置与启动测试 93 passed。核心实现及循环测试 mypy 通过，相关文件 Ruff 通过；配置与通用检查点模块仍有 6 项既有类型诊断。未评测多循环整局资源或胜率。
