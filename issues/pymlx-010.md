---
id: pymlx-010
title: 切换正式入口并退役 Swift 与旧 Node 路径
status: cancelled
category: enhancement
triage: ready-for-agent
depends_on: [pymlx-009]
parent: pymlx-000
---

**2026-12-14 取消。** Swift 和 Node 诊断已分别在 4b2fb5ac、0e4c11bd 退役，正式入口随后切至 PyTorch。原定 MLX 净环境验收未补齐，不再作为清理前置。 [现行训练边界](../docs/adr/0012-rust-training-batches.md)

已发布 · 2026-11-23

在 Python 替代实现与切换验收通过后，按清单移除 Swift 包、SwiftPM 构建工具、已被承接的 Node 实现与当前运行接线。保留可追溯的历史实测和原生审计证据。 [规格 B5、A10](../specs/python-mlx-migration-20261123.md) · [迁移架构](../docs/adr/0006-csharp-engine-python-mlx.md)

- [ ] 每项退役内容有替代入口、证据出处或明确退役理由。仍使用的 AutoSpire 范围检查工具、Node 独有断言、Metal 资源及共享头的引用已迁齐。核对未完成工单与复用证据的去向。
- [ ] 更新 README、引擎文档、现行规格、项目验证配置、构建接线及架构决定。维护者确认后按清单处理本机可重建旧产物。含唯一来源的权重、轨迹、报告、引擎或其他用户数据留存。
- [ ] 在无 Swift 源码、SwiftPM 输出及 Node 依赖的新环境，从 CPython 3.14t 安装产物验证五个入口、原生与设备检查、真实训练/恢复和诊断归档冷读，并确认正式依赖导入后 GIL 关闭。历史引用能辨认原版本及可访问证据。

待核对的退役范围包括 Swift 包和构建/剖析脚本、Gnosis 运行门禁、现行 README/引擎说明、Node 中尚未替换的原生断言和专用审计工具。模型权重、经信任的轨迹、Native 源码与只存在于历史对照中的证据按来源留存。48 槽实测的吞吐与热轮审计仍阻塞本票。 [性能验收](pymlx-009.md)
