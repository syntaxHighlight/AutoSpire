---
id: native-clean-002
title: 清除 Python 旧依赖与失效入口
status: todo
category: enhancement
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 2 项。基线 `9d21cead`。

## 目标与边界

去掉孤立的 Python Protobuf、无效 locale、历史基准的失效比较入口。保留可核对的基线摘要与独立 C# 对拍。镜像带齐运行时词表资料，构建冒烟实际加载词表。

## 验收

- [ ] 验证依赖锁、默认训练配置、基准入口、CLI 及词表加载。核对 Docker 和 CI 路径，区分文件检查与实机镜像构建。
