---
id: native-clean-002
title: 清除 Python 旧依赖与失效入口
status: done
category: enhancement
triage: ready-for-agent
depends_on: []
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 2 项。基线 `9d21cead`。

## 目标与边界

去掉孤立的 Python Protobuf、无效 locale、历史基准的失效比较入口。保留可核对的基线摘要与独立 C# 对拍。镜像带齐运行时词表资料，构建冒烟实际加载词表。

## 验收

- [x] 验证依赖锁、默认训练配置、基准入口、CLI 及词表加载。核对 Docker 和 CI 路径，区分文件检查与实机镜像构建。

## 验证记录

锁文件只移除 protobuf-py 及两个实现包。默认配置、CLI、缺库错误和会话测试通过。两个合成包可汇总，损坏摘要会报错，旧比较选项在读取文件前被拒绝。按镜像运行阶段复制源码、版本资料、机制表与原生库到临时目录，执行 Dockerfile 冒烟脚本成功加载 1,767 个定义。已核对 CI 路径。本机无 Docker 守护进程，未构建 Linux 镜像。
