---
id: native-clean-012
title: 同步使用说明并集成复查
status: done
category: enhancement
triage: ready-for-agent
depends_on: [native-clean-001, native-clean-002, native-clean-003, native-clean-004, native-clean-005, native-clean-006, native-clean-007, native-clean-008, native-clean-009, native-clean-010, native-clean-011]
---

[原生训练主线清理与契约校准](../specs/native-cleanup-20261219.md)第 12 项。基线 `9d21cead`。

## 目标与边界

校准现行 README、引擎、剖析与部署说明，实际检查运行入口、参数和资源。独立复核跨工单契约及最终差异。

## 验收

- [x] 复用定向证据，补跑 Python、Rust 集成、静态检查和本地工单核对，分别列出不可用的设备与外部环境。

## 验证记录

对照本地 main 上的发布提交 `cb4174fd` 完成各工单实现和三组独立复核。已复现并修复多级附魔奖励、尾部抽样舍入、非有限训练状态、存储转发与上传失败日志、恢复事件乱序、多卡计时及基准监控窗口等问题。核对 README、引擎、剖析、部署和 CLI 帮助，实际导出 Netron JSON。新词表 4,909 行，敌招 330 项，默认模型总参数 27,026,324 个，单角色激活 16,669,844 个。

- 离线 Rust 测试通过 78 项（campaign 15、spire-native 63），并重建 Python 3.14t 扩展。只带运行时资源的隔离目录加载 1,767 个定义。
- `uv run --project . --locked python -B -m pytest -q tests/autospire tests/kernels` 在 CPU 上通过 994 项，跳过 159 项，该次默认未选慢测。最后一次遥测调整后，训练、存储、CLI 和基准组合回归 187 项通过，包含与前述检查重叠的项目。最终 73 个慢测分组验证，71 项通过，2 项因无 CUDA 跳过。
- 额外的 Z3 分批对照 1 项和 Node Worker 6 项通过。项目配置下的 Ruff、ty、三个改动脚本的类型检查、127 处构造调用的签名核对、文档链接及 `git diff --check` 通过。项目默认 ty 只检查 src，单独检查旧测试夹具仍有类型诊断。
- 本机没有 CUDA 设备或运行中的 Docker 守护进程。未执行 Linux 镜像构建、真实 GPU 图捕获和性能测量、云端上传或删除。未改写既有数据，未运行独立 C# 对拍或全量数据扫描。
