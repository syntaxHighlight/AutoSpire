---
id: ADR-0001
date: 2026-12-24
status: accepted
deciders: [项目维护者]
---

# 进程内 Rust 模拟器为主线训练引擎，轻量 C# 桥接仅用于对拍与实机观战

## 状态

已采纳（v1.0.0 主线契约）。

## 背景与问题

*Slay the Spire 2* 原版逻辑封装在 `.NET 9` / Godot 程序集 `sts2.dll` 中。若在强化学习热路径中通过外部进程驱动原版 DLL 并经 JSON/IPC 逐帧通信，会引入严重的进程管理、序列化与托管运行时开销，且难以在单机多核与 Colab Linux GPU 环境中稳定实现千步/秒以上的并发采样。同时，系统仍需要一种可靠方式从原版 `sts2.dll`（`v0.115.0`）导出静态目录、做同种子规则对拍，并支持人类专家在 Steam 实机中观战训练好的策略。

## 决定

1. **Rust `spire-sim` 作为唯一训练与评估主线引擎**：在 [`vendor/spire-sim`](../../vendor/spire-sim) 中实现 STS2 `v0.115.0` 的进程内 Rust 模拟器（含 6 角色与 330 项真实怪物招式词表），通过 PyO3 与零拷贝只读数组视图向 Python 暴露稀疏配方、关系、合法动作与特权列；训练与评估零 `.NET 9` / `sts2.dll` 依赖。
2. **控制面 SSOT + 数据面零拷贝**：Rust [`spire_native`](../../vendor/spire-sim/spire_native/src/training/) 统一维护场景 Schema 与特征编码，Python 侧在启动时经 `install_recipe_vocabulary` 一次性下发词表至 Rust 共享；Rust 在多线程池内完成批量推进、强制链结算与特征编码，Python 仅回交候选序号。
3. **轻量 C# 桥接（`tools/sts2-bridge`）严格隔离在热路径之外**：在主仓库内维护零 Protobuf、零 NuGet 依赖的 [`tools/sts2-bridge`](../../tools/sts2-bridge/README.md)（`GodotStubs`、`Sts2Bridge.Core`、`Sts2Bridge.Headless`、`Sts2Bridge.LiveMod`），仅用于本地静态目录导出、JSONL 同种子对拍以及连接 `autospire play` 的 Steam 实机观战。
4. **设备支持聚焦 CUDA 与 CPU**：训练与评估仅维护 CUDA（主线高吞吐）与 CPU（参考实现与本地调试）。

## 备选方案与拒绝理由

- **直接以 C# 无头进程作为训练引擎**：托管运行时开销大、跨进程 JSON 序列化与 IPC 成为瓶颈，且在 Linux GPU 训练节点部署原版游戏资产存在环境与许可摩擦。
- **在 Rust 与 Python 之间引入 Protobuf / gRPC**：热路径每步仍需编解码与对象分配，增加构建链复杂度，不如“控制面声明式编译 + 数据面零拷贝 `int32`/浮点列借用”简洁高效。

## 影响与约束

- 更新 Rust 规则或编码 ABI 后须重新执行 `python3 vendor/spire-sim/tools/build_campaign.py`，并保持 Python 侧与原生扩展同步。
- 规则正确性依赖 `Sts2Bridge.Headless` 同种子对拍与 `tests/autospire/` 原生契约测试共同保障；训练侧不承担任何 C# 进程暖启或兼容性负担。
