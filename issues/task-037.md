---
id: task-037
title: 对齐实机桥接场景动作语义并补齐 LiveMod 调度与单步协议
status: done
category: bug
triage: ready-for-agent
depends_on: [task-034, task-035]
parent: code-quality-remediation
---

# 对齐实机桥接场景动作语义并补齐 LiveMod 调度与单步协议

关联规格：[code-quality-remediation.md](../specs/code-quality-remediation.md)（对应审计 `#10`、`#11`）。

## 目标与上下文

1. **桥接与训练动作域、布局及字段错位（`#10`）**：
   - `PublicStateExporter.cs`（L429-478）在 `phase=event` 等非战斗阶段仍发 `MOVE_TO_NODE` 且选择上下文固定为空，仅覆盖 5/19 动词；
   - `py_ext.rs`（L2182-2195）桥接构帧虽写 `in_combat=1` 却缺失 `combat` 区块行，导致 `scene.rs`（L220-231, L297-325）无法触发战斗隐藏与冷池分流；
   - C# 输出 `intent_type` / `row` 而 Rust 读取 `intent` / `floor`，且未共用效果行补全；
   - `py_ext.rs`（L2327-2353）静默丢弃未解析动作引用，仍输出有限分数。
2. **LiveMod 未接入调度且单步许可失效（`#11`）**：`LiveModEntrypoint.cs`（L13-17）只构造未启用的 `LiveModController`（L15-33），仓内无绑定事件或调用 `StepOnceAsync` 的入口；`play.py`（L152-166）消费单步令牌后仍返回 `paused=true`，被 `LiveModController.cs`（L70-82）拒绝执行。

## 验收条件

- [x] `PublicStateExporter.cs` 按当前可操作阶段输出对应合法候选；对尚未支持的阶段显式暂停并给出明确原因，不误发地图移动候选。
- [x] Rust 桥接构帧与训练构帧共用 `combat` 区块、效果补全、`intent`/`floor` 字段契约、冷池布局和严格引用解析；入站缺少必要来源/目标引用时报错拒绝，不再静默丢弃操作数。
- [x] 固化一份最小真实公开战斗与非战斗 JSON 样本（不含私有列）纳入普通 CI 跨语言测试，逐项校验可见集合、冷池槽数、动作操作数与相邻决策；具备本机 DLL 时额外跑 Headless 对拍。
- [x] `LiveModEntrypoint` / `LiveModController` 显式绑定游戏线程可交互事件、启停与销毁；区分“本次执行许可”与“后续暂停状态”，异步返回后重新核对局、帧与候选身份。
- [x] 验证单步令牌仅执行一次、执行失败时返还、换局或换帧后旧响应被丢弃。

## 验证入口

- `PYTHONPATH=. uv run pytest -q tests/autospire/test_sts2_bridge.py tests/autospire/test_play_server.py`
- `cargo test --release --frozen -p spire-native`
- C# 构建/测试及本机 DLL Headless 验证（缺真实游戏客户端时明确注明边界）
