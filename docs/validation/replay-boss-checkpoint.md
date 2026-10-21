# Boss 战后检查点

2026-10-18，固定游戏 public-beta build 24724944（v0.111.0+41cef1ea）、.NET 9.0.20。用户授权在票 05 中先开放对应检查点。

`AutoSpireReplayCheckpoint.cs` 的 `BeginFinishedCapture` 白名单加入 `RoomType.Boss`。捕获的是原生 `EndCombatInternal → MarkPreFinished → SaveRun` 已经发生的保存，没有新增 `SaveRun` 调用。原有单房间、非父事件、玩家存活、遭遇提供奖励、保存与底层写入任务完成、所属奖励视图检查全部保留。

同一当前 Python 实现分别使用修改前冻结引擎和修改后引擎，串行运行两条历史失败来源；每条构建均带 fresh 独立验证。search/reload/backtrack 限制保持 64/40/256，单次构建时限 120 秒，未扩大到全量。

| 来源 | 修改前 | 修改后 | 新恢复点 |
| --- | --- | --- | --- |
| `0bf5a4c69042f630` | 17 场、404 动作；index2774 缺所属书签 | 23 场、576 动作，完整胜利 | 第二幕 Knowledge Demon 战后，1 次 reward restore |
| `cf149488c71aba72` | 8 场、214 动作；index1198 缺所属书签 | 20 场、674 动作，完整胜利 | 第一幕 Lagavulin Matriarch 战后，1 次 reward restore |

两条修改后产物另经禁止导入构建器、禁止读取原始来源日志的隔离复播，各自通过并到达原生 victory；动作数与构建后验证一致。两幕奖励恢复后的实际后缀均能过幕并到达终局。

终局是 Architect 事件。两条路径仍保留第三幕 Test Subject / Queen 的历史 `pre_finished_combat` descriptor，`reward_checkpoint_ready` 为 null。这不是终局新生成的奖励存档，本轮没有改动历史书签保留语义，不能描述为“终局没有检查点”。

新增测试输入 `tests/fixtures/replay/boss-reward-prefix.json` 仅保留 `cf149488c71aba72` 的 start 与 216 条执行指令，不包含存档投影或原始日志。对应原生测试验证：真实 Boss 保存和结束任务完成、`pre_finished_room` 为 Boss、恢复后玩家与奖励相同、原生 Offer 等待真实输入，以及离开奖励进入第二幕后当前 descriptor 清空；关闭 reward capability 时保留原来的 `pre_room`。修改前引擎在预期的 Boss stage 断言失败，修改后开关两项通过。

验证记录：

- 原生构建成功，0 错误、10 条既有警告；新增测试 Ruff、设置 `MYPYPATH=src` 后的单文件严格 mypy、两仓库 `git diff --check` 通过。
- 新增 Boss 测试 2 项通过。已有奖励边界定向集合 5 项通过、14 项因缺外部输入跳过、7 项未选择，不能声称整套奖励测试通过。
- 旧 `test_reward_flag_cannot_be_changed_on_running_state` 在普通入口恢复时未返回 JSON 即退出，修改前冻结引擎同样失败；未扩大本轮去修复该既有测试/协议兼容问题。第一次运行 harness 未设置项目 `DOTNET_CLI_HOME` 导致写入 `~/.dotnet` 被沙箱拒绝，设置后构建成功。
- 修改前两条构建分别约 5.12/3.86 秒，修改后约 7.24/8.03 秒。新路径执行明显更长，这些单次数据不能衡量捕获开销或证明稳定性能；没有新增全局主动保存或开启搜索快照。

各来源哈希、运行时身份、停止位置、时限、验证摘要见 [验收证据](evidence/replay-boss-checkpoint-2026-10-18.json)。票 05 的瓶中精灵边界和其他来源缺口仍开放。
