# 重放决策样本提取

2026-10-04，基于 `.local/replay-recovery-2026-10-04` 的同一批 323 条来源重新转换，输出至 `.local/data/replay-decisions-2026-10-04`。262 条轨迹贡献 51,638 个样本；原有 40,092 个战斗样本数量逐轨迹一致，新增 11,546 个非战斗样本，其中 7,795 个来自未完整重放轨迹。完整重放仍为 80 条，包含 1 条胜利。

| 新增决策阶段 | 样本数 |
| --- | ---: |
| 地图 | 3,337 |
| 奖励界面（含药水操作） | 4,235 |
| 卡牌奖励 | 1,420 |
| 事件 | 905 |
| 局外选牌 | 706 |
| 休息 | 580 |
| 商店 | 359 |
| 卡包 | 4 |

转换器的 `--include-noncombat` 在原有已校验战斗样本之外，导出选路、事件、休息、商店购买与移除、奖励领取、奖励选牌、卡包、局外选牌及药水操作。具体覆盖以本批实际样本统计为准；动作协议支持某类决策不代表本批一定有示范。

## 验证边界

非战斗选择先进入待校验队列。其后的完整战斗通过现有检查点校验后，提交该战斗开始前的非战斗样本，标记 `validation_scope=following_checked_combat`。终局检查通过后，提交剩余尾段，标记 `validation_scope=full_run`。样本保留 `sequence` 和 `validated_at_sequence`，可追溯输入和提交边界。

后续重放失败不撤销已校验片段，只丢弃未提交尾段。游戏内正常死亡与重放校验失败是两回事；正常死亡轨迹仍可提供示范。控制台命令、缺少开局等整局排除规则保持不变，重载分支仍沿用原有校验与保留路径逻辑。

这是沿用现有重放检查点的分段验证，不代表完整内部状态逐字段一致。当前没有独立的非战斗房间完成校验，因此未到下一场已校验战斗、又没有通过终局核对的非战斗尾段仍会丢弃。

## 标签含义

非战斗样本记录 `sample_scope=noncombat`，默认 `action_origin=reconstructed_log_choice`：动作来自日志约束下的原生重建，不承诺恢复历史 UI 点击的精确时间和领取顺序。自动生成的离开奖励、离开商店、进入地图前的唯一推进动作不作为示范；Architect 结尾对白也不导出。

`replay_evidence`、种子和验证元数据不进入模型观察。观察、动作词表及模型输出接口没有改变。默认不传新开关时仍只导出战斗样本；缓存检查包含提取范围，不能在两种模式间误复用。

## 使用

将待处理来源的 manifest 放入新数据目录，沿用 README 的本地引擎环境：

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.execution.converter \
  --dataset .local/data/replay-decisions-2026-10-04 --engine vendor/sts2-cli \
  --profiles data/replay-profiles-v1.json --include-noncombat
UV_CACHE_DIR=.local/cache/uv uv run --project . python -m autospire.replay.validation.report \
  --dataset .local/data/replay-decisions-2026-10-04 \
  --output .local/data/replay-decisions-2026-10-04/replay-report.json
```

新数据目录包含原有战斗和新增非战斗样本，不能与旧战斗目录直接拼接，否则会重复训练同一战斗。训练/验证应按整条轨迹及玩家/种子关联分组，禁止把同局的战斗与非战斗拆到两侧。需要重新构建训练集词表并检查验证集动态事件类别；动作往返通过不等于冻结词表可编码所有样本。

## 本批验证结果

- 全部 51,638 个样本通过观察编码和合法动作往返；原有战斗的序号、阶段及具体原生命令逐条一致。
- 按玩家/种子连接分组，共 67 个独立组，种子 42：训练 199 条轨迹、38,574 个样本；验证 63 条轨迹、13,064 个样本。
- 初次审计时，验证有 13 个样本遇到未见类别，历史机器证据保留在 `vocabulary_errors`。随后完成[共享身份与目录修复](vocabulary.md)，同一划分下全量 51,638 个样本均通过冻结词表及动作往返审计；没有删除样本或用验证观察扩表。训练入口现默认在词表缺项时停止。
- 定向测试包含原生引擎，共 207 项通过；随后报告新增边界检查对应的 7 项测试通过。Ruff 与 diff 空白检查通过。没有启动模型训练。

最小机器证据与固定划分见 [replay-decisions.json](evidence/replay-decisions.json)。逐轨迹来源/样本哈希和完整结果保存在 `.local/data/replay-decisions-2026-10-04/replay-report.json`；历史对照审计结果保存在同目录的 `encoding-audit.json`。依赖旧 recovery 数据的临时 `audit.py` 已随清理移除，当前编码审计使用 `scripts/maintenance/audit_replay_encoding.py`，命令见[词表验证](vocabulary.md)。历史战斗样本逐条对照不再具备本地复现输入。
