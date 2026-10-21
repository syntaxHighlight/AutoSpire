# 协议与代表性覆盖

本页合并初始 01–07 协议验收和后续接口修复。设计规范见 [spec](../../.scratch/tokenizer/spec.md)，环境见 [本地引擎](../engine.md)，当前全量测试与轨迹统计见 [现行回放说明](../reference/replay.md)。各夹具保留自身真实来源；受控注入的场景不视为自然对局，代表性覆盖不等于穷举游戏机制。

## 观察和动作约束

模型只接收玩家可知状态。种子、RNG、未知抽牌顺序、未来结果、调试字段及离线 `replay_evidence` 不进入观察。实例引用用于关联和指针，不作为种类或数值 embedding；无序实体重排保持等变性。未知、不适用、零分别编码，整数与 decimal 保留精确值；缺失关键字段、未知类别及资源超限明确失败。

`ActionSpace` 从当前原生合法空间生成分步前缀。提交校验 revision、来源、目标、完整性和多选数量，拒绝旧引用及不能完成的前缀。`tokens` 与 `command` 双向映射，合法性不依赖示范中是否出现该动作。地图查询不改变当前决策；异常或超时关闭会话，避免继续操作不确定状态。

费用区分不可支付、固定零、X 及角色专属资源。卡牌、药水与地图目标使用原生合法性判断；奖励领取、事件、商店和休息处通过原生操作及同步器续执行。特殊卡牌奖励保留具体实例的升级和附魔；选牌取消权限、奖励种类及观察 schema 的变更要求旧模型迁移或重训。

## 保留的最小证据

下表路径相对于 `tests/fixtures/`；`protocol/` 保存协议快照，`replay/` 保存回放回归输入及配套状态。对应 `tests/**/test_*.py` 持续验证协议。

| 范围 | 夹具与覆盖 |
| --- | --- |
| 战斗与数值 | `protocol/combat-roundtrip.json`、`protocol/combat-extended.json`、`protocol/combat-actions.json`：出牌、目标/无目标药水、结束回合、实例迁移；数值、未知字段和张量重排另有契约测试 |
| 五角色与效果 | `protocol/characters.json`：A10 五角色、星辰、充能球、Osty、Weak 施加与到期；附魔/灾厄关系部分使用合成契约样本 |
| 地图 | `protocol/map.json`：可见连接、当前/访问状态与 Boss；Winged Boots 非相邻路线由真实受控集成测试验证 |
| 提示与奖励 | `protocol/card-selection.json`、`protocol/card-rewards.json`、`protocol/card-bundles.json`、`protocol/reward-screen.json`：多选、重抽、卡包、嵌套奖励、满槽药水与离开奖励 |
| 非战斗 | `protocol/noncombat.json`：Neow、Smith、商店购买和移除、Morphic Grove、零金币；满槽药水有独立真实测试 |
| IR执行与观察投影 | `replay/ir-v5-nested.json`、`replay/checkpoint-execution-opening.json`：固定嵌套选择指令、公开状态投影；旧逐效果验证快照已退役 |
| 奖励恢复 | `replay/replay-reward-prefixes.json`：真实原生奖励前缀恢复 |
| 终局 | `protocol/terminal.json`：终局可编码，解码为空且拒绝提交动作 |

选牌使用实例身份和完整候选校验，重复同名候选不能任意按索引配对。来源构建按需绑定动作对象，产出可执行前缀；复播顺序执行IR中的固定命令，不进行来源验证或候选搜索。独立验收记录实际原生执行结果，不要求复现原始来源的全部状态。

## 复现入口

从项目根按 [引擎说明](../engine.md) 构建和设置环境后执行：

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . pytest -q
UV_CACHE_DIR=.local/cache/uv uv run --project . mypy
UV_CACHE_DIR=.local/cache/uv uv run --project . ruff check src scripts tests
```

真实引擎测试依赖 `AUTOSPIRE_ENGINE` 和 `AUTOSPIRE_DOTNET`；MPS 测试需要本机 GPU 可用。
模型结构与历史性能见 [模型验证](model.md)。

当前保留 `scripts/data/capture_catalog.py --engine vendor/sts2-cli --output data/catalog-24724944.json`
用于更新运行所需的静态目录。六个初始场景采集脚本已退役，源码可从 Git 历史查阅。
现有有效夹具保留原始来源，由对应回归测试持续读取，不因采集脚本退役而删除或重新采集。
专属测试和实现均已退役的状态快照移到 `.local/archive/`；通用目录遍历检查不作为长期保留整份旧快照的理由。
新增场景应按当前引擎协议构建受控输入；临时探查先输出到 `.local/diagnostics/`，
只有需要长期回归覆盖的最小样本才放入夹具目录。
原始运行报告、下载筛选详情和诊断转储放在 `.local/`。`docs/validation/evidence/`
只保留报告明确引用的精简指标、身份与证据索引；固定回归输入清单放在 `data/`，
保留来源 ID、路径、内容哈希与选例理由，不嵌入完整日志头或采集状态。
