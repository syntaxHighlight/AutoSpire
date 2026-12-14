# v0.114.0 原生定义来源与旧目录差异

[batch-001](../issues/batch-001.md) · [字段和机制证据](v114-public-fields-20261212.md) · [离线导出器](../src/autospire/engine/native_inventory.py)

## 结果

从构建绑定的五张未压缩快照按字段提取 1,535 个唯一 ID。与 build 24724944 目录共有 1,357 个，新增引用 178 个。另有 329 个按敌人限定的招式，加 STUNNED 构成 330 个 Critic 符号。招式不计入定义。卡牌形态和能力分别出现 167、25 个不同参数键，不能据此推断参数都公开或每个键都代表独立效果。

| 种类 | 证据范围 | 观察到 | 旧表缺少 | 仅旧表见 |
|---|---|---:|---:|---:|
| CHARACTER | characters 与奖励和遗物池的角色键相互核对 | 6 | 1 | 3 |
| CARD | cards 形态，起始牌组、奖励池引用 | 718 | 122 | 7 |
| POWER | actors.powers 的键与 id | 321 | 39 | 1 |
| MONSTER | actors.moves 所有者 | 107 | 0 | 19 |
| ACT | rooms.acts | 4 | 0 | 1 |
| ENCOUNTER | 普通、弱、精英、Boss 池 | 80 | 0 | 18 |
| EVENT | 事件、古神及共享古神池 | 70 | 5 | 4 |
| RELIC | 开局、角色与共享遗物池 | 166 | 8 | 141 |
| POTION | 角色奖励池 | 63 | 3 | 6 |

仅旧侧见到的 200 个 ID 中包含 7 个 MOCK 卡牌。另有 103 个旧 ID 的种类超出本次范围。池中缺席不证明定义已删除，尤其不能据此删除 141 个遗物。未解压 public-*.json.gz，未覆盖完整物品模板、事件变量表和运行时全部可达定义。此表可用于审核和检测漏项，不能直接充当完整训练词表。

## 复核

在仓库根目录运行以下命令。可选的 packet 来自 [009 留存帧](batch-baseline-20261212.md)，不需要重新跑局。

```sh
.venv/bin/python -m autospire.engine.native_inventory --packet .local/batch-009/000.json
```

本机输出已保存在 `.local/batch-audit/native.json`。移除 packet 参数也可仅核对仓库中的快照。用 --catalog 指定带 model_ids 的比较目录。导出器读取 [Rust 常量](../vendor/spire-sim/spire_native/src/sim/mod.rs) 选择对应版本，核对清单、actors 和 rooms 的游戏身份。此次真实帧的游戏与适配器摘要均吻合，帧 SHA-256 为 `6a3090fc443637d04fd975fdd735a7c5c0e14cc707375b0c9749cffdd4367551`。输出另列各输入文件摘要，程序集身份不能代替整份 Rust 二进制证明。

sources 按 ID 记录来源，card_parameters 按原生形态顺序列参数键，power_parameters 列能力统计键。comparison 分列未收录、旧侧独有和共有但规则变化未知的 ID。旧[审核资料](../data/static/reviewed-mechanism-tags-24724944.json)引用证据摘录，当前清单记录源码文件摘要，两种摘要不能直接比较。缺少成对规则证据时保留未知。比如 Bash 两种形态的 Damage 与 VulnerablePower 变化只证明形态差异，不能证明跨版本仅数值变化。

[回归测试](../tests/autospire/test_native_inventory.py) 先从原生来源构造对照集合，再只移去 CARD.DEFEND_FOOL。应精确报告这一项，且适配器身份不匹配的留存帧不能通过核对。

## 编译时补充

实际安装时，将上表与 Rust 构建内的公开模板、事件名称及[版本注册表](../vendor/spire-sim/campaign/src/lib.rs)取并集。最终有 1,761 个定义，包含卡牌 728、能力 333、遗物 316、怪物及召唤物 121、遭遇 80、事件 75、药水 69、附魔 24、角色 6、充能球 5、章节 4。包含原生通用项和别名，数量不能推导实际可达内容数。新增的模板及注册项未自动取得机制标签。

验收中有一次 `MONSTER.WUPPY` 漏项。上游为了已有模型的编号稳定，将该宠物放在 `MonsterKind::V0113_ONLY`，未放入 `ALL_KNOWN`。修复后从当前版本注册表另补 18 个公开身份，含 1 个宠物、4 个卡牌 ID、12 个能力 ID 和 1 个事件 ID。与模板、快照一起排序后编号。宠物与同名遗物使用不同定义。见[回归样例](../tests/autospire/test_training_vocabulary.py)及[验收记录](training-batch-validation-20261212.md)。
