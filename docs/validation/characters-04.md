# 04：角色专属状态与附加效果

验证日期：2026-10-02。来源固定 build 24724944、上游 commit 084d1aa3d8e118ca7ce8d8774ad16d6be9c92367；观察扩展的 SHA-256 记录在 `tests/fixtures/characters.json`。

## 覆盖表

| 字段类别 | 编码 | 验证证据 |
| --- | --- | --- |
| 五个角色、难度 10 | 角色种类与难度精确值 | 五个真实引擎受控战斗场景，每角色出牌前后各一帧 |
| Regent 星辰 | 当前资源与各牌星辰费用及 X 语义 | 起手 3 星辰与原始牌属性 |
| Defect 充能球 | 球种类、槽位、顺序、被动和激发值 | 起手 Lightning 球、3 个槽位 |
| Necrobinder Osty | 宠物种类、HP、最大 HP、格挡及所属关系 | 起手 Osty 与可见 power |
| Ironclad/Silent 基础状态 | 卡牌、资源和动态效果 | 五角色实体及真实 Neutralize 出牌 |
| 可见 power | 稳定 ID、层数、类型、所属实体、机制参数 | Neutralize 施加 Weak 1，结束回合后移除；独立层数变化契约测试 |
| 遗物 | 稳定 ID、显示计数、状态、叠加数、参数 | 各角色初始遗物；无显示计数区别于零 |
| 卡牌实例状态 | 各牌堆、费用、升级、关键词、retain/sly/exhaust 标志、机制参数 | 真实牌区迁移；起手和出牌后属性 |
| 卡牌附加效果 | enchantment/affliction 种类、层数、所属关系 | 编译后的导出路径；合成附件契约测试，未声称真实事件附魔验证 |

受控场景通过 debug enter_room 进入战斗，不能当作自然通关轨迹。原始观测仅保留 11 帧：五角色各两帧，Silent 额外一帧验证效果到期。

## 发现与修复

WeakPower 的机制参数包含精确十进制 `0.75`。曾在整数字段边界明确失败，随后补充 .NET decimal 的 96 位系数、符号和小数尺度编码。测试覆盖 29 位最大系数，避免 Decimal 默认精度归一化造成舍入。

power 只导出 IsVisible 为真的对象。抽牌顺序仍不导出。角色资源缺失、已知零与不适用分别编码；未知扩展或缺失机制字段明确失败。词表对未注册实体种类拒绝编码，不能把新增效果吞进通用 UNK。

当前使用可见结构化属性加种类 ID，不解释每张牌或每个效果的执行规则。本票不是所有卡牌与遗物组合的游戏仿真认证。非整数附加效果层数、超出既定来源类型范围等仍需显式协议扩展，不能截断。

## 复现

```sh
uv run --project . python scripts/capture_characters.py \
  --engine .local/wuhao21-sts2-cli-084d1aa \
  --output .local/characters.json
uv run --project . pytest tests/test_characters.py tests/test_numbers.py tests/test_observation.py tests/test_tensors.py -q
```

实例和关系的重排、padding、未知类别、缺失机制字段、资源超限在相关契约测试中验证；模型端真实 MPS 基线由任务 08 验收。
