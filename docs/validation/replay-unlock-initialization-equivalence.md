# 解锁状态对初始化与战斗遭遇的等价类

2026-10-15，当前 v0.111.0；DLL SHA256 `6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711`。沿用 [解锁依赖 DAG](replay-unlock-dependencies.md)。只读原生代码分析、隔离诊断枚举；没有修改生产初始化、IR 或搜索策略。

## 结论与适用边界

固定 seed、当前角色、三幕类型、进阶、单人 Standard/无额外 modifier、Neow 已揭示，并固定发现历史时，按正常时间线槽位依赖保守枚举：

| 第一幕 | 仅第一幕战斗生成 | 三幕完整战斗生成 |
| --- | ---: | ---: |
| Overgrowth | 13 类 | 34 类 |
| Underdocks | 22 类 | 64 类 |

这里的等价是**生成战斗遭遇队列及相关 RNG 状态相同**，不承诺遗物队列、事件队列、古代人选择或完整后续复播相同。每个类必须保留成员配置及其证据；不能选一个代表后丢弃其他成员，或将同类成员的遗物与遭遇拼接成不存在的账号状态。

这两个三幕上限不要求“积分节点已揭示集合是前缀”。如有独立证据确认每个已获得积分节点都已揭示，才可进一步压到 Overgrowth 19 类、Underdocks 22 类。未知配置不可直接套用这一更强假设。

## 实际影响链

```mermaid
flowchart TD
    SR[共享 Relic1～5] --> SB[共享遗物袋洗牌]
    SR --> PB[当前角色遗物袋洗牌]
    CR[当前角色 X3、X6] --> PB
    SB --> T[房间生成前 UpFront 状态]
    PB --> T
    T --> AP[共享古代人分配：固定两次随机调用]
    AP --> E[各幕事件列表洗牌]
    EV[Event1、Event2、Event3] --> E
    E --> Q[普通、精英、首领抽取]
    Q --> A[该幕古代人抽取]
    A --> NEXT[下一幕]
    H[发现历史与首局标记] --> D[生成后遭遇修正]
    Q --> D
```

`RunManager.InitializeNewRun()` 先填共享遗物袋，再填玩家遗物袋；均使用 `State.Rng.UpFront`。`GenerateRooms()` 先分配共享古代人，再逐幕调用 `ActModel.GenerateRooms()`。每幕先洗事件列表，再抽普通、精英、首领，最后抽古代人。

| 节点 | 原生实际影响 | 战斗生成等价处理 |
| --- | --- | --- |
| Relic1～5 | 每节点添加 3 个共享遗物，分别参与共享袋和玩家袋 | 每节点共增加 6 次 UpFront 消费 |
| 当前角色 X3、X6 | 每节点添加 3 个角色遗物，参与玩家袋 | 每节点增加 3 次消费；仅看战斗生成时两组可以合并 |
| Event1 | Underdocks 的 TrashHeap | 只影响 Underdocks 事件洗牌，增加 1 次消费 |
| Event2 | Glory 的 Reflections | 增加第三幕事件洗牌 1 次消费 |
| Event3 | Hive 的 ColorfulPhilosophers | 增加第二幕事件洗牌 1 次消费 |
| Darv | 共享古代人列表由空变为仅 Darv | 当前不改变战斗生成 RNG 消费；古代人身份仍可能改变 |
| Orobas | Hive 古代人列表 2/3 项 | 抽取仍为一次；战斗生成可合并，古代人选择不可合并 |
| Neow | 第一幕古代人列表 0/1 项、开局标记 | 空列表不抽 RNG；需独立处理。本表候选数固定为已揭示 |
| Underdocks | 是否允许选择该幕 | 来源已确定幕类型后，不再作为该幕内生成维度 |
| Act2B、Act3B | 时间线节点；当前实际幕模型没有对应替代幕 | 本版本生成不增加维度 |
| 角色解锁、角色卡牌/药水、共享卡牌/药水、非当前角色遗物、Daily、Custom/Seeds 等其余节点 | 可影响其他游戏阶段或模式入口 | 在上述固定初始化范围内，不进入战斗生成签名 |

Darv 的结论依赖当前版本：`UnlockState.SharedAncients` 实际只有 Darv 一个候选，0/1 项洗牌都消费 0 次；向后两幕分配时各执行一次 `NextInt(count+1)`。Hive 即便没有 Orobas 仍有 Pael、Tezcatara，Glory 固有 3 个古代人，因此每幕古代人抽取都保持一次。不能将这一结论无条件延伸到未来新增共享古代人的版本。

## 为什么可以按消费合并遗物配置

实测全部五个角色、每角色全部 128 个遗物节点组合，共 640 个配置：

```
T = 194 + 6 × 已揭示共享遗物节点数 + 3 × 已揭示当前角色遗物节点数
```

T 为 `InitializeNewRun` 后、`GenerateRooms` 前的 UpFront 计数；全解锁为 230，范围为 194、197、…、230，共 13 值。两组角色遗物的四种配置合为三种消费量；共享节点的具体身份也可在此范围内合并。

这不是假定“任何 RNG 调用都等价”。已核对当前 `ListExtensions.UnstableShuffle` 每次循环调用一次 `Rng.NextInt`，后者的 `MegaRandom.NextInner` 由一次 `NextDouble/NextULongInner` 计算结果，不按取值上界做拒绝采样。因此这些洗牌结束后，同 seed、同消费量具有相同内部随机状态。之后遭遇抽取自身的拒绝重抽不能按最终计数反推先前路径。

本版本事件池完整大小：Overgrowth 31、Underdocks 28、Hive 28、Glory 25；三个事件节点分别从所属幕删掉一项。

## 计数方法与假设层次

固定 Neow 已揭示。相关共享节点记作 `r1..r5,e1..e3`。槽位依赖投影为：

```
r4 ⇒ r3
r5 ⇒ r4
 e1 ⇒ r4
 e2 ⇒ r5
 e3 ⇒ r5
```

r1、r2 不因另一个遗物节点揭示而被强制揭示。五个遗物节点与三个事件节点由 256 种布尔组合缩为 48 种；再乘当前角色两个遗物节点的四种组合，得 192 种配置。Darv/Orobas 的四种组合将具体配置扩为 768 种，但不扩大战斗生成签名。

三幕签名为 `(T, e1 若第一幕为 Underdocks 否则忽略, e3, e2)`。按此分组得到 34/64 类。逐项枚举结果：

| 揭示状态假设 | 相关配置数，不计 Darv/Orobas | Overgrowth 首幕 / 三幕 | Underdocks 首幕 / 三幕 |
| --- | ---: | ---: | ---: |
| 共享节点完全按积分前缀揭示 | 36 | 13 / 19 | 16 / 22 |
| 满足正常槽位祖先关系，允许未揭示其他已获得节点 | 192 | 13 / 34 | 22 / 64 |
| 任意布尔配置，包括不满足槽位关系的修改存档 | 1,024 | 13 / 52 | 26 / 104 |

前缀行由 19 个积分前缀投影为 9 个相关状态，再乘角色遗物四态。槽位行是当前建议使用的保守边界；如果来源有修改存档证据，应使用最后一行或显式来源配置，而不是静默排除。

以下可复算保守三幕类数：

```python
from itertools import product
for underdocks in (False, True):
    keys = set()
    for b in product((0, 1), repeat=8):
        r1, r2, r3, r4, r5, e1, e2, e3 = b
        if r4 > r3 or r5 > r4 or e1 > r4 or e2 > r5 or e3 > r5:
            continue
        for c3, c6 in product((0, 1), repeat=2):
            t = 194 + 6 * sum(b[:5]) + 3 * (c3 + c6)
            keys.add((t, e1 if underdocks else 0, e3, e2))
    print(len(keys))  # 34, 64
```

## 原生差分验证

隔离诊断程序使用实际 DLL 的 `InitializeNewRun` 和 `GenerateRooms`，以真实候选集合初始化，不跳过随机调用、不补写遭遇。测试仅在诊断进程内设置当前 RunState/进阶管理器，使用无发现修正的 TestMode；不启动战斗、网络或完整复播。

每个组合检查三幕完整普通/精英/首领队列，以及各幕结束的 RNG counter 和全部四个内部 state 字段。所有同签名成员结果一致：

| 第一幕 | seed | 实际配置数 | 结构类数 | 该 seed 的不同生成轨迹数 |
| --- | --- | ---: | ---: | ---: |
| Overgrowth | unlock-impact-a | 768 | 34 | 27 |
| Overgrowth | unlock-impact-b | 768 | 34 | 34 |
| Underdocks | unlock-impact-a | 768 | 64 | 58 |
| Underdocks | unlock-impact-b | 768 | 64 | 64 |

共 3,072 个房间生成配置，单进程顺序执行；加上 640 个遗物池配置。没有全量复播或战斗批次。不同结构类在某些 seed 下会因拒绝重抽重新对齐；它们可以按该 seed 的实际输出再次合并，但不可据此降低通用 34/64 上限。此次验证进阶为 A0；静态合并规则的前提是各成员进阶固定，并非已对所有进阶分别回归。

## 仍需保留的输入与接入方式

- `number_of_runs == 0`：Overgrowth 会重排前几场普通/精英和事件。首局应作为独立初始化类别，本次非首局候选数不含它。
- `encounters_seen`：每幕会选择发现顺序中首个未见首领，否则保留随机首领；不是枚举所有遭遇 seen 位。每个固定幕最多考虑三个首领优先状态加“无覆盖”一态。Hive/Glory/Underdocks 没有额外普通遭遇发现修正，因此不能用这项解释 Hive 普通遭遇差异。
- 当前 headless `TestMode` 默认不执行发现顺序修正；来源 Standard 会执行。未知历史不能无声等同于全已见。以上 34/64 是解锁维度的上限，不是所有未知初始化输入的总上限。
- Neow 未揭示、幕类型未确定、多人与 modifier、其他游戏版本，需要另建条件，不直接乘进当前固定上下文结论。

建议诊断流程：先用首幕 13/22 类和来源动作目标证据筛选，再按后续幕展开到 34/64 类；保留类内真实解锁配置，用来源遗物/事件/古代人证据继续区分。最终选择具体初始化输入后再构建确定性 IR。此枚举属于初始化来源适配，不接入动作对象歧义的搜索 fallback，不让执行器临场决策。

证据来源：`RunManager.InitializeNewRun/GenerateRooms/ShouldApplyTutorialModifications`、`RelicGrabBag.Populate`、各角色与共享 `GetUnlockedRelics`、`ActModel.GenerateRooms/ApplyDiscoveryOrderModifications`、四个实际 Act 子类、`UnlockState.SharedAncients`、`Rng`、`MegaRandom`、`ListExtensions.UnstableShuffle`。诊断程序、计数 JSON、原始反编译文件留在已忽略的 `.local/diagnostics/unlock-impact/`，不提交临时输出。
