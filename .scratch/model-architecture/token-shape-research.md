# 对象 token 形态调查

日期：2026-10-17。仅调查当前工作区，不修改实现或 ADR；下列建议尚非已确认设计。

## 结论

主路线建议采用**确定性字段记录 → 对象内编码 → 一个对象一个向量位置；场景对象数可变，batch 内 padding**。不要先为所有类型拍一个全局固定最大槽位数。字段标签固定，embedding 与投影可训练，两者不矛盾。固定字段监督可以解除 EMA 潜目标的必要性，但不能自动解除输出对象数量、身份对应和复杂列表监督问题，也不能保证全局整局稠密注意力能放进 24 GB。

现有实现已经是字段 embedding 拼接再投影，并非每个字段都占 Trace/实体序列一个位置。真正需要压缩的是独立展开的属性、意图和单 owner 效果。若把所有对象直接放入 Trace，仍将与 ADR 0003“历史只有摘要”冲突；若预测固定字段，则与 ADR 0001“无实体重建、EMA 潜目标”冲突。用户正在重新打开这些选择，不应把新建议当已定案。

## 代码证据

- `src/autospire/encoding/tensors.py:59` 的 `LAYOUTS` 已按类型固定类别、数值字段。card 有 10 类别字段和 4 数值字段；player 有 1 类别和 9 数值字段。
- `src/autospire/encoding/tensors.py:435` 的 EntityEncoder 为语义身份、各字段建立 embedding，类型专属线性投影合成为统一维度；`:477`–`:497` 实际 concat 和投影。当前 `configs/train/muon-plus3.yaml:1` 配置 identity=32、category=16、number=16、dimension=64；因此 card 输入为 32+9×16+4×16=240 维，再投影到 64。这是实现事实，不是新架构宽度建议。
- `src/autospire/encoding/tensors.py:197` 的 Vocabulary 固定类别编号；`:271` 的 with_catalog 支持静态目录，`:293` 的 from_observations 冻结采样词表。编号应随 schema/catalog version 固定，不应每 minibatch 重新建立；未见类别现实现会拒绝，不能静默改成别的牌。
- `src/autospire/encoding/tensors.py:348` 已按 batch 最大实体数 padding；超 max_entities 明确报错；`:384` 验证字段集与 layout 一致。这是可变对象数 batching 的现成实现基础。
- `src/autospire/game/observation.py:297` 把 stats 展开为 attribute；`:462`–`:494` 区分 instance、keyword、preview，并保留 attribute_of owner 关系。不能把同名 instance damage 和 preview damage 覆盖成一个数。
- `src/autospire/game/observation.py:360`–`:374` power 有 kind、stack_type、power_type、amount，并且其 stats 还会再次生成 attribute；owner 聚合需递归处理，而不是只扫描一层属性。
- `src/autospire/game/observation.py:468`–`:479` 卡牌 enchantment 与 affliction 是两个可空具名字段，可直接对象内字段化；不能只保存 amount 而丢 effect kind。
- `src/autospire/game/observation.py:509` 敌人意图是列表，包含 kind、damage、hits；不可把多意图压成一个 total damage 并声称保留语义。
- `src/autospire/game/observation.py:524` 明确 ref 排序仅用于规范化，不是学习位置。现有 schema 只保证当前观察 ref 唯一和关系不悬空（`:39`），不承诺跨场景恒定槽位或 UUID 生命周期。
- `src/autospire/game/numbers.py:152` 的 SemanticNumberEmbedding 明确区分 exact packed values 与 learned magnitude representation，保留 under/overflow 的量级特征；`:175` 使用 KNOWN/UNKNOWN/NOT_APPLICABLE 状态。`DISCRETE_NUMBER_LIMITS` (`tensors.py:121`) 是常见桶范围，不是游戏/协议上界，不可拿 position=63 推断至多 64 张牌。

## 推荐记录与向量例子

离线 card 记录可包含：

```text
type=card; local_ref=<只用于引用映射>
kind_id; zone_id; card_type; rarity; target_type
cost_kind; cost/value/status; star_cost_kind; star_cost/value/status
upgrade; hand_position/value/status; 三个动态标志
attributes[(source_id, field_id, value, availability)]
keywords[(keyword_id, presence)]
enchantment(kind, amount, presence)
affliction(kind, amount, presence)
```

其中 owner 已内联，不必再占时间序列位置。有限稳定字段按固定 layout concat；可变 attribute/effect 子项保留完整结构化记录，由对象内带类型/字段/来源标识的编码与聚合转换成对象向量。对象内 learned 聚合是有损表示，不应宣传为静态可逆压缩；但其训练标签仍可保持原始固定字段/列表记录，不需要用该聚合向量当答案。

为所有已知 power/attribute 建立巨型稠密字段数组虽确定，但会把词表大小转移到每对象宽度和输出头，不能凭“一个 token”断言省算力。建议核心字段固定列，稀疏扩展列表保存在对象内部，批量时对子项另做 padding/mask。明确不存在、未知、不适用，不以 0 混同。

对象内聚合有顺序约束：无语义顺序的效果集合可以采用带类型绑定的集合聚合；orb position、意图顺序或有序列表必须保留 position。类型和数值必须先组合再聚合，不能独立求和后丢失配对。不得把 card bundle 的成员牌合并成不可寻址的数值，因为它们既有 member_of 关系也可能具有独立作用。

输出对象向量形式是 `project_type(concat(core_fields, encoded_owned_lists))`。不把完整组合枚举成单一巨型词表 ID。learned projection 不需要逆矩阵；若监督为类别 ID/数值，输出头直接学习这些标签即可。

## 固定槽位与 padding

推荐固定的是**字段 schema 和类型块顺序**，可变的是对象数；padding 只为 batching，mask 为 false 的位置不能当真实零对象或预测类别。全局每类 N 个槽位在缺少数据分布和硬上限时会浪费大量历史位置，也可能溢出。

如果后续为并行预测需要固定输出槽位，必须另设计 capacity、exists、birth/death 和槽位绑定；它不是输入 padding 顺带解决的事。对现存对象可以用当前可见对象引用查询其未来字段；新增对象需要额外生成位置/终止/数量机制。不能根据真实下一场景的 UUID 构造输入查询，或直接把真实下一场景对象数量暴露给模型预测端。训练时逐对象 teacher forcing 可按完整下一场景规范顺序进行 shifted 预测，仍一次 Transformer forward，但那已是顺序条件建模，不是行动后单个 hidden 直接并行预测整个 scene。

跨步身份：若当前 protocol 的 ref 在轨迹内稳定，可维护 episode-local ID 映射；未证实前只能当当前观察指针。不能对 UUID 学词表，不应使用整局未来数据给先出现对象提前编号。相同牌种的两张卡仍应保持两个实例；zone、hand index 与 identity 分开。对象排序最好语义类型块 + 明确身份/位置策略，不把任意 UUID 排序当稳定位置编码。

资源超限：先统计新 IR 的每类型数量/子项长度以及整条轨迹总位置数；宽度、子列表预算、batch bucket 均待测。超过资源限制应明确记录并拒绝/路由至更大 bucket，不截断实体、不用同一种 token 代表任意多个对象。地图仍沿用每 Act 首次可见输入、拓扑变化追加的约定。

## 固定字段监督的界限

它能够免除“为了稳定目标向量而 EMA”的理由，因为标签是 ID、数值和可用性状态，不随 embedding 更新。但当前对象信息包含稀疏列表和关系，不能只给核心数值加损失就宣称预测了整个场景。建议先列清预测范围、对象数/身份生成与列表结构，再确定损失；数值回归/分桶损失不是这里已决定的内容。

静态结构化 token 记录可以离线缓存；联合训练的 embedding、对象内聚合和 contextualized representations 仍需每步前向。固定标签不等于固定神经向量。固定字段记录可以保留当前观察 schema 的所有信息；一旦舍弃原字段、做量化、池化或低维投影，不能承诺无损或可逆。

本调查未做新内存/吞吐测量，不声称宽 token 或对象聚合足以让整局全局 attention 可训练。
