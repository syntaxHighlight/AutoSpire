# Protobuf 传输

## 当前 Python 引擎协议

Python 的 `EngineSession` 固定通过 `--protobuf --public-decisions` 启动 C#。stdin 命令仍为 `google.protobuf.Struct`；stdout 每帧为 `PublicReply`。两向均使用「无符号 varint32 字节长度 + 消息体」，单帧消息体上限 64 MiB。stderr 独立输出命令计时和诊断。Python 不探测或自动退回旧回复格式。[会话](../../src/autospire/engine/session.py) · [领域消息](../../vendor/sts2-cli/src/Sts2Headless/Protocol/public_decision.proto) · [消费端](../../src/autospire/typed_publication.py)

`PublicReply.body` 区分 `control`、`decision`、`advance` 和 `action_advance`。ready、catalog、preflight、命令错误及清理回执属于控制面，封装现行 Struct；决策、合法域、场景和有序执行证据使用命名领域消息。`action_advance` 分别保留显式动作的可信后继及自动推进结果或失败；续行步骤在提交前完成领域转换，后续失败仍返回已经确认的前缀。[发布器](../../vendor/sts2-cli/src/Sts2Headless/Runtime/PublicDecisionPublisher.cs) · [续行](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireAutomaticAdvance.cs)

已执行动作的 `entity_continuity` 绑定 `from_revision` 和 `to_revision`。普通动作和合并推进的显式动作后继在 `PublicDecision` 携带该回执，自动步骤在外层 `DecisionStep` 携带。`hand`、`play`、`enemies` 各自用零基区块行号给出稀疏一对一对应，`removed_enemies` 只记录前态中已证实离场的敌人。缺失的行证据保留未知；只读同修订查阅只返回决策事实。消费端验证修订、行范围和对应唯一性。 [连续性边界](reference.md#2-组装共享和实例) · [消费端](../../src/autospire/publication.py)

`optional` 标量区分缺席和已知零、假、空串；命名消息中的 `null_fields`、`empty_fields` 使用该消息的字段号，分别表达显式 null 和已知空集合。消费端拒绝冲突、重复或未知标记。精确十进制保留文本形式，不能先转为 double。语义层的四种值状态、数组顺序、发布及目录身份保持现行契约。GRPO 当轮使用有界内存轨迹，诊断规范记录按需生成。[字段规则](reference.md) · [训练与恢复](../../docs/engine.md#整局-grpo-训练)

静态地图以校验过的 `layout_id` 随 `InstalledMap` 安装，之后发送身份及本修订的 current/visited/quest 索引。卡牌根据内容 ID 分成牌组和当步两块，共享静态定义。升级预览在权威卡牌列中，展示面引用本修订行号。活动和留场敌体、水晶球、力量、药水、召唤物、遗物、球、奖励、场景选项、选择候选及卡包成员也使用具名列块。非控制回复携带 `public_column_epoch`，宿主按换代和内容身份接收引用，快照可继续持有已借用的数值缓冲。诊断按需恢复展示结构。 [当前实施记录](../../reports/online-training-performance-20261126.md)

Python 跨进程回归使用真实引擎，比较诊断 JSON 与现行二进制回执在消费者中的观察、合法动作和执行证据。 [定向回归](../../tests/autospire/test_public_noncombat_native.py)

## 战斗动作域与生成

普通可操作战斗和已知手牌、网格选牌直接嵌入 `CombatActionIr`，不再以 base64 包在 Struct。C# 从同一次原生合法性查询写入动作、来源和目标三列；端点按本修订公开索引解析，`-1` 表示省略。选牌引用权威卡牌行，候选序列位置对应原生提交索引。其他阶段使用领域合法动作消息。选择顺序、取消、空提交、修订绑定及原生回执继续使用现行校验。Python 正常入口不再提供 `--combat-action-ir`、`--card-parameter-columns` 或相应训练开关。[动作消息](../../vendor/sts2-cli/src/Sts2Headless/Protocol/combat_action.proto) · [动作消费](../../src/autospire/combat_action_ir.py)

从仓库根目录使用 protoc 3.21.12 和 protoc-gen-py 0.7.0 同步生成 C# 和 Python 类型。两者须在 PATH；将 `autospire_protobuf_include` 设为匹配 Protobuf 发行包的标准 include 根目录，其中须有 `google/protobuf/struct.proto`。只添加本项目协议目录不足以解析 WKT 导入，无需 Buf CLI。

```sh
protocol=vendor/sts2-cli/src/Sts2Headless/Protocol
protoc -I "$protocol" -I "$autospire_protobuf_include" \
  --csharp_out="$protocol" --py_out=init_files=false:src/autospire \
  "$protocol/combat_action.proto" "$protocol/public_decision.proto"
```

独立纯准备实验使用 `preparation.proto`，由不加载游戏的 `Preparation.Checks` 探针消费。 [实验结果](../../reports/model-input-pipeline-20261124.md)

## Python 生产数值列

C# 发布的类型化列承载公开实体事实，Python 为当前词表组装模型字段。静态目录和不可变列块首次随内容 ID 发布，变化只重发受影响的块。Python 在接收边界校验内容、类型、布局和引用。在线输入、已结算轨迹和训练计划借用只读缓冲。诊断观察按需从同一份公开事实还原。决策、关系端点、合法域和执行回执各自沿用其语义身份。 [性能契约](../online-training-performance-20261126.md#b2-c-全量公开实体数值列)

配方传输已接通独立会话和实机策略实验。安装词表后，配方专用回复给出嵌入索引、可选系数、行偏移、关系、合法路由及结算前缀。复用只绑定上一条已确认修订，按行和静态地图关系借用只读缓冲。正式 GRPO 切换按配方规格的端到端验收执行。 [配方规格](../typed-decision-embedding-20261129.md) · [Python 会话](../../src/autospire/engine/session.py)

显式采集在原生进程写 `*.public.pb`。Python 伴随记录保存动作、行为概率、修订及封存证明。原生封存以字节数、帧数和摘要绑定同一局的有序前缀，宿主同时核对最后提交修订。冷读从原生帧重建公开观察和执行证据。纯配方会话亦可显式写独立公开归档。 [原生归档](../../vendor/sts2-cli/src/Sts2Headless/Runtime/NativePublicArchive.cs) · [冷读](../../src/autospire/rollouts/archive.py)

## 独立诊断通道

Python 原生集成测试通过显式 `legacy_diagnostic` 请求 `--protobuf` 的 Struct 对照，两向均为 Struct 分帧。C# 另提供 UTF-8 调试入口。Struct 的标准 Value 保留 null、数字、布尔、字符串、列表和对象，缺席由键存在性表示。 [C# Struct 编码](../../vendor/sts2-cli/src/Sts2Headless/Runtime/ProtobufStructWriter.cs) · [原生对照测试](../../tests/autospire/test_public_noncombat_native.py)

## 语义设计参考

下文保留领域值状态和差分的设计映射；它不是当前生成代码的逐字段定义。当前线格式以上述 `.proto` 为准，不能从候选示例推断必需字段。[语义规格](schema.md)

## 映射

| 语义字段 | 候选表示 |
|---|---|
| 场景、完整动作、合法规则及执行回执 | 按语义分支定义 `oneof`，每个分支用命名 message。回执 `interrupted` 下保留结构化 `reason.code`，以 `unsupported_decision` 区分已识别但未能完整发布的选择。 |
| `Value<T>` | 每种所需值类型用 `oneof` 表达 `known`、`unknown`、`not_applicable`、`not_provided`。发布器缺席显式写 `not_provided`。必需状态未设或收到无法解读的分支时，按结构错误处理。 |
| 空与无对象 | `known` 选中含 `repeated` 的列表 message 时，空列表仍为已知空。允许 `Known(null)` 的字段用空标记表达已知无值。`use` 的隐式目标也用独立空标记，与漏传目标区分。 |
| 待决选择 | `submit` 为含 `repeated` 实例键的 message，`cancel` 为独立空标记。选中 `submit` 但无键，表示明确空提交。分支未设表示动作缺少回答。模型内部 `list_end` 和规范 token 序列从合法域派生。 |
| 精确数值和数据 | `Int` 用 `sint32`，`Count` 用 `uint64` 并检查语义安全整数上限。`ExactNumber` 用 `oneof` 区分整数与十进制文本，验证 CLR Decimal 的可表示范围。标量以 `optional` 追踪 `0`、`false` 和空串等明示默认值。`ContentId` 可用 32 字节 `bytes`。 |
| 观测差分 | 表更新用 `oneof` 区分 `edit` 与 `replace`，行编辑用 `oneof` 区分 `patch` 与 `remove`。字段缺席表示差分未声明其变化，`optional` 或外层 message 保留显式零和空值。`replace` 的 `known` 空表使用选中的列表 message 表达。预测掩码属于标签元数据。 [差分草案](model-change-draft.md) |

下面两个示例共享列表结构，各自保留不同的空值语义。`repeated` 字段自身没有存在性，外层 `oneof` 提供这个区分。 [字段存在性](https://protobuf.dev/programming-guides/field_presence/) · [proto3 语言指南](https://protobuf.dev/programming-guides/proto3/)

```proto
message Marker {}
message CardKeys { repeated string keys = 1; }

message CardKeysValue {
  oneof state {
    CardKeys known = 1;
    Marker unknown = 2;
    Marker not_applicable = 3;
    Marker not_provided = 4;
  }
}

message PendingAnswer {
  oneof response {
    CardKeys submit = 1;
    Marker cancel = 2;
  }
}
```

`publication_id` 随决策快照和 GRPO 采集计划传递，并参与模型侧动作编码绑定。它标识已知发布能力，`catalog_id` 标识静态目录。使用现有 v4 发布器做源对照时，能证明字段未被发布则记 `not_provided`，能证明游戏侧信息未公开则记 `unknown`。缺失的合法分支不能用空动作域补齐。线格式解析成功后，仍须校验发布器、身份、必需字段、合法域与候选引用。 [字段规则](reference.md) · [合法前缀](action-encoding.md)

`ContentId` 按语义规格对规范 `{kind, value}` 计算 SHA-256，先规范化子块引用。解码后要能恢复同一规范表示。Protobuf 的 deterministic 序列化也允许不同字节表示。发布身份、共享块去重与跨语言语义相等均基于同一规范规则。 [共享块身份](reference.md#2-组装共享和实例) · [Protobuf 序列化与规范化](https://protobuf.dev/programming-guides/serialization-not-canonical/)

## 采集读写与验收

领域消息候选沿用在线 varint32 分帧。逐局核验继续检查初始观察、逐修订动作与真实转移、完整组和原生终局。测量实际编码、读入和语义构造的耗时，以及有效消息字节数和峰值内存。[多消息分帧](https://protobuf.dev/programming-guides/techniques/) · [C# 长度前缀写入](https://protobuf.dev/reference/csharp/api-docs/class/google/protobuf/message-extensions.html)

C# 和 Python 从同一 `.proto` 生成类型，固定工具和运行库版本。用同一批小样例比较解码语义、规范内容身份、合法域和差分结果。 [原生配方会话测试](../../tests/autospire/test_native_recipe_session.py)

- 正例包含 `0`、`false`、已知空集合、已知无对象、四种值状态、空提交和独立取消。覆盖 Int32 边界、`Count` 上限、精确十进制。
- 校验同一资料块内联或引用时身份相同，差分缺席、显式设空或改为 `not_provided` 各自产生规定结果。
- 反例包含必需分支缺席、数值越界、帧截断、发布器身份不符和未知合法动作分支。另检查已知无法发布选择的中断原因、执行结果不明和真实终局分别保真。
- 使用同一份小型在线样本对照 `Struct` 与候选领域消息，报告字节量、编码和解码耗时、峰值内存及整轮吞吐。
