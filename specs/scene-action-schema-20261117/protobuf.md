# Protobuf 传输候选

先定稿公开观察、完整动作与执行结果的语义，再用一份 `proto3` 定义生成 C# 和 Swift 类型。此页提出二进制映射和验收办法。`.proto`、生成代码和采集性能尚未验证。 [语义规格](schema.md) · [Protobuf C# 指南](https://protobuf.dev/getting-started/csharptutorial/) · [SwiftProtobuf API](https://github.com/apple/swift-protobuf/blob/main/Documentation/API.md)

## 映射

| 语义字段 | 候选表示 |
|---|---|
| 场景、完整动作、合法规则及执行回执 | 按语义分支定义 `oneof`，每个分支用命名 message。回执 `interrupted` 下保留结构化 `reason.code`，以 `unsupported_decision` 区分已识别但未能完整发布的选择。 |
| `Value<T>` | 每种所需值类型用 `oneof` 表达 `known`、`unknown`、`not_applicable`、`not_provided`。发布器缺席显式写 `not_provided`。必需状态未设或收到无法解读的分支时，按结构错误处理。 |
| 空与无对象 | `known` 选中含 `repeated` 的列表 message 时，空列表仍为已知空。允许 `Known(null)` 的字段用空标记表达已知无值。`use` 的隐式目标也用独立空标记，与漏传目标区分。 |
| 待决选择 | `submit` 为含 `repeated` 实例键的 message，`cancel` 为独立空标记。选中 `submit` 但无键，表示明确空提交。分支未设表示动作缺少回答。模型内部 `list_end` 和规范 token 序列从合法域派生。 |
| 精确数值和数据 | `Int` 用 `sint32`，`Count` 用 `uint64` 并检查语义安全整数上限。`ExactNumber` 用 `oneof` 区分整数与十进制文本，验证 CLR Decimal 的可表示范围。标量以 `optional` 追踪 `0`、`false` 和空串等明示默认值。`ContentId` 可用 32 字节 `bytes`，公开裁剪的 `rgba8` 可用原始 `bytes`，按 `width × height × 4` 校验。 |
| 差分字段 | 缺席维持原值。外层使用带存在性的 message 或 `optional`，显式修改用对应状态或 `set`、`edit` 分支。可设置为空的列表以 message 保留存在性，例如 `OrderedEdit.order` 的缺席与空列表各自保真。按语义差分规则应用。 |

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

`ContentId` 按语义规格对规范 `{kind, value}` 计算 SHA-256，先规范化子块引用。解码后要能恢复同一规范表示，例如从 `bytes` 恢复规范 base64。Protobuf 的 deterministic 序列化也允许不同字节表示。发布身份、共享块去重与跨语言语义相等均基于同一规范规则。 [共享块身份](reference.md#2-组装共享和实例) · [Protobuf 序列化与规范化](https://protobuf.dev/programming-guides/serialization-not-canonical/)

## 采集读写与验收

在线 C# 和 Swift 可交换二进制快照、动作与回执。落盘由同一采集器在每局先写初始观察，再按 revision 写真实转移，每条记录使用一个带 varint 长度的帧。读取端顺序解码，按需解析共享块。共享目录和大块可独立存放并在包头引用。包可按整局分片，进程中断时保留诊断。只有终局与连续性核验通过的局才进入训练索引。发布索引复用写入时记录的元数据，避免整批重新解码或编码。记录分帧和分包的大小交给定向测量。 [多消息分帧](https://protobuf.dev/programming-guides/techniques/) · [C# 长度前缀写入](https://protobuf.dev/reference/csharp/api-docs/class/google/protobuf/message-extensions.html)

C# 和 Swift 从同一 `.proto` 生成类型，固定工具和运行库版本。双向读写同一批小样例，比较解码语义、规范内容身份、合法域和差分结果。 [C# 生成代码](https://protobuf.dev/reference/csharp/csharp-generated/) · [Swift Protobuf 插件](https://github.com/apple/swift-protobuf/blob/main/Documentation/PLUGIN.md)

- 正例包含 `0`、`false`、已知空集合、已知无对象、四种值状态、空提交和独立取消。覆盖 Int32 边界、`Count` 上限、精确十进制与 RGBA 字节。
- 校验同一资料块内联或引用时身份相同，差分缺席、显式设空或改为 `not_provided` 各自产生规定结果。
- 反例包含必需分支缺席、数值越界、帧截断、发布器身份不符和未知合法动作分支。另检查已知无法发布选择的中断原因、执行结果不明和真实终局分别保真。
- 使用同一份小型在线样本报告字节量、编码和解码耗时及峰值内存，再决定是否将 Protobuf 作为采集格式及如何分包。
