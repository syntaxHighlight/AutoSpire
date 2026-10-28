# 多选顺序语义契约

2026-10-28；对应 [ticket03](../../.scratch/query-scene-interleaved-flow/issues/03-selection-order-contract.md)。

原生证据、DLL 身份、提供者／消费者分类及复现入口见
[原生选择契约](../../vendor/sts2-cli/docs/selection-order.md)。首版未发现可完整证明无序的真实多项消费者，因此没有开放真实多项无序训练标签。

公开 `card_select` prompt 添加 `selection_order_schema: autospire-selection-order-v1`
与 `selection_order: unordered | ordered | unknown`。原生有效上限不超过 1 的选择无排列差异；
已核实的 Prepared 和 GamblingChip 弃牌消费链按序执行；其他多项选择保持 unknown。
分类基于原生调用提供者和结果消费者；模型不读取 replay evidence、调用栈或私有随机状态。

`CardSelection`、`ActionStructure` 和 `CompleteAction.from_tokens` 保留同一分类。
只有显式 unordered 才允许忽略选中排列；有序和 unknown 完全保留提交与监督顺序。
无序命令以候选的原生数值 index 升序编码，既不按 ref 字符串排序，也不依赖候选输入数组次序。
输入的合法无序命令可以是任意排列，读取后按同一数值顺序规范化。取消／空集仍使用原生命令
`indices: ""`，不改变其与数量下限的关系，不接受重复对象或非法索引。

这份契约提供模型布局的公开依据。Flow 的每候选二分类状态、集合历史／Q 汇总、等价评估由
后续模型任务接入；不能以规范化后的有序位置编码冒充集合不变性。真实多项无序算法可用明确
协议 fixture 验证，并须与原生已开放的语义覆盖范围分开汇报。

动作结构身份升级为 `autospire-action-structure-v2`，旧 v1 结构可读取但分类一律为 unknown。
旧观察没有两个语义字段时也为 unknown；显式标记缺少一个字段、使用未知版本或无效值时拒绝读取。
现有场景数值数组和词表布局不变，语义保存在动作结构中，不为此增加场景字段或重做数组。
Derived 身份升级为 `autospire-training-derived-v3` / `autospire-training-inputs-v2-selection-order`，
新派生文件使用新路径；旧文件保留。无法从原始公开数据重建的语义保持 unknown，不利用诊断数据补标。

验证覆盖公开动作协议、动作结构序列化、完整动作语义，以及 SQL／binary／derived 数据读取。
原生测试只做有界选择协议验收，未启动正式训练或整局质量评估。

2026-10-28 验证结果：游戏协议、training/data、完整动作与动作历史／预处理回归共
444 passed / 4 skipped；追加显式 null 标记拒绝与候选重排检查后，相关 45 项定向测试通过。
改动源码的 strict mypy（5 文件）、ruff 和两层 `git diff --check` 通过。
原生 .NET 9 Rebuild 成功（17 个既有警告，无错误）；三个新增原生场景均通过。
原生完整游戏回归和正式模型训练未运行，符合本轮有界协议验证范围；这不表示整局质量验收完成。
合并当时 integration 最新提交后复验：445 passed / 4 skipped，strict mypy 与 ruff 继续通过。

2026-10-28 补充修复：原先 finalized SQL 读取入口仍会因版本向量中的动作 v1/v2 差异
拒绝数据，即使 payload reader 已支持旧结构。现仅明确允许 `actions` v1→v2；其余版本、
未来动作版本、索引指纹与 blob 校验保持原规则。新增 finalized SQL 回归实际存储 v1 数组，
验证 unknown 分类、逆序示范保留、SQL 逐字节不变，以及旧 derived 文件不被读取或覆盖。
冻结 worker 的源码清单同时补入 `game/selection_order.py`，避免新快照缺少该依赖。

验证：204 项兼容性、预处理、SQL／derived 与冻结运行时回归全部通过；3 个改动 Python
文件 strict mypy、ruff 和 diff check 通过。原生引擎／整局训练不涉及本修复。
真实目录 `replay-traces-merged-20261026` 只读加载成功来源 4551 条（沿用既有 6 条失败排除），
抽取来源 `071f5a8ad86f4d37` 的 100 步中 6 次选择均为 unknown。
真实 SQL 为 7655739392 字节，只读核实前后大小和 mtime 不变；未重建 SQL、索引或派生文件。
