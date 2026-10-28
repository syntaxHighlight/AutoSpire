# 03: 贯通多选顺序语义

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 让原生选择、数据读取、监督与最终命令提交共享有证据的顺序分类，使无序集合化有可靠依据。

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [x] 逐类核对原生选择提供者及结果消费位置，记录已证实无序、有序和未知的证据；不从名称或示范排列推断。
- [x] 必要的公开语义字段和缓存身份明确版本化；未知和无法重建的旧数据保守保序，定向重建不覆盖旧产物。
- [x] 同一真实选择贯通观察读取、动作语义和原生提交验证；取消、空集、数量、重复对象和额外约束含义不变。
- [x] 分类依据不引入隐藏状态；命令稳定顺序使用原生数值 index，模型不学习无语义的引用字符串。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。


2026-10-28 完成：公开 prompt 增加 selection_order_schema / selection_order，贯通
CardSelection、ActionStructure v2、完整动作语义、原始与 derived v3 数据读取及最终命令。
旧观察／v1 结构保守 unknown；新派生身份写新路径，未覆盖旧数据。无序命令只按数值 index 排序。

原生 DLL 和消费链证据见[多选顺序语义契约](../../../docs/validation/selection-order-contract.md)
及其链接的原生文档。单选／空选无排列差异；Prepared／GamblingChip 的多项弃牌按序执行；
其他多项 unknown。尚未证明真实多项无序来源，因此没有将任何此类数据自动集合化。
模型集合布局、历史／Q 不变性及完整 Flow 集合验收由后续模型任务负责；本票提供公开语义来源。

验证：444 Python 回归通过、4 条件跳过；追加输入边界检查后 45 项相关定向通过；strict mypy
改动源码 5 文件、ruff、git diff --check 通过；原生引擎构建成功，Survivor / GamblingChip /
Purity 三条公开选择链路通过，含重复拒绝和真实逆序弃牌结果。不含正式训练或整局质量评估。

集成复验：合并当时 codex/mlx-integration 最新提交后，445 passed / 4 skipped；strict mypy、
ruff、git diff --check 通过，主仓库与原生子模块工作树干净。

2026-10-28 补充修复：finalized 数据入口的版本向量原先拒绝动作 v1，现仅为 v1→v2 增加
明确读取兼容；未来动作版本、其他输入版本和数据校验不放宽。真实旧 finalized 夹具确认
unknown 和逆序示范保留，旧 derived 文件回退不覆盖。冻结快照补入新增 selection_order 模块，
修复真实冻结子进程 ModuleNotFoundError。204 项相关回归、strict mypy、ruff、diff check 通过。
真实 7.65GB SQL 只读加载 4551 条成功来源；100 步样本含 6 次 unknown 选择，大小与 mtime
不变，未重建或写入用户数据。详见关联契约文档。
