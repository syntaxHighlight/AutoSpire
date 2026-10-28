# 07: 贯通无序集合动作

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 对已证实无序的多选使用候选二分类 Flow，在统一动作链路中学习和生成集合，并报告实际集合表现。

**Blocked by:** 06 — 覆盖有序多选与水晶动作

**Status:** ready-for-agent

- [x] 支持多轮增选、撤选和交换，取消与空集按协议区分；不退化为一次静态独立排序。
- [x] 候选重排并同步重排噪声后，终点分数、损失及历史集合表示等价；有序与未知路径保持保序。
- [x] 数量和额外约束通过统一合法命令构造执行；稳定序列化和平局按原生数值 index，内部噪声不直接提交。
- [x] 集合 exact match、precision/recall/F1 有效计数、数量误差和 fallback 接入原监控；区分 endpoint 与实际生成，无样本不伪造零。
- [x] 真实样本完成 BC 更新与合法提交；候选 padding 不参与监督，按有效候选归约且不由示范选中数改变噪声范围；报告大集合资源成本。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。

2026-10-28 完成有界实施与验收：

- 仅公开显式 `unordered` 使用候选二分类 Flow；ordered/unknown 保持位置槽和顺序监督。每个真实候选都具有选中/未选中状态，没有选中先后位置、finish 或排列 PAD。训练噪声覆盖全部候选，损失按有效候选归约；取消模式仅在 minimum>0 且 cancelable 时独立，minimum=0 的原生空集与取消没有不同 wire 命令，保持同一 submit 含义。
- 自注意力读取整个带噪集合；32 次有界生成的实际状态检查覆盖增选、撤选及同轮交换。候选与噪声同步重排后，终点、BC 损失及历史动作向量等价。公开 `ActionLayout.semantics` / `MLXPolicy.action_features[_batch]` 统一验证及编码动作，历史 Action 和后续 Q 复用此入口；selection 历史入口必须显式传 layout，避免误回退 unknown。完整动作组件、对象及输出投影 packed 组批，轨迹和批量 commit 已接入。
- `exact_set_cardinality` 按选中/未选中分数差与合法数量范围精确比较，仅构造获胜完整命令并经 `ActionStructure` 再验证。稳定平局及序列化按原生数值 index；取消、空集、上下限、唯一性和缺失对象均走相同 grammar。现有协议只表达数量、唯一性及取消约束；没有声称 top-k 能解决未来任意额外约束。投影失败抛错，没有修复/fallback 分支；decoded 的 fallback_count=0 表示该路径没有发生 fallback，不是非法二分类 argmax 的修正次数。
- BC 使用 `flow_endpoint_logits_batch` 按槽/类别/对象形状及 padded work 预算组批 MLX 原生 SDPA；不裁候选。候选/槽/key padding 被 mask，裁回真实状态后监督；额外 padding 的标量损失及全部参数梯度与无 padding 一致。
- 既有 BC update 的标量返回增加实际 endpoint 集合指标；`training.mlx_learning.evaluate_bc` 为既有开发集工作流提供有界实际 CTMC 解码与独立 decoded 集合指标，不新增 CLI。exact match、precision/recall/F1、各自有效分母、数量绝对误差和 decoded fallback/精确投影执行计数分别报告。空预测导致未定义 precision 时仅计数为 0、没有率；无集合样本或无解码时省略率，BC update 不伪造实际生成结果。10 的工作流集成复用此 helper。
- 实际原生 Survivor 单选以16宽小配置完成一次 AdamW BC：loss=0.6355194449、grad_norm=0.6121112704；更新后 PolicySession 采样 `indices=2`，`EngineClient.submit` 成功返回 combat_play，1 个完整决策历史。保留 35,041-byte 公开夹具 `tests/fixtures/protocol/unordered-single-selection.json`，包含来源与 DLL 身份、不含 replay evidence。当前原生只确认 max_select<=1 的无序；所有多项无序测试均为明确协议能力 fixture，不能当作真实多项消费者证明。未修改真实 SQL、旧 sidecar 或原始回放。
- 主仓库旧 Debug DLL 缺少顺序 metadata，已用已有 .NET9 安装及本地 framework packs 重新构建（无下载、无源码改动）：17 既有警告、0 错误，DLL SHA256=`4470c4e282e2ca8cbf232a28586e66bda56fdd5e3a43abda0f5f8ca35f7fb17f`。
- MLX0.32.4 / Apple M4 Pro、原生 GDN16×128、默认 query192/Trace768 四次共享循环/Flow192 两层八头十六轮，2 决策、3 Trace 位置，预热一次后各测一次完整 AdamW BC：128 候选 0.2085s、峰值491.54MiB、推理0.0924s；512 候选0.5603s、530.18MiB、推理0.3166s，均生成合法2项。包含候选属性附件与公开候选关系。此为有界大候选成本，单次测量不代表持续吞吐、长轨迹或正式训练质量；集合状态规模随全部候选增长，不能宣称一定比有序少量槽便宜。
- 定向测试覆盖集合、ordered/unknown、水晶、普通动作、packed/增量历史、原生 GDN、字段及命令协议，合并 integration `1335776` 后56 passed。改动的6个源码和2个测试 strict mypy、Ruff、diff check 通过。未运行正式训练、整局胜率或 GDN-2/MFA 评估。
