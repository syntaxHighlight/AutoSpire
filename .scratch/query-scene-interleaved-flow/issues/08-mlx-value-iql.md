# 08: 贯通 MC 价值预热与 IQL 更新

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 同一 MLX 在线主干支持 MC 价值预热和 IQL 联合更新，让行为、动作前 V、完整动作双 Q 与目标 EMA 共用正确的历史语义。

**Blocked by:** 07 — 贯通无序集合动作

**Status:** ready-for-agent

- [x] 完成冻结主干 MC 预热和解冻 IQL 的真实更新；每个共享参数每步只更新一次，不复制在线 Scene/Trace。
- [x] V 读取 Scene 位置，Q 使用该位置与当前完整动作；有序/无序 Q 编码遵循同一动作语义，集合重排等价。
- [x] 目标 Q 的 EMA 包含实际特征路径与动作编码；目标停止梯度、不借用在线学习缓存，仅在成功更新后推进。
- [x] 认证转移、真实终局、未知后继、奖励、expectile、优势停止梯度和末尾动作监督符合既有数值契约。
- [x] 微批损失分母和梯度等价；有限性、共享参数更新及目标更新有可复现证据，不改变奖励或数据筛选。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。


2026-10-28 完成有界实施与验收：

- `FlowIQLModel` 只持有一个在线 `MLXPolicy`，一次 `trajectory_features` 的 Scene 位置同时供 Flow、动作前 V 与独立双 Q 读取。Q 另外读取该决策当前完整动作；最后动作没有后继仍可计算及监督 Q。当前动作改变不会改变当前 V；历史动作改变可影响后继 V。ordered/unknown 保序，unordered 重排等价，水晶保留工具／坐标；历史与 Q 都复用 `ActionLayout.semantics` 和 `action_features_batch`，没有第二份多选分类。
- 将原 `policy.iql` 的数学契约迁移至 MLX：MC 按每个完整轨迹有效决策数归约，再按轨迹等权；IQL 保留实际奖励、gamma、tau expectile、停止梯度的后继 V／目标 min-Q／优势权重及 log 空间夹断。未知后继和非认证转移损失为零、行为权重为一，未知 NaN 占位在算术前屏蔽，不能因缺失尾部伪造死亡。
- MC 冻结 Scene、Trace、历史动作与 Flow，仅更新 V、当前动作 Q 投影和双 Q；joint 全部解冻。真实原生协议 fixture 的 BC→MC→IQL 各完成一次实际 Metal 更新：2 决策闭合证书加 1 个未知尾部，BC/联合行为计数=3，MC 轨迹分母=1，联合 TD 分母=2，未知尾部单位权重计数=1。PerParameterAdamW 全局步=3；共享主干、历史动作、Flow、V、Q 的各自有效参数更新计数均=2，冻结步骤既不衰减也不推进偏差修正。另完成一次统一 Muon/AdamW 工厂的实际 joint 更新，两类优化器各推进一次。
- 目标 EMA 只保留完整 Q 路径：query Scene、Scene/Action 输入投影、事件类型、完整历史动作编码、GDN Trace、当前 Q 动作投影和双 Q；删除目标 Flow/V。目标单独编码公开历史，不借用在线学习特征或缓存，输出停止梯度。全部目标参数的已知 EMA 数值、未成功步骤不推进、非有限来源不部分写入均有测试；保留公开目标参数和 rate/update_count 元数据接口供 09 持久化。
- BC 和 IQL 共用事务更新边界：先计算、同步并检查候选权重与优化器状态，成功后提交参数／EMA，再推进训练 key 与权重版本；求值失败或非有限候选恢复模型、优化器和 EMA。BF16 实测发现裁剪／原生优化器标量运算可将叶子提升为 FP32，提交时显式维持原参数 dtype；BF16 joint 的 Flow/Q/V 损失有限，目标精度保持 BF16。
- 微批拆分保持完整动作 Flow 分母、MC 轨迹质量和 IQL 有效转移分母；手算目标／梯度和实际模型 SGD 更新与未拆分结果在数值容差内一致。实际阶段路径使用 PerParameterAdamW；不用 Adam 首步接近零梯度的符号放大来判断梯度等价。有限损失、梯度、梯度范数、诊断、候选权重和优化器状态均在提交前检查。
- 合入 integration `0d1bbdb` 后，普通／有序／无序／水晶动作、PolicySession、packed/增量历史、优化器、参数统计及新增 IQL 定向集合合计 83 passed；改动的 6 个源码与 3 个测试 strict mypy、Ruff 和 diff check 通过。MLX 0.32.4／Metal；有界更新采用小型 query/Flow/Trace 外部宽度，原生 GDN 仍使用 16×128。没有运行正式训练、整局胜率、GDN-2 或 MFA。
- 本票验证范围为真实公开协议 fixture 和认证边界 fixture，不声称已经用全部 4551 条存档训练或验收生产尺寸的长历史资源极值。生产形状／真实长轨迹资源由 10 验收；统一训练编排、保存恢复和去除其余旧 Torch 导入由 09/11 集成。未修改奖励、数据资格筛选、SQL、旧 sidecar 或原始回放。

- 继续合入 `416cb32` 的纯数据／回报依赖清理后，在 fresh 进程使用 import hook 禁止任何 Torch 导入，直接读取真实 Silent 协议 fixture（不导入旧神经测试 helper），16 宽配置实际 BC→MC→joint 各更新一次，`torch_loaded=false`、权重版本与优化器步数均=3。BC Flow=0.81357765；MC Q=1.77453184、V=0.99756753、共享梯度范数=0；joint Flow=0.74154842、Q=0.88010240、V=0.00019418、共享梯度范数=0.77665395。证书为显式边界 fixture，不能解释为对该公开帧的真实游戏回报采集。
