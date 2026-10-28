# 04: 跑通普通决策的 MLX 学习与生成

关联：[设计规格](../spec.md)；首版任务关联[既有总任务](01-replace-policy-architecture.md)，后续评估以规格的阶段顺序为准。

**What to build:** 用一个真实普通决策贯通浅实体编码、query 场景摘要、GDN、Flow、BC 更新和合法完整动作生成，形成首条 MLX 可验证路径。

**Blocked by:** 02 — 拆开模型计算与训练编排

**Status:** ready-for-agent

- [x] 通过现有编排入口完成真实样本的损失、反向和优化器更新，并由 PolicySession 生成合法完整动作；不以入口启动或随机冒烟代替。
- [x] 保留主体字段、附件归属、公开关系和可寻址实体；采用规格中的 query 摘要与 Flow 起始规模。
- [x] 固定 MLX 版本，核对目标硬件原生 GDN 前后向支持的头数和维度，记录实际容量、参数、缩放、门、精度及内存；核对独立递归参考的输出和梯度。
- [x] GDN 不加显式历史位置编码，保留类型和公开时间语义及短因果卷积；Flow 去噪时间条件保留。
- [x] 双向 self/cross 统一使用 MLX 原生 SDPA 接口，验证独立 Q/K 长度、空段、padding 输出与梯度、BF16；无跨框架自动微分图。
- [x] 多轮 Flow 只编码一次当前场景，不把带噪配置提交引擎；MLX 模型使用新身份，不能静默载入旧权重。

## Comments

2026-10-28：用户已确认拆分并要求发布。尚未实施；ready-for-agent 不表示依赖已解除。仅发布任务，不启动实现或正式训练。


2026-10-28 完成票 04 的普通决策纵向链路：

- 模型职责位于 `policy/mlx_{attention,scene,gdn,flow,model,session}.py`；默认实体宽 192、4 个 query、2 个独立 query block、Trace 宽 768/1 层/4 次共享循环、Flow 宽 192/2 层。实体字段使用集成分支的 `encoding.mlx_fields`，原始公开观察直接进入纯 MLX 图；附件按 SceneRecord 归属树自底向上以类型 MLP、数量和存在信息聚合；只有主体进入 query 与动作对象表。candidate 标记、offer/bundle 内容及地图完整出边按 ADR 0012 处理，忽略无区分力的 owned_by/choice_in；实体引用只用于寻址，15 个区块状态固定顺序投影进 context。
- 现有 `training.imitation_learning.update` 按明确模型类型过渡分派到 MLX BC 微分函数，没有新增训练器或用户后端开关。真实 `characters.json` 的 Silent 观察和原示范完整动作完成损失、反向、AdamW 更新，Scene/GDN/Flow 参数均变化；`policy.mlx_session.PolicySession` 生成通过原 ActionSpace 校验的完整动作，随后提交 Scene/Action 两个事件。内部多轮 Flow 复用一次生成的 DecisionFeatures。
- 固定 MLX 0.32.4，目标 Apple M4 Pro (`applegpu_g16s`, 24 GiB)。GDN 仅使用受支持的 Metal Hk=Hv=16、Dk=Dv=128 形状，拒绝 CPU 或低维隐式回退。q/k 做 L2 归一化，q 再除 sqrt(128)；gamma=exp(-exp(log_decay)*softplus(projected_decay+bias)) 为线性衰减，beta=sigmoid(projected_beta)，逐头 RMSNorm 和 SiLU 输出门。FP32 递归记忆每共享循环为 16×128×128=262144 个标量（1 MiB），四循环独立状态共 4 MiB；卷积 kernel=4，四循环缓存另占 9216 bytes。没有显式历史位置编码。
- 原生 GDN 的输出、最终状态及 q/k/v/gamma/beta 五类梯度与独立递归参考对齐；统一 SDPA 的 Q=3/K=4、空段、padding 输出与梯度及 FP32/BF16 通过。模型权重 roundtrip 保持 endpoint 分数，新身份 `query-scene-interleaved-flow-mlx-v1` 明确拒绝旧身份。实体重排分数等价、公开 HP 可用性变化可见；嵌套 attribute→power→player 的变更只改变对应主体表示，附件不出现在动作引用表，移除 owned_by 不改变输出。独立进程验证原始模型/session 导入不加载 Torch。
- 默认尺寸的有界实测：72 原始实体、30 主体，19,369,232 物理参数（Scene 2,930,992；Trace 12,613,024；Flow 1,296,960；其余输入/完整动作适配 2,528,256）。FP32、AdamW learning_rate=1e-3 且 bias_correction=True，该进程首次 BC 更新 0.07397 秒，loss=0.7598073，grad_norm=4.377512；随后完整动作生成 0.02151 秒并通过合法命令校验。初始 Metal active=77,605,976 bytes，本次更新及随后生成的峰值=567,623,412 bytes（约 541.3 MiB）。这是单真实决策首次模型更新，系统着色器缓存可能已由此前数值测试预热；不是 warmed 稳态吞吐或长轨迹证据。
- 验证：MLX/字段与既有 imitation 更新、价值/优势、Flow 验证进度定向回归共 65 passed、3 deselected；集成 `06fb468` 且修正附件主体布局后核心 MLX/字段再次 9 passed。改动源及新增测试共 13 个文件 strict mypy、ruff、diff 检查通过。测试使用共享现有环境且 PYTHONPATH=本工作树/src，Metal 测试在升级执行权限下运行。
- 后续边界明确：本票 BC 仅接受每轨迹一个原始真实决策、FP32、value_loss_weight=0；完整轨迹/Prepared/Array 缓存、批量与事务会话、特殊/集合动作、Q/V/IQL、完整恢复和最终旧 Torch 路径清理由 05–11 实施。保存的是模型权重而非可恢复优化器检查点。不把普通 mx.checkpoint 分块宣称为已解决 M4 原生 VJP 反向内存；研究记录显示最小原生内核约 1 MiB/事件缓存，长轨迹需票 05 实测。完整首阶段仍未完成，未启动正式训练。
