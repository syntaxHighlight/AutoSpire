# Scene 关系输入与可替换的 attention 内核

2026-10-28：生产模型相关约定已由 [ADR 0016](0016-mlx-query-interleaved-flow.md) 取代或更新；本文保留历史决策依据。

已接受，2026-10-24。取代 ADR 0011 中“剩余主体关系使用可学习 attention bias”的决定。深层共享 Scene 会累加各层的 bias 梯度，当前 MPS Inductor 将其融合成超过 Metal constant buffer 限制的内核；剩余五类关系也都可在进入全局交互前表达，因此移除这条二次空间、跨层共享的可训练路径。

`choice_in` 指向唯一 context，模型侧不再编码；`candidate_for` 转为主体候选标记。`offered_by` 和 `member_of` 在附件聚合后，把卡牌实例内容与数量聚合进 choice/reward/bundle；源卡不是候选且无独立合法引用时不再占全局位置。所有合法引用按完整动作空间保留，不读取示范标签。地图节点编码有向出边目标的完整行列集合及出边数量，所有目标节点的公开内容仍作为主体输入；不截断邻居、不使用 ref 或输入顺序作为学习特征。原始观察、关系和数组缓存不修改。

全局仍为非因果 Full Attention，只保留布尔 padding。提供 PyTorch SDPA 基线和 TileLang Metal 分块 attention 前后向，后者通过在线 softmax 与概率重算避免保存完整注意力矩阵。后端由 `runtime.scene_attention` 选择，属于执行选项；`auto` 的选择以本机对照为依据，不宣称所有形状均加速。BF16 输入、FP32 累加与 padding 梯度隔离须验证；融合顺序变化不要求逐位一致。

参数结构升级为 `scene-trace-v10`，训练检查点升级为 `scene-trace-training-v8`，不自动迁移旧权重或优化器状态。内核切换不改变模型参数结构，可在相同新模型权重下对照。
