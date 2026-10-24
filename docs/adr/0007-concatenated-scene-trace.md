# 场景摘要直接拼接，Trace 使用独立宽度

2026-10-24 更新：[ADR 0011](0011-scene-subject-tokens.md) 取代附件独立位置与回退、独立区块头及强制摘要等宽的相关条款。以下保留原决定的历史记录。

2026-10-20 更新：[ADR 0008](0008-complete-action-policy.md) 保留摘要直接拼接，取代独立地图 Trace 位置、逐子选择输入和旧格式兼容策略；采用完整动作历史与价值联合训练。

已接受，2026-10-18。按用户确认，Scene 保留 K 个 d 维摘要输出，按摘要索引顺序直接拼接成一个 D=K·d 维 Trace token，不增加摘要投影；每个真实决策场景只占一个历史位置。相较 K 个窄 token，这把场景内部摘要组织留给宽向量，同时缩短场景历史序列；代价是所有 Trace 位置的参数、计算和激活成本随宽度增加，不能推断其资源一定更省。

Scene 和 Trace 均使用 SwiGLU，FFN 中间宽度分别默认取 8d/3、8D/3 向上舍入到 8 的倍数，并可配置覆盖；Scene 的 Post-LayerNorm 和 Trace 的 Pre-RMSNorm 保留。地图继续参与当前 Scene，与对象动作分别通过无 bias Linear(d,D) 适配；固定动作符号及动作内位置 embedding 直接采用 D 维，指针查询投影回 d 维评分。不新增边界 token、类型 embedding 或场景生成损失，场景／地图注入及完整动作边界仍由执行流程和动作语法决定。

该决定取代 [ADR 0006](0006-unified-scene-transformer.md) 中 Scene ReLU／4d FFN 及旧宽度约定，保留统一 Scene、方向关系偏置和动作监督契约。模型及训练检查点升级 v5，拒绝旧权重和旧续训状态，不自动迁移。自主游戏用每局独立的 PolicySession 持有 KV cache，共享冻结模型，保留自主动作历史；失败决策回滚，中断局重新开局，缓存不进入检查点。正式规格见[模型架构](../model-architecture.md)；v4 及更早资源和质量测量不作为 v5 证据。
