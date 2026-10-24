# 所属对象属性、水晶球与连续计算布局

2026-10-24 更新：[ADR 0011](0011-scene-subject-tokens.md) 取代附件独立位置与回退、独立区块头及强制摘要等宽的相关条款。以下保留原决定的历史记录。

已接受，2026-10-23。范围与验收以[模型输入与计算路径规格](../../.scratch/model-input-compute/spec.md)为准；本决定更新 ADR 0006 的全属性全局 token、ADR 0008 的普通动作调度及 ADR 0009 的训练矩形布局。

普通 Scene 仍使用统一双向 Transformer。可折叠 attribute 保留精确原始数组，在学习层按直接 owner 批量编码、聚合；Power、Intent、CardEffect 保持独立。完整合法动作引用及非归属跨边要求的 attribute 保留可寻址位置，布局不读取示范标签。对象实例不按牌名合并。`owner_slots` 为 1 时融合主体与属性，为 2 时增加所属对象的属性摘要位置；无属性不增加槽位。主体位置用于动作指针。`field_dimension=0` 派生为 Scene 宽度，局部宽度与输出宽度分别配置。资源预算按交互布局而非原始实体数计算。

水晶分支于 2026-10-23 按用户确认更新为“卷积输出通道各自整张棋盘展平，进入共享 Scene Transformer”，取代此前“两层卷积后全局汇总并跳过 Scene attention”的选择。精确水晶球上下文从 Small 读取每格公开字段，包含已揭格；执行器为同格 Small／Big 共用公开 stats，不再比较重复字段，Big 只提供合法动作与坐标映射。

当前原生水晶棋盘固定为 11×11，`policy.crystal.BOARD_SIZE` 记录这一模型输入契约。格子字段保留原有类型、类别与数值编码，增加归一化格子坐标后执行两次 3×3 卷积，通道为 `field_dimension → crystal_channels → crystal_channels`。`crystal_channels` 默认 4；每个输出通道的完整 11×11 棋盘展平为 121 维，再使用共享 Linear(121, Scene 宽度) 生成一个 token，并加入该通道独立的可学习身份向量。展平映射为不同棋盘位置保留独立权重，不做区域平均或全局池化；仅小型测试棋盘在卷积后补零到 11×11，真实输入不补齐至 16×16。context、player、potion 与其它实际合法目标的 owner 聚合表示保留为独立公共资源 token，并带已有 block 身份；不复制全部 Small／Big 记录进入 attention。

通道 token 和公共资源 token 一起进入普通场景使用的同一 Scene Transformer，复用层、循环次数、checkpoint 与 summary queries。交互后 summary 仍拼接为原 Trace 宽度，一个水晶场景仍只占一个 Scene 历史位置；其它合法操作使用交互后的对应公共资源 token。`max_entities` 约束通道和公共资源的实际 token 数，分析报告计入这些 token 的真实 attention 成本。choose_option 内部按 tool、x、y 的合法条件集合评分，旧引用仍是命令与数据接口。工具和整数坐标进入一个完整 Action 历史位置，使用独立角色；不读取当前待预测 Trace 输出，不读取私有回放 evidence。

普通生产动作使用最多三个固定阶段，同上下文复用对象投影及 K/V；多选保留一次评分后的合法集更新，更深通用动作使用独立前缀路径。训练和评估按有界候选容量直接归约，只有调用方请求公开 `ActionScores` 时才物化全局矩阵。强制选择概率为一，损失继续按有实际选择的完整动作归一化；价值目标与分母不变。

字段参数共享连续存储但保留各叶子参数的形状、身份与优化器角色；bank 不重复注册优化，未使用字段不获得梯度或衰减。转换与加载后重建别名，消除前向可训练权重组装，不宣称同时消除输出或元数据打包。

GDN-2 训练入口一次打包有效 Trace，cu_seqlens 与 chunk 描述贯穿投影、prepare、WY、分段递推和 FFN，最终恢复查询索引。段间状态及梯度隔离，保留 dense gap 和在线追加、裁剪、事务语义。SDPA 保持原路径。checkpoint 开关与粒度不变。

权重标识为 `scene-trace-v8`，不提供旧 checkpoint 兼容或迁移。原始观察及可转换数组缓存继续复用。本轮不扫描参数、不替用户选择宽度、不启动长训练；输入架构改变不承诺质量等价，执行优化的数学对照在相同新架构参数下进行。设备验收与测量见[验收记录](../validation/model-input-compute.md)。
