# 公开动作 IR 与转换边界验收

2026-10-30，关联 [任务 17](../../.scratch/query-scene-interleaved-flow/issues/17-action-ir-conversion.md)
和 [ADR 0017](../adr/0017-public-action-ir.md)。

引擎直接提供带角色的动作参数，水晶球保留选项引用及工具、坐标。Flow 标签、历史和 Q
通过同一动作语义消费这些参数，Scene 不再从属性反向解析水晶球。模型操作词表、权重
布局和训练目标保持不变。本次不实现后续三字段去噪网络。

## 代码与执行验证

- 全套测试：2962 passed、616 skipped，89.43 秒。跳过项依现有环境／integration 条件；
  另以重建引擎执行水晶球及常规引擎集成测试，22 passed。
- 协议、编码与策略定向测试：324 passed、4 skipped。包含删除场景坐标属性后仍由
  公开 IR 生成水晶球动作的 PolicySession 测试，以及训练缓存动作参数往返测试。
- 本票 17 个生产文件 strict mypy、相关 Ruff、差异空白检查通过。全库 mypy 仍有
  113 项错误，位于 12 个既有回放／诊断模块；本票没有扩大为全库类型整改。
- 规范与规格独立审查均为 0 项实质发现。中断恢复脚本补充测试为 5 passed。
- 原生五角色各五局回归：25/25 正常结束、4511 步，无崩溃或卡住。
  使用既有随机策略及固定 run_1–run_5，全部自然死亡，不代表模型胜率。
  [原生回归摘要](evidence/action-ir/native25.json)。

全套回归首次暴露冻结子进程漏打包新动作模块和手写测试帧缺少新字段；修复后重跑通过。
旧动作格式的运行时兼容分支及其测试已移除，改为当前结构的保序和索引完整性验证。

## 数据迁移

一次性脚本、产物盘点与完整命令见
[迁移说明](../../.scratch/query-scene-interleaved-flow/migration/README.md)。
上游原生回放程序的命令语义未变，不重写已认证原件。训练数组只更新动作结构元数据，
派生缓存、长度索引和认证转移同步重绑；非元数据 NPY 成员逐字节核对，unknown 顺序
保持保守语义。原始正式目录保留用于独立读回。

全量迁移及独立读回覆盖 4551 条轨迹、1,614,145 次决策、2734 个终局记录，失败项为空。
训练／验证仍为 4324／227 条，成员摘要保持一致；17 类示范操作分布不变，84720 次
选择保留 unknown 顺序，654 次水晶球动作完整保留两种工具。迁移写回及续跑核验累计
逐成员保留 65,939,600,596 个未压缩 NPY 字节；这不是额外落盘占用。

正式目录仍为 `.local/data/replay-traces-merged-20261026`，数据集身份更新为
`98a03628844902f4e815794373f557a469582039faac11f0845a730c68bb9963`。
原件保存在 `.local/data/replay-traces-merged-20261026-before-action-ir-v3-20261030`，
切换后原数据库的 inode、大小、修改时间均未变。来源原有 failed 6、excluded 33、
unpublished 177 条记录保留，不计入成功迁移轨迹分母。

[全量迁移结果](../../.scratch/query-scene-interleaved-flow/migration/full-migration.json)、
[独立读回](../../.scratch/query-scene-interleaved-flow/migration/full-readback.json)、
[正式发布回执](../../.scratch/query-scene-interleaved-flow/migration/publication.json)。
中断后复用了 1483 条已写入轨迹；续跑及校验耗时 1604.21 秒，并行读回 1496.14 秒，
包含校验及并发 I/O，不作为生产吞吐基准。

## 真实更新基线

迁移前使用既有原生训练探针，BF16、Muon、完整模型、固定种子，44 个真实决策／87 个
交替位置，完成 4 次 joint 更新和 4 次 EMA 更新。稳态两次更新为 278.148／276.943 ms，
中位数 277.546 ms；轨迹读取 34.642 ms，MLX 活跃峰值 1,521,603,602 B。
[原始基线](evidence/action-ir/baseline-joint.json)。

探针沿用既有性能和两种验证入口，仅在临时副本中移除已废弃的 TensorBoard 配置。
短更新和原生小步验证不构成训练质量结论；顺序运行的少量计时样本不用于声称统计显著加速。

迁移后同负载完成 4 次 joint／EMA 更新，参数规模与配置一致，损失及梯度有限。
稳态中位数为 237.930 ms，轨迹读取 12.031 ms；基线分别为 277.546／34.642 ms。
仅两个稳态样本且运行时间不同，不将该差值归因为本票的稳定性能提升。
[迁移后记录](evidence/action-ir/migrated-joint.json)。

前后最终 Flow loss 为 0.604852／0.604269；同一迁移后代码、同一数据再次运行得到
0.603553。两次新版本运行也有 35/53 项最终指标差异，说明此路径本身不逐位复现；
不能仅凭前后差值认定迁移改变数学，也不能据此宣称严格数值等价。
[同版本重复记录](evidence/action-ir/migrated-joint-repeat.json)。

为排除缓存表示差异，同一进程内比较原始数组与派生缓存：train44 的 447 个输入叶与
65 个 Flow 输入叶、dev55 的 391／104 个叶，其 dtype、shape、value 全部严格相同；
布局、标签、引用、偏移和历史也相同。两次固定种子初始化的 219 个张量／20,980,191 个
参数摘要相同，训练 key 均为 `[0,43]`。当前证据排除了所测缓存输入与初始化差异，未定位
具体 GPU 算子；不声称 BF16 或某个内核已被证明是原因。
[输入与初始化核验](evidence/action-ir/input-audit.json)。

复用现有 MC 对照探针做入口回归：独立种子的 train44／dev55，小模型公共 BC 一次更新，
两个分支各三次更新，共 7 次；参数和优化器状态有限，参数确实更新。
两分支开发集均解码 55/55、fallback 0，完整动作正确数分别为 17／18。
每分支五角色各运行三步原生动作，均无 engine_error，以预设 max_actions 预算结束。
这些结果只验证训练和两种评估入口，不用于决定是否跳过 MC。
[两种验证记录](evidence/action-ir/migrated-evaluation.json)。
