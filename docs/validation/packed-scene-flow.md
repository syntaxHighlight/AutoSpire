# Scene 分段注意力与 Flow packed 候选验收

2026-10-31，[Ticket 19](../../.scratch/query-scene-interleaved-flow/issues/19-packed-scene-flow.md)。实现 `82e344b`，Host 准备修复 `95eeef8`，在线批量修复 `4fc9eed`；基线 `20476e1`。集成分支 `codex/packed-scene-flow`。

## 结果与范围

Scene 使用 offsets 分段 Metal attention 及一阶 VJP；Flow 采用 37 项固定表、共享 xy 坐标、紧凑合法实例、sorted gather_mm、联合分段归一化和无序二元读出。没有三倍实例库、独立 C 编译容量或逐槽候选特征展开。候选条件按组准备一次，在线每轮为有界编译，保留跨会话隔离及各自随机流。模型身份及默认目录为 `query-scene-packed-flow-mlx-v4`，完整在线参数 21,572,895，EMA 另计；不自动恢复 v3 权重或优化器。

六组真实完整更新中，短 BC 基本持平，其余吞吐提高约 3.4%–8.6%。内存变化因负载而异，不能宣称所有负载都更省。在线批量曾出现明显退化，修复后交换顺序的稳态对照未复现稳定退化。正式重训、胜率与长期缓存上限未验证，GDN-2／MFA 未启动。

## 行为、数值与审查

- 最终定向回归 **306 passed，31.55 秒**：全部 policy 及指定 BC／MC／joint、保存恢复、两种验证入口。
- 保留用户现有未提交改动的集成工作区，全套回归 **2995 passed、616 skipped，94.41 秒**。跳过项按既有环境／integration 条件，不计为已执行。
- 全仓 Ruff、policy 31 个文件 strict mypy（`--follow-imports=silent`）、差异检查通过。全仓 mypy 的未修改模块存量错误未纳入本票整改，不声称全仓类型检查通过。
- Scene 与 dense masked 参考比较输出、Q/K/V 及参数梯度，覆盖 FP32／BF16、正式每头宽度 24、长段、空 padding 段和跨段隔离。仅验证一阶 VJP，不声明高阶微分或 JVP。
- Flow 验证共享候选联合归一化、gather_mm 前后向、无序二元分布、packed ReMDM／SUBS／最少编辑、xy 联合合法性、真实容量合组边界，以及 mixed ordinary／crystal／unknown／unordered 的分组、重排和单条／批量动作、分数、随机状态一致性。
- BF16 prepared／direct 梯度检查按现有数值水平调整容差；没有为追求不同执行分解逐位一致而增加生产转换。37 项新表与 v3 参数语义不同，纯执行数学对照采用同一组新模型参数。
- Standards 初审发现一项 P2：无序候选的 tuple 成员检查和重复属性构造造成二次复杂度；已改用一次构造的映射并缓存引用，独立复核闭环。Spec 初审及两轴最后增量复核均无未解决实质问题。

关键 TDD 切片包括：缺失分段算子的失败→数值与隔离通过；packed ReMDM 缺失 helper→分布／采样契约通过；两个单独合法的大候选场景合组溢出→按总预算切组通过；B8 在线准备原来调用八次→一次且会话语义一致。

## 完整更新对照

MLX 0.32.4、正式 192／768／192 模型、主体 BF16、FP32 主权重／优化器／EMA、Muon、有界 global 编译、0.5 GiB allocator cache。各用独立进程，串行 GPU 执行；每组 1 次冷更新、2 次稳态计时、另 1 次内存诊断更新。覆盖更新内准备、前后向、优化器及 joint 的 EMA，排除语料索引／磁盘加载／检查点保存。训练每决策仅一个随机时间前向，不展开八轮。

来源为 4551 条轨迹、1,614,145 个决策的语料，fingerprint `98a03628844902f4e815794373f557a469582039faac11f0845a730c68bb9963`；原有 6 条预处理失败按既有规则排除。真实更新绑定认证 sidecar，表中为实际更新决策数。

| 轨迹／阶段 | 决策 | v3 秒／更新 | 最终 v4 秒／更新 | 吞吐变化 | v3／v4 活跃峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3205／BC | 44 | 0.2136 | 0.2140 | −0.2% | 0.933／1.233 |
| 3205／joint | 44 | 0.2519 | 0.2391 | +5.4% | 1.377／1.452 |
| 1289／BC | 1394 | 3.0363 | 2.8257 | +7.5% | 1.570／1.462 |
| 1289／joint | 1394 | 3.5589 | 3.4405 | +3.4% | 1.660／1.535 |
| 882／BC，含 unknown 多选 | 39 | 0.2210 | 0.2035 | +8.6% | 1.356／0.989 |
| 2555／BC，含水晶球 | 311 | 0.8004 | 0.7610 | +5.2% | 0.948／1.328 |

这是有限样本的端到端对照，不是纯 kernel 加速比：v4 同时共享坐标参数、改变合法候选表示与执行布局。峰值为 MLX 活跃分配器诊断，不含缓存和其他进程；采样可能漏过瞬时峰值，不能当作资源硬上限。短 BC 与水晶球的内存增加已如实保留。先前中间版本的跑分不作为最终表格。[完整计时与内存证据](evidence/packed-scene-flow/performance.json)。

## 在线批量修复

使用已有 Silent 协议观察、正式规模 BF16 模型、8 轮生成，通过 PolicySession.act_batch 测试 fresh histories。它是已有协议夹具的批量成本诊断，不代表多样真实游戏分布。初版 B32 从旧版约 68 ms 退化到 221 ms，原因是逐 feature 调 generate；修复为共享分组准备和每轮编译，并让随机地址只依赖会话 draw key、候选 namespace 和本场景源身份，不依赖 packed 全局行号。

随后每组取 6 个稳态样本，A 先旧→新，B 先新→旧并反转 batch 测试顺序：

| Batch | A：旧／新 ms | B：旧／新 ms |
| --- | ---: | ---: |
| 1 | 16.258／14.857 | 13.921／14.179 |
| 8 | 27.856／26.093 | 26.225／26.041 |
| 32 | 68.396／71.051 | 66.665／65.727 |

B32 差异分别为耗时 +3.9% 与 −1.4%，不把微小单轮优势写成稳定提速。原三倍退化已消除，且混合分组／重排与逐会话语义通过回归。[冷启动及稳态样本](evidence/packed-scene-flow/online-batch.json)。

## 生成与原生入口

最终提交通过现有开发集 evaluate，对独立于训练 seed 的 55 决策轨迹和真实 39／311 决策特殊轨迹分别执行 1／2／4／8 轮；每轮均生成全部合法完整动作，模型只做一次短 BC 更新用于入口验收。计时包含特征、带噪指标、合法投影以及可能的首次编译，不是孤立动作头延迟或稳态质量对照；例如 55 决策的 2 轮单次耗时 1.363 秒明显高于相邻轮数，不据此推断两轮更慢。稳定在线性能判断采用上一节的预热复测。

原生 run_games 为五角色各一局、每局最多三个动作，engine_error=0；五局均按预算 timeout，不是自然终局或胜率验证。[最终生成与引擎结果](evidence/packed-scene-flow/evaluation.json)。

真实输入按 0、7、14…抽查 651 条轨迹，发现 1283 个 maximum>1 的 unknown 多选和 147 个水晶球决策，未发现已标记 ordered／unordered 的此类样本；前 200 条的所有选择数量检查也未发现这两类。此为非全量扫描，不能断言语料完全没有它们。ordered／unordered 覆盖来自协议夹具和数值契约，未伪称真实游戏覆盖。[输入索引与范围](evidence/packed-scene-flow/inputs.json)。

## 布局与编译增长

四条代表轨迹的 Flow 分组数从 5／57／11／23 降为 2／45／3／10。实际 attention 主体数保持一致；旧 dense 输入位置数与新 packed 容量分别为 3072→1536、118784→116736、3072→1536、37888→24576。全实体包含附件，不能用其数量作为 attention padding 的分子；紧凑候选也不能与全部场景实体的比值混称 padding 改善。

例如短轨迹 3205 的 attention 主体为 1057，padding 比例从 `(3072−1057)/3072` 到 `(1536−1057)/1536`；动态动作实例从完整场景的 1057 项收拢到合法动作实际引用的 154 项。后者是减少无关实例，并非单纯减少零填充。批次补齐会复制有效行，逐组数据区分这种复制与段尾无效容量。[Host 布局证据](evidence/packed-scene-flow/layouts.json)。

最终 v4 单进程依次更新 3205、重复 3205、3735、1289：累计输入签名与 Python trace 为 **10→10→10→22**，最终 Scene 8、Flow 12、Trace 2。相同容量下换数据未新增编译；新长轨迹引入新容量后仍增长。更新后 MLX 活跃数组约 161 MB，allocator cache 约 0.5 GiB；保留数据元信息的进程 physical footprint 约 4.69／4.74／4.85／3.40 GB。它不是模型单独内存。

同环境重新执行 v3 基线的相同顺序，得到 **16→16→30→80**。因此本次有限负载累计签名由 80 降为 22；这次对照没有直接套用历史记录。

这里只统计有界 Compilation 调用的形状及 Python tracing；实际 Metal library／pipeline／kernel 数未知，有限轨迹也不能证明长期平台期或缓存硬上限。[增长证据](evidence/packed-scene-flow/growth.json)（重复的完整签名字符串以 SHA-256 摘要保存，另保留原报告摘要）。同总容量而 offsets／候选归属变化的复用由数值与编译契约测试补充。

## 实现依据与限制

使用 MLX 固定版本 [gather_mm/VJP](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/primitives.cpp) 和官方 [custom Metal kernel＋VJP 接入模式](https://github.com/ml-explore/mlx/blob/v0.32.4/docs/src/dev/custom_metal_kernels.rst)。排序 owner 是调用契约，padding 也使用有效的末 owner；单侧排序 VJP 由 MLX segmented_mm 完成归约。

Scene 标准 attention 数学独立实现，没有复制 MFA 源码；参考其分开 dQ 与 dK/dV 避免原子的组织方式。MLX 0.32.4 的 [Metal SDPA 能力门槛](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp) 不覆盖当前短 query／每头 24 维融合路径，本票不宣称原生 SDPA 已提供 offsets 插件。没有引入私有通用 GEMM 库、额外框架或永久实验后端。

更新与恢复、因果隔离、会话回滚及有限性能验收已覆盖本票；正式策略质量、全数据分布性能、长期编译增长及更广的 MFA／GDN-2 替换价值仍需各自证据。
