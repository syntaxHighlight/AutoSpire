# MPS 训练内存归因

2026-10-22，Apple M4 Pro / 24 GiB，PyTorch 2.14.1。复用 training-performance 的
完整更新序列 `0,0,0,1,2`、seed 42、batch_tokens 4096、accumulation_tokens 16384、
BF16、checkpointing、prefer_metal。没有重建数据或运行整轮训练。

[原始计数及配置](evidence/training-memory-2026-10-22/report.json)、
[复现命令与边界](evidence/training-memory-2026-10-22/reproduction.json)、
[实际执行的脚本](evidence/training-memory-2026-10-22/probe-used.py.txt)。
现用入口：`scripts/benchmarks/training_memory.py --output <不存在的目录>`。
输出为当前进程内存、独立 100 ms 峰值采样和 vmmap 摘要，最多 5 次更新；
footprint 预算仅在阶段边界检查，不是系统硬限制。

## 实测结果

以下计数互相重叠，不能相加。footprint 是系统记账，不等于 RSS 或张量存储大小。
诊断增加同步、storage 遍历和系统堆检查，不能用于吞吐比较；
storage 遍历自身也会产生临时分配，因此加载前后的差值不是纯输入数据大小。

| 阶段 | footprint GiB | MPS 存活张量 GiB | driver GiB |
| --- | ---: | ---: | ---: |
| 模型建立后 | 0.534 | 0.020 | 0.047 |
| 首次更新输入加载后 | 2.139 | 0.020 | 0.047 |
| 第 1 次更新完成 | 6.619 | 0.060 | 2.472 |
| 同形状重复 1 | 6.783 | 0.060 | 2.503 |
| 同形状重复 2 | 6.350 | 0.060 | 2.518 |
| 新形状更新 1 | 10.726 | 0.061 | 4.754 |
| 新形状更新 2 | 12.765 | 0.061 | 5.846 |
| 删除输入并 GC | 12.242 | 0.061 | 5.846 |
| empty_cache | 3.726 | 0.061 | 1.521 |
| 删除模型、优化器、调度器，再 GC / empty_cache | 2.208 | 0 | 0.006 |
| 删除数据集元数据 | 2.132 | 0 | 0.006 |
| 清理自有三个内核模块的 Python LRU | 2.091 | 0 | 0.006 |
| malloc_zone_pressure_relief | 2.091 | 0 | 0.006 |

第五次更新实际参数存储 21,130,048 B（20.15 MiB）、梯度 21,125,376 B（20.15 MiB）、
优化器 MPS 状态 21,860,544 B（20.85 MiB），另有 CPU 标量状态 1,132 B。
合计约 61.15 MiB。之前的 12.58 GiB 是整个进程 footprint，约为优化器状态的 618 倍，
不是优化器本身占用，也不能据此反推参数量。

## 大头在哪里

1. **MPS 缓冲池和计算图缓存共同占大头。** 输入释放后，一次 `empty_cache()`
   回收约 8.52 GiB footprint，driver 同时下降约 4.32 GiB，存活张量没有变化。
   当前版本 [MPSHooks::emptyCache 源码](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/mps/MPSHooks.mm#L86-L89)
   明确先清 allocator，再清 MPSGraphCache。不能把这次下降全部归为 GPU 缓冲池，
   也不能沿用旧版本“empty_cache 不清计算图”的判断。
2. **CPU 原生图对象的开销也很大。** [清理前 vmmap](evidence/training-memory-2026-10-22/after_cpu_gc.vmmap.txt)
   显示 malloc 活跃分配约 4.0 GiB、3,905 万次分配；
   [清理后](evidence/training-memory-2026-10-22/after_empty_cache.vmmap.txt)
   降到约 255 MiB、118 万次。此前一次更新期间的
   [堆摘要](evidence/training-memory-2026-10-22/heap-during-updates.txt)
   识别出 4,132 个 MPSGraphExecutable；清理后的摘要不再列出这一类。
   很多 malloc 项没有类型，尚不能逐算子分配字节；不能将全部 CPU malloc 都称为图数据。
3. **CPU 输入有大量小张量包装。** 首次更新 8 个 microbatch、38 条轨迹，一起持有
   978,916 个 Tensor、240,333 个 unique storage，但底层数据只有 256.88 MiB。
   解码按字段创建共享 pool 的 as_strided views，随后还有词表重映射、地图准备等对象。
   堆摘要确实观察到约 98 万个 TensorImpl 和 74 万个 DifferentiableViewMeta。
   数据集仅缓存索引；每次取轨迹重新解码，并非全数据集常驻。
4. **剩余约 2.09 GiB 并非仍有 GPU 训练张量。** 此时 MPS active 为 0，driver 约 6 MiB。
   最终 vmmap 的 malloc 区域仍有约 1.4 GiB 碎片/未归还脏页（工具口径），实际 malloc
   分配约 206 MiB，另有约 474 MiB Untagged 映射和运行时资源。
   pressure_relief 返回 0；未采集分配调用栈，不能继续把这些剩余字节归到具体函数。

删除模型后 footprint 又降约 1.52 GiB，远大于模型状态的 61 MiB：这一步也再次清空
缓存，并可能释放被少量存活张量占住的 heap，不能将整个差值标成“模型参数内存”。
最终 RSS 仍约 5.85 GiB，但 footprint 仅 2.09 GiB；vmmap 的 resident、dirty 和空闲区域
解释了不同口径，不能把 RSS 当成仍存活的张量大小。

## 对 batch / 分片选择的影响

当前证据优先支持控制形状变体和缓存生命周期，而不是按参数/优化器大小估算 batch。
同形状的 3 次更新没有持续明显增长，新形状则使占用阶跃上升；本次短窗口不能证明
长期无泄漏。batch_tokens 降低会影响激活峰值，也会改变形状及 microbatch 数，
不会保证进程 footprint 按比例降低。accumulation_tokens 还决定一次加载的 CPU 输入量。

暂保留 batch_tokens=4096。后续应单独比较“按内存阈值/更新间隔清缓存”的内存与完整
更新时间，再决定是否启用；每步清空图缓存可能重复编译，不宜仅因本次回收有效就默认开启。
CPU 侧可考虑按 microbatch 加载并提前统计监督分母，但需保持当前动作/价值的全更新归一化。
尚未实现这些策略，也未测新的分片配置。

## 验证

5 次真实 MPS 更新及全部释放阶段完成，采样未报告错误。诊断脚本经独立静态审查，
修复 constant schedule 返回空列表时清理局部变量会报错的问题（本次 cosine 不受影响）。
诊断脚本、runtime 配置及对应测试的 strict mypy / Ruff 通过；
`test_runtime_config.py` 与 `test_scene_resource_report.py` 合计 26 项通过；
训练 CLI、预处理配置 CLI 和训练入口另外 79 项通过，共 105 项。
未为这次诊断重复运行全套测试。

## 第二轮：拆分原生缓存与最小形状复现

同日继续检查。使用与本地 Torch 精确版本匹配的临时 Objective-C++ bridge，
分别调用 allocator 的 `emptyCache()` 与 `MPSGraphCache::clear()`，并在图缓存的
串行队列内读取 keys/count。私有成员通过显式模板实例化的成员指针访问；没有
修改 PyTorch 类布局、安装包或生产训练代码。该接口仅供这次固定版本诊断，
不能作为训练中的公共并发清理接口。极小 softmax 前反向烟测确认：单清 allocator
不改变图数；单清图使图数归零，梯度仍有效。随后只跑一个完整更新。

[拆分记录](evidence/training-memory-2026-10-22/cache-split/report.json)、
[原生图键](evidence/training-memory-2026-10-22/cache-split/graph-keys.txt)、
[探针源码、构建命令与 SHA](evidence/training-memory-2026-10-22/cache-split/reproduction.json)。

| 阶段 | footprint GiB | allocator reserved GiB | 图条目数 |
| --- | ---: | ---: | ---: |
| 一个完整更新结束 | 6.527 | 2.328 | 2546 |
| 删除输入并 GC，清理前 | 5.194 | 2.328 | 2546 |
| 只清 allocator | 3.272 | 0.406 | 2546 |
| 再清全部图 | 2.017 | 0.406 | 0 |

本次窗口单清 allocator 回收约 1.92 GiB footprint，随后清图回收约 1.26 GiB。
这是首更新，不能把它直接套用到前面的五更新 12.76 GiB。CPU allocator 页的回收
受运行状态影响，结束值会波动。后续第二次 allocator 清理的 footprint 几乎不变。

图条目集中在以下原生 key 家族：

| 家族 | 条目数 | 项目线索 |
| --- | ---: | --- |
| where_self_out_mps | 1243 | 数值缺失掩码、注意力掩码等 |
| baddbmm_out_mps_impl | 396 | number_batching.py 数值字段投影 |
| constant_pad_nd_mps | 320 | Action/对象序列 padding 及其反向 |
| is_posneginf_helper1 | 164 | 注意力计算的非有限值处理 |
| softmax_backward_mps_out | 164 | Scene 和 Action 注意力反向 |
| layer_norm_backward_mps | 108 | 归一化反向 |
| 其余 | 151 | 线性、优化器逐元素操作及损失等 |

`baddbmm` 的 `[2,10,14] × [2,14,8] + [2,1,8]` 与
`encoding/number_batching.py` 的字段投影吻合，并非 Muon 更新。
优化器阶段图数仅从 2476 增至 2546。`where` 中 810 条具有同一模式：
`bool[N,1]` 选择 `float32[N,2]` 与标量零，仅 N 不同；与
`game/numbers.py:SemanticNumberEmbedding.forward` 的缺失 quantity 置零相符。
其余包括 `[B,8,1,K]` 的 Action 单 query 注意力，以及 `[B,4,T,T]` 的 Scene 注意力。
原生 key 不含 Python 调用栈，不能给所有条目指定唯一调用点。

按条目数排序逐组清图的原始差值也已保存。它受共享页、heap 和延迟释放影响，
不能作为“各算子独占内存”排名。例如前几组删除后 footprint 未即时下降，
后续某组才一起下降；这不说明后者独自持有全部被回收内存。

### 秒级最小复现：810 个极小的数值掩码形状

不加载模型和数据，仅重放真实缓存中提取的 810 个不同 N（1–2769），各调用一次
`torch.where(condition[N,1], values[N,2], 0.)`，随后删除所有张量。
另起全新进程，保持 810 次调用，将 N 向上对齐 32。两个进程使用相同桥接计数。
这是合成形状实验，不是训练改动；结果如下：

| 指标 | 原始 N | N 对齐 32 |
| --- | ---: | ---: |
| 调用次数 | 810 | 810 |
| 原生图条目 | 810 | 85 |
| 起始 footprint | 148.53 MiB | 148.63 MiB |
| 结束 footprint | 906.80 MiB | 318.24 MiB |
| 结束 allocator reserved | 8 MiB | 8 MiB |
| 结束存活 MPS 张量 | 0 | 0 |

[原始 N 记录](evidence/training-memory-2026-10-22/cache-split/numeric-where-0.json)、
[32 行对齐记录](evidence/training-memory-2026-10-22/cache-split/numeric-where-32.json)。
两次诊断分别约 1.04 / 0.18 秒，仅用于证明复现足够小，不作为训练加速结论。
图数减少 89.5%，结束 footprint 相差约 588.6 MiB；合成数据总行数仅增加约 1.66%。
两组 GPU allocator reserved 一样，说明差异主要来自形状相关的原生编译/管理开销，
不是张量容量。清图后仍有 CPU 页未立即归还，因此不能把 footprint 增量全部精确
标记为存活 graph 对象字节。

额外重放全部 1243 条 where key 也成功精确匹配原始 key 集合：无模型、无数据集、
无存活张量时 footprint 达约 2.27 GiB，包含约 1.05 GiB allocator reserved。
这再次说明参数量无法预测此类 overhead，但数值掩码子集是更清晰的最小复现。

### 下一步的明确方向

已有证据足以把“数值字段等细粒度操作的形状多样性”列为具体优化目标，而非只建议
全局减小 batch。外层 Scene/Action padding 并没有统一内部数值字段的 N；
`number_batching.forward_many` 仍按实际行数分组，因此会生成许多不同 where/baddbmm 形状。
可比较数值字段行数分桶，或把不含可学习参数的数值特征处理移到 CPU／形状通用内核。
实现必须保证缺失值、词表映射、BF16 舍入和梯度语义，之后再做真实更新验证。

本轮只新增诊断证据，没有改变生产计算或默认分片。桥接清理方式经独立静态审查；
一个真实更新、全部图清理、全 where key 重放及两个独立最小复现均成功完成。
尚不能把合成实验的约 589 MiB 收益外推为完整训练的收益或长期内存上界。

## 第三轮：优先采用已有的形状通用算子

用户询问成熟替代方案后，核实 PyTorch 2.14.1 的
[Indexing.mm](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/mps/operations/Indexing.mm#L893-L935)：
`masked_fill_` 使用已有 Metal pipeline，按 dense/broadcast/strided 和位宽选择，
具体尺寸作为执行参数传入。公开的非原地 `Tensor.masked_fill` 可用于这里的零填充：
`torch.where(known[:, None], quantity, 0.)` → `quantity.masked_fill(~known[:, None], 0.)`。
不能把任意两张量选择都替换成此形式。

使用同样 810 个原始 N、不 padding、全新进程重放后，MPSGraph 条目为 **0**，
重放完成且清缓存前 footprint **250.78 MiB**（起始 150.19 MiB），
allocator reserved 8 MiB、存活张量 0。相比此前 where 的 906.80 MiB 和
32 行分桶的 318.24 MiB，此成熟算子在该局部实验中避免了按 N 建图。
没有声称全部 Metal pipeline/cache 为 0，也没有修改生产计算。

[重放数据](evidence/training-memory-2026-10-22/mature-mask/masked-fill-shapes.json)、
[局部等价检查](evidence/training-memory-2026-10-22/mature-mask/equivalence.json)、
[复现源码及元数据](evidence/training-memory-2026-10-22/mature-mask/reproduction.json)。
MPS 的 FP32/BF16、连续/非连续布局、广播、NaN/Inf、vmap 和输入梯度均通过局部精确比较
（输出允许相同位置 NaN）。尚未验证完整 number embedding 及全模型更新。

因此调整优化优先级：先使用语义匹配、形状通用的现成原生算子；对剩余矩阵投影、
注意力等路径，再在批处理边界统一分桶。32 行仅是诊断候选，不是 MPS 硬件规定的
最优对齐；图缓存形状收敛和 Metal threadgroup 对齐属于不同层次。

## 第四轮：训练热路径实现审计

范围：encoding（含数字协议）、Scene/Action/Trace/value 路径、GDN 自定义算子、
训练更新及数据加载边界。三个独立只读审查与主代理整合；没有修改生产实现。
不把“自定义”本身作为问题，也不将局部探针的收益外推到完整训练。

### 已有具体机制验证的额外问题

1. **动态 padding 本身仍按原始长度建图。**
   `policy/complete_action.py:242–246` 与 `policy/scene_trace.py:790–794` 先把行拼到
   实际最大长度，再 F.pad 到桶宽。重放缓存记录中的 158 个正向 FP32 行 padding
   形状及其反向：F.pad 产生 316 条图，标准 `cat((x, zeros), dim=1)` 产生 0 条；
   两组输出、输入梯度精确一致，allocator reserved 均为 40 MiB。
   完成重放后的 footprint 分别约 632.75 / 348.34 MiB，非吞吐对照。
   [原始结果](evidence/training-memory-2026-10-22/implementation-audit/pad-pad.json)、
   [cat 对照](evidence/training-memory-2026-10-22/implementation-audit/pad-cat.json)。
   真正实施时优先让现有 `_pad_rows` 直接输出最终桶宽，保留其高效反向；
   探针只说明替代机制存在，不要求在生产里再增加一次 cat/额外复制。
2. **GDN 不可导工作区仍被自动物化零梯度。**
   `policy/gdn2.py:79–87` 将五个输出标记不可导，却未关闭默认梯度物化，
   反向接收后也完全不使用这五个梯度。相同七输出 custom_op 的极小 CPU 复现
   确认默认收到五个全零张量，`set_materialize_grads(False)` 后均为 None。
   B1/T4096/H8/Dk=Dv32/chunk32 时按工作区公式约 20.03 MiB/次反向的额外物化，
   不是整个模型的实测峰值。实施时必须同时处理 dy/dfinal 为 None 的情形；
   output-only 和 state-only 的反向均要保留。`gdn2_norm.py` 的不可导 rstd 同类但更小。
3. **Action 对象逐引用 select 的反向反复创建完整表梯度。**
   `policy/scene_trace.py:589` 在循环中取单行，之后才 stack。
   CPU FP32 [128,128] 对象表、16 次引用（包含重复）的实测：逐 select+stack 的
   `select_backward` 为 16 次、反向正分配总量 1,048,576 B；批量 index_select 为
   1 次 backward、65,536 B。输出和输入梯度精确一致。
   这里统计 profiler event 的正 self_cpu_memory_usage 总和，表示分配流量，
   不表示峰值；尚未测此项完整 MPS 收益。
   [CPU 验证](evidence/training-memory-2026-10-22/implementation-audit/select-report.json)。

### 静态确认有冗余，但还没有独占收益测量

- `encoding/number_batching.py:66`、`encoding/tensors.py:359` 等路径继续拼接、
  传输及 stack learned forward 不消费的 digits/sign/scale。整数多 88 B/行，
  decimal 多 248 B/行（仅列数据，不含额外副本）。需要在学习边界精简消费列；
  因为列共享 dtype pool，仅删一个后端字段访问不保证省掉整个 pool 的 H2D 传输。
  精确数字协议仍须保留。
- `encoding/scene_encoder.py:199` 对局部新建的稠密关系 bias 非原地 masked_fill，
  额外物化一份 [B,H,L,L]。可评估 masked_fill_，但须验证重复关系累加、关系权重
  梯度和 checkpoint 重计算。统一 Transformer 的稠密关系语义本身由 ADR0006 规定。
- `policy/scene_trace.py:877,906` 在局部候选分桶后再次拼成全局 Q×Cmax logits，
  大候选行可能放大其他行的 padding 和 FP32 CE 临时量。可在训练路径按候选桶
  归约标准 cross_entropy(sum)，保留公开评分接口和动作监督分母。
- `policy/scene_trace.py:916` 逐轨迹执行 value head，增加长度变体与切片反向；
  批量化必须保持“轨迹内位置平均、轨迹间平均”，不能改成全位置平均。
- `policy/gdn2.py:79` 保存的 FP32 decay 在 Metal backward 中仅用 shape；
  shape 已由 q 保证，可以只保留形状信息。代表 B1/T4096/H8/Dk32 为 4 MiB，
  仍需验证 checkpoint 下实际生命周期，不能乘层数声称总收益。

### 审计后应保留的实现

HF Llama/SDPA、MultiheadAttention(need_weights=False)、原生 Muon/AdamW 和调度器
已有成熟实现；未发现应重写的证据。GDN pack/unpack 已用运行时长度，WY 已分桶，
Norm/SwiGLU 保留 BF16 中间舍入且已有等价验收。`_PadRows` 的自定义反向用于避免
原生 pad_sequence 对每行回填整批梯度，有测试和性能理由。不要为了“全用标准API”
撤掉这些已证实有价值的部分。

训练循环只预载当前更新，是提前取得全更新监督分母以合并 backward 的设计；它会
增加 CPU 活跃输入，但不是全数据集缓存泄漏。若改为流式加载，需要先分离监督计数。
每个 microbatch 的损失读回是已有 MPS 损坏校验；不能仅为消除同步直接删掉保护。
