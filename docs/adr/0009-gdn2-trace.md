# 可选 GDN-2 Trace 与分块 Metal 训练

2026-10-28：生产模型相关约定已由 [ADR 0016](0016-mlx-query-interleaved-flow.md) 取代或更新；本文保留历史决策依据。

2026-10-26 更新：[ADR 0014](0014-fused-decision-trace.md) 取代 Scene／Action 交替位置与 V/Q 双位置监督的相关约定；以下保留原决定的历史记录。

2026-10-21。已实现的可选后端；不切换默认 SDPA。功能范围见
[GDN-2 规格](../../.scratch/gdn2-trace/spec.md)，实测结果与已知边界见
[验收记录](../validation/gdn2-trace.md)。完整模型未达到默认切换的性能与质量门槛。

GDN-2 仅替换 Trace 的因果注意力子层。保留外部宽度、独立层数、共享循环、
Pre-RMSNorm、SwiGLU、残差、最终 RMSNorm，以及 Scene／完整 Action 交替和联合损失。
本决定仅在选择 GDN-2 时取代 ADR 0007/0008 的 Llama 注意力、RoPE 与 KV cache 条款。

## 算法来源与层语义

固定 NVIDIA 官方实现 commit
[`e3580edec6b12d788572cbda3a7b326451df5ed1`](https://github.com/NVlabs/GatedDeltaNet-2/tree/e3580edec6b12d788572cbda3a7b326451df5ed1)，
核对其 `lit_gpt/gdn2.py` 和 `lit_gpt/gdn2_ops/chunk_gdn2.py`。
保留完整 [NVIDIA Source Code License-NC](../licenses/GatedDeltaNet-2-LICENSE)，
本项目按已明确的非商业研究和评估用途使用来源。Metal 和 PyTorch 参考按数学契约实现，
没有引入 Triton/FLA 运行时依赖。训练内核在后续重构中使用固定版本
[TileLang 0.1.15](https://github.com/tile-ai/tilelang/releases/tag/v0.1.15)；它作为
`gdn2` 可选依赖引入，不改变模型层语义或权重结构。

官方层将 q/k L2 归一化放在算子 wrapper 内，输出默认乘实际 Dk 的平方根倒数。
本项目将归一化显式放在层内，只做一次；算子接收已处理的 q/k，缩放相同。
擦除门与写入门分别为逐 key/value 通道 sigmoid。
衰减为 `-exp(A_log) * softplus(f_proj(x) + dt_bias)`：每头 log-rate 初始化为
`log(U[1,16])`，每 key 通道 step-size 按 `[0.001,0.1]` log-uniform 初始化，
再取 inverse softplus 得到 bias。投影采用 gain `2**-2.5` 的 Xavier uniform。

官方默认采用三路 kernel-size 4、SiLU 的 depthwise 短卷积，也允许不使用卷积。
本项目固定采用官方无卷积分支的投影后 SiLU；Scene 和完整动作编码器已有当前位置
内部混合，首版不增加第二种跨位置缓存。没有 RoPE 或额外位置 embedding，
历史顺序由因果递归表达。这是一项架构取舍，不能据此声称质量等同官方默认模型。
输出按 head 做 RMSNorm，再乘 SiLU 输出门，经线性投影恢复 Trace 外部宽度。

MPS 输出端融合 RMSNorm 与 SiLU 门控，参考 FLA 固定提交
[`df12e6c`](https://github.com/fla-org/flash-linear-attention/blob/df12e6ca5c5941ddc6af96dd31f11ddebeb070cd/fla/modules/norm/fused_norm_gate.py)，
保留 [FLA MIT 许可](../licenses/FLA-LICENSE)。GDN-2 FFN 的 SiLU 与逐元素乘法
融合参考 Liger 固定提交
[`1ab779f`](https://github.com/linkedin/Liger-Kernel/blob/1ab779ff0990d205e6003fa34c7618f0e8c50337/src/liger_kernel/ops/swiglu.py)，
保留 [Liger BSD-2-Clause 许可](../licenses/Liger-Kernel-LICENSE)。两个局部算子使用
PyTorch `torch.mps.compile_shader` 执行 Metal 前后向，不增加 FLA、Liger 或 Triton
运行时依赖。保留原 PyTorch 路径的 BF16 中间舍入、FP32 主参数、投影模块和权重键；
不直接采用参考实现中不同的低精度反向舍入。CPU 与不满足融合条件的输入使用原生
PyTorch 路径。该优化不改变默认 SDPA 后端，也不合并线性投影参数。

后续训练融合将 SwiGLU 提取为 Scene、Action／Value 和 GDN 共用的算子，直接读取
packed gate/up 的行列 stride，避免额外连续化。GDN 的投影后 SiLU、Q/K 归一化、
衰减及擦除／写入门另由 prepare 前后向统一处理；投影参数和 WY 布局接口保持原样。
这两类逐元素／归约融合沿用 Metal shader，不因采用统一接口而增加 TileLang 依赖。

训练 checkpoint 以整个 Trace 共享循环块为单位，覆盖块内所有独立层；SDPA 与 GDN
遵循相同粒度。Scene 保留每个受资源预算约束的分片一个整堆栈 checkpoint，动作头
不再单独 checkpoint。将全部 Scene 编码及序列聚合包成单个 Trace 入口 checkpoint
的真实微批对照增加了反向重算峰值，因此未采用该边界。

与官方模型的其他差异：外壳保留本项目的归一化、FFN 和共享循环；key/value 维度
独立配置，不使用 grouped-value heads；不启用允许负特征值的双倍擦除门。
本项目沿用既有优化器参数分组，官方 A_log/dt_bias 不做 weight decay 的策略
需要在配置与验收记录中明确，不能将项目训练称为官方完整复现。

## 内核与状态

数学参考包含直接递归和独立分块三角求解。初版手写 Metal 使用仿射块边界扫描，
反向逐位置重算块前缀；其内存取舍带来额外计算，完整更新未达到性能目标。
后续采用官方 GDN-2 的 WY／三角分块形式，用 TileLang 的矩阵运算表达块内计算。
保留前缀衰减、三角逆、因果分数、写残差与块边界状态，反向使用解析 VJP；
不再逐位置重放前缀，也不保存逐 token 的完整矩阵状态。
衰减使用因果前缀之差，避免显式逆衰减指数；这不保证所有未归一化输入都有相同的
FP32 误差界。旧压力用例与 FP32 计算次序诊断继续公开记录。

TileLang 使用其官方
[torch Metal adapter](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/jit/adapter/torch/metal.py)
调用 `torch.mps.compile_shader`，不增加独立的跨运行时张量复制。
选择共享存储的 simdgroup FP32 GEMM，以实际 M4 Pro 验证为依据，不将官方 M5 FP16
完整矩阵块的性能快照外推到本项目。形状以物理 tile 补齐，逻辑块长及实际 Dk 缩放不变。
时间维按 `1、2、3、4、6、8、12…` 个 chunk 分桶，packing 和前后向工作区共用桶尺寸，
控制 padding 与工作区大小。2026-10-24 起，批量、chunk 数量及 packed 序列数量改为
TileLang 运行时尺寸；项目内 Metal 启动适配器绑定张量形状、标量参数和启动网格，
使不同容量桶也能复用内核。tile 长度及 key/value 物理宽度仍为编译参数；不修改
安装目录中的 TileLang，也不提供跨进程编译产物缓存。新增 padding 保持状态不变，输出及输入梯度
裁回真实长度。工作区形状变化通过新的 custom op 名称隔离旧 AOT 缓存，不改变模型权重格式。
验收见 [TileLang 重构记录](../validation/gdn2-tilelang.md)。

在线状态按模型权重版本、游戏、独立层及共享循环隔离。裁剪必须重放保留输入，
不能从矩阵状态逆推，也不能仅更改长度。提交必须在整次调用成功后发生。PolicySession 的整次决策和 teacher-forcing
评价中的临时预测分支使用状态引用事务快照；异常或丢弃分支直接恢复，避免因持续
执行错误导致回滚重放再失败，也避免每个评价动作重放全部历史。事务期间至多
额外保留一份调用前矩阵状态，不保存逐 token 的矩阵快照。
架构元数据记录算法、归一化、门、位置、局部混合与内部形状；在线状态不写入权重。
