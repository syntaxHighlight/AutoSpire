# 可选 GDN-2 Trace 与分块 Metal 训练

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
没有引入 Triton/FLA 运行时依赖。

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

与官方模型的其他差异：外壳保留本项目的归一化、FFN 和共享循环；key/value 维度
独立配置，不使用 grouped-value heads；不启用允许负特征值的双倍擦除门。
本项目沿用既有优化器参数分组，官方 A_log/dt_bias 不做 weight decay 的策略
需要在配置与验收记录中明确，不能将项目训练称为官方完整复现。

## 内核与状态

数学参考包含直接递归和独立分块三角求解。Metal 按块并行生成仿射状态变换，
扫描块边界后并行输出；反向扫描块边界伴随状态，并在块内重算，不保存逐 token
矩阵状态。它是优先保证正确性和有界状态工作区的分块实现，实际吞吐需测量，
不能只因使用 Metal 就宣称更快。

在线状态按模型权重版本、游戏、独立层及共享循环隔离。裁剪必须重放保留输入，
不能从矩阵状态逆推，也不能仅更改长度。提交必须在整次调用成功后发生。PolicySession 的整次决策和 teacher-forcing
评价中的临时预测分支使用状态引用事务快照；异常或丢弃分支直接恢复，避免因持续
执行错误导致回滚重放再失败，也避免每个评价动作重放全部历史。事务期间至多
额外保留一份调用前矩阵状态，不保存逐 token 的矩阵快照。
架构元数据记录算法、归一化、门、位置、局部混合与内部形状；在线状态不写入权重。
