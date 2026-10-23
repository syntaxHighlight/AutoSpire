# 连续存储与 cu_seqlens 的 GDN-2 Trace

2026-10-23，实施准备。用户确定采用连续有效序列加逻辑边界的设计；本轮不修改生产实现。保持 ADR 0008/0009 的因果、状态、层数、共享循环和联合监督语义。

## 目标与边界

- GDN-2 训练将各条有效 Trace 连续存放；输入为 [1, token_capacity, D]，cu_seqlens 描述各轨迹起止。总 token、序列及 chunk 描述符采用容量分桶；真实边界为运行时数据。
- 单条轨迹的 Scene/完整 Action 交替及原顺序不变，终局仍不占位置。容量限制不截断轨迹。
- 各序列的递归状态独立，初末状态为 [sequence_capacity,H,Dk,Dv]，无效序列槽不参与损失或状态传播；每独立层、每次共享循环保持独立状态。
- 先贯通 GDN-2 packed 路径。SDPA 继续原有因果及 padding 语义；不静默改为非因果 flat 序列，不让 MPS 回退 CPU。
- 不以 Python 逐段调用 dense GDN-2 代替真正 packed MPS 实现。CPU 逐段参考可用于独立验收。

## 分段内核

- 每段单独从其起点切 chunk，使用分桶容量的描述符表，记录 segment、起点、有效长度。补齐描述符使用明确无效标记。
- 衰减前缀、块内三角系统、WY 局部量不得跨段；状态前扫和反扫按 segment/head 独立执行。
- kernel 特化由物理容量及固定内部维度决定，不按段界值重新编译。任务表构建不从设备读回 Python 以决定实际段长。
- 初末状态参与 autograd，支持 output-only、state-only 和联合损失；反向输入与初始态梯度跨段隔离。
- 规划所有前后向工作区生命周期及 checkpoint 重算，不额外保存逐 token 完整矩阵状态。

## 主干与策略接口

- 连续布局贯穿投影、prepare、WY、门控和 FFN；不要每层重新还原 [B,Tmax,D] 又重新打包。
- cu_seqlens/任务描述贯穿 non-reentrant loop checkpoint。最终 Trace 输出通过还原索引满足现有 query 的 (batch,position) 定位；还原张量也使用明确容量及 mask。
- 保留 dense gdn2(..., padding=...) 入口的行为，包括内部 gap。新增训练适配从有效行构造 packed 序列；不能将真实观察的缺失值当 padding 删除。
- 在线 incremental 作为单段执行，保持 append、任意 crop 重放、事务回滚、权重/设备/精度校验。缓存不持久化，不与训练批次状态共享。
- 本次不改变模型可训练参数、权重格式或预处理数据。执行元数据/分析工具准确记录实际布局；不借此引入新模型后端。

## 验收

- 单段、多个不同长度、空段、容量尾部、跨 chunk 尾块以及非等长 key/value 维度。
- packed 与逐条独立参考的输出、各段最终状态、输入/初始态/全部参数梯度一致或在既定精度容差内。
- 改变任一段不影响其它段输出与状态；跨段梯度为零。输出、state-only 及联合损失均覆盖。
- checkpoint 开关、循环/层数、CPU/MPS FP32/BF16 定向检查；线上 cache 回归及 SDPA 原检查通过。
- 同一容量签名内改变实际分段长度，验证对应内核复用；分开报告缓存、活跃张量、工作区峰值和进程内存。
- 固定真实更新对照后才报告收益；原生算子局部计时不代表端到端吞吐。

主要文件：src/policy/gdn2{,_layout,_reference,_tilelang,_trace}.py、src/policy/scene_trace.py，以及训练资源分析和模型图工具的相应消费者。

## 本轮整合说明

2026-10-23：本任务由[模型输入与计算路径改造](../model-input-compute/spec.md)引用，保留既有01／02／03任务和依赖，不重复实现。水晶球专用编码后仍为每个真实决策产生一个Scene与一个完整Action位置；内部工具／坐标选择不进入cu_seqlens作额外历史位置。本任务“不改参数／权重格式”的范围仅指packed执行本身；与新输入架构整合时，在固定新架构权重下验证dense／packed等价，不把整体输入架构的版本更新误判为本任务违规。用户后续调参不作为本任务验收前置条件。
