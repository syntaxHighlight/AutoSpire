# Scene 关系输入与 attention 验证

2026-10-24，对应 [ADR 0012](../adr/0012-scene-relations-and-attention.md)。

本页保留各轮实验记录。后续深入诊断见文末：此前的形状覆盖不足，而且
`prefer_metal` 会显著影响编译后的公共 Linear 路径，不能把完整栈差距全部归因于 attention。
最新实施结果见「SIMD 行归约优化」：保留该候选并关闭示例配置的强制 Metal 选项，
`auto` 仍选择 SDPA。

## 行为与兼容性

移除可学习的关系 attention bias；候选标记、卡牌内容集合及地图出边在全局交互前进入主体输入。
`choice_in` 不再进入学习表示，`owned_by` 仍不编码。只有非候选、且完整合法动作空间没有独立引用的内容卡牌才折叠进所属主体。
原始观察、关系数据与数组缓存保持原格式。新权重采用 `scene-trace-v10`，训练检查点采用
`scene-trace-training-v8`，旧权重和优化器状态不自动迁移。

`runtime.scene_attention` 可选 `auto`、`sdpa`、`tilelang`。后端是执行配置，不属于权重结构；
切换后会重建已启用的编译包装。SDPA 支持现有设备；显式 TileLang 要求 MPS、FP32/BF16、
head width 不大于 64，不会在内核错误后静默退回 SDPA。依赖复用现有 `gdn2` extra。

## 初次实现的验证范围

- 关系测试覆盖完整合法引用、附件先聚合、卡包和商店内容、地图方向与坐标、ref 重命名和排列不变性，以及内容字段的梯度。
- 层级对照验证显式 QKV 路径与原 Transformer 层的有效位置输出及参数梯度，覆盖 FP32 和 BF16。
- MPS 公共策略用例开启 BF16、checkpoint 和 Scene/action encoder/query head 编译，实际执行优化器更新，再进行批量合法动作解码。
- 初次实现的 attention 专项 19 项、层级与公共策略集成 4 项，共 23 passed；变更核心的 Ruff、严格 mypy 和差异空白检查通过。
- 核心编码、策略和相关评估测试：782 passed、191 skipped；相关训练测试：242 passed；预处理：260 passed；数据加载：11 passed。这些是分组运行结果，不与其他定向复测累加。
- 本次未做长程训练质量评估，也未将内核耗时等同于含模拟器、数据加载和优化器的训练吞吐。

## 首轮测量（继续调优前）

硬件为 Apple M4 Pro，macOS 27.0.1、PyTorch 2.14.1、TileLang 0.1.15。
使用 `scripts/benchmark_scene_attention.py`，同一组权重和输入对照两种后端，BF16、4 heads、
每头宽度 32；Scene 交互栈 为 6 层、重复 4 次。训练测量包含前后向与 checkpoint，编译按场景注明。
每次计时前后同步 MPS，报告预热后的中位数；首次调用单列，保留磁盘编译缓存，不能解释为空缓存冷启动。
GPU 工作串行执行，未控制其他系统负载；短样本只用于本机后端选择，不宣称跨硬件普遍加速。

初版 FP32 矩阵路径的[原始对照](evidence/scene-attention-2026-10-24.json)保留用于记录优化起点；
它不代表后续 BF16 内核的性能或精度。分块实现不保存全局 N×N attention 中间量，但本次未测得设备峰值内存，
不能把算法空间分析当作实测内存下降。

首轮 BF16 内核保留 BF16 矩阵操作数，softmax、行统计、矩阵累加采用 FP32；
反向的固定操作数与 dQ 的 delta 归约移到分块循环外。Scene 交互栈、B=2、N=128、
开启编译的[首轮对照](evidence/scene-attention-bf16-2026-10-24.json)如下（毫秒，预热后中位数）：

| 路径 | SDPA | TileLang |
| --- | ---: | ---: |
| 推理 | 5.795 | 8.023 |
| 前后向，含 checkpoint | 26.610 | 28.532 |

仅换 BF16 的前一轮 TileLang 前后向为 30.611 ms，不变量外提并修复行统计后本轮观测为 28.532 ms；
这是分次短样本对照，未严格控制系统负载。该轮 TileLang 仍比同轮 SDPA 慢约 7.2%，
因此 `auto` 继续选择 SDPA。未据此推断 TileLang 的性能上限，也未证明 BF16 对 GDN-2 无益。
剩余候选优化为 QKV 打包、行归约与重缩放并行化、tile 尺寸；本轮没有继续实现。

相对于同权重 SDPA，24 次层执行后的 TileLang 训练输出 relative RMS 为 0.00753，
参数梯度中最大 relative RMS 为 0.01375，均有限。误差来自不同低精度运算路径，
不能把该单一样本当作所有输入的误差上限或训练质量结论。

专项还修复了极负有限 score 的 online-softmax 初值与 Metal FMA 换序问题，增加单 token
输出与 dV 回归。反向保存每行最大值和分母两列 FP32 统计，避免巨大相同 score 下
单个 LSE 丢失 log(sum) 后导致 dV 翻倍；两列统计仍为线性空间，并升级自定义算子 ABI。
显式边界保护下局部禁用 TileLang 的重复 bounds legalization，
以避开 BF16 零值分支生成错误；没有改变其他内核的编译配置。
已检查 D=17 的前向、dQ、dKV 生成 Metal 源码，张量读取及统计读写均保留显式边界条件。

## 参考与适用边界

[FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf) 的参考重点是在线 softmax、
反向重算，以及减少非矩阵计算和共享内存通信。当前实现采用这些算法原则，未照搬 CUDA 的 tile 尺寸或 warp 调度。
本项目 [GDN-2 验证记录](gdn2-tilelang.md)提供了 Metal packing、显式同步与编译器适配经验；
GDN-2 的现有核心仍为 FP32，不能据此证明 BF16 在本硬件没有收益，也不属于本轮修改范围。

[PyTorch #179294](https://github.com/pytorch/pytorch/issues/179294)记录 MPS 缺少专用 SDPA 反向的问题。
当前 [v2.14.1 的分派源码](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/transformers/attention.cpp)
在 MPS 无梯度路径选择专用实现，需要梯度时走通用 math。因此训练和推理要分别测量；
上游问题存在也不代表当前自定义内核一定更快。

## 后续调优的测量方法

同日继续调优时，基准增加三轮比较，并在相邻轮次交换后端执行顺序。每轮重新使用同一
seed 的权重与输入，分别记录首次执行和预热后的中位数；汇总每轮配对的 SDPA/TileLang
速度比。小于 1 表示 TileLang 较慢。数值检查在每个 case 的计时后执行，设备计时不混入
读回与诊断采集。

复现入口（要求训练速度比至少为 1，否则以非零状态退出，但仍保存完整结果）：

```sh
PYTHONPATH=src uv run --project . --extra gdn2 python scripts/benchmark_scene_attention.py \
  --mode scene --batch 2 --lengths 128 --compile-scene \
  --warmup 3 --steps 7 --rounds 3 --min-scene-speedup 1 \
  --output /tmp/scene-attention-comparison.json
```

修改前该入口确认为失败：B2/N128 的三轮速度比分别为 0.833、0.871、0.919，中位数
0.871；两后端耗时中位数为 SDPA 25.449 ms、TileLang 29.234 ms。
此门槛仅用于本机调优反馈，不作为跨硬件 CI 的性能断言。

### 已完成的候选筛选

- **直接读取 QKV strides**：取消复制后，B2/N128 训练耗时反而达到约 39.8 ms。
  编译路径确认没有触发复制兜底；只将 head 数变为编译常量、消除动态整数索引后，
  单轮降至约 28.9 ms，但仍没有稳定超过连续布局，已撤回该 attention 读取路径。
- **增大 tile**：相邻轮次反序、每轮批量提交 20 次的 native 阶段筛选中，16×32、
  32×32 均未超过 16×16，尤其 B8 反向更慢，保留 16×16。这是 native 阶段比较，
  不能与逐次同步计时相加，也不能直接等同于整栈收益。
- **融合反向调用**：将 dQ、dK/dV 的线程组放进一次 shader 调用；分支在整组内一致，
  输出区域独占，无原子加。同时将重缩放写入并行化。B2/N128 三轮交错比较得到
  TileLang 27.316 ms、SDPA 26.045 ms，配对速度比中位数 0.947。相对修改前约
  29.234 ms 有改善，但仍未超过 SDPA；没有单独证明重缩放改动的收益。
- **通用并行归约**：当前 TileLang 0.1.15 的 Metal 目标没有注册 `T.reduce_max/sum`
  实现，小探针明确失败；这不是 Metal 硬件不支持归约的结论，本轮未引入手写 SIMD 旁路。
- **独立多输出 packing**：实际 Inductor 缓存证实 QKV 是三次独立复制，valid 展开
  另一次。合为一个 packing shader 的版本额外增加了一次自定义算子分派，整栈没有收益：
  B2/N128 TileLang 27.407 ms、SDPA 25.935 ms。不能单凭 shader 调用次数判断整栈性能。
- **将 packing 收进 attention 分派边界**：复用同一次自定义算子调用，辅助 workspace
  供反向保存，26 项正确性测试通过；但三轮比较仍没有收益，TileLang 29.815 ms、
  SDPA 26.287 ms，速度比中位数 0.886。因此两种 packing 方案均撤回生产路径，
  保留较快的连续输入、单次反向调用方案。未据此断言具体哪一项分派或内存开销占主导。

### 继续调优后的结果

生产保留固定 16×16 分块、并行重缩放、单次 dQ/dK/dV 反向 shader 调用；直接 strides
读取、两种 packing 及未取胜的大 tile 均不作为生产路径。阶段计时、各候选和最终结果保存在
[调优证据](evidence/scene-attention-tuning-2026-10-24.json)。

| Batch / 长度 | 轮数 | SDPA 前后向 ms | TileLang 前后向 ms | 配对速度比中位数 |
| --- | ---: | ---: | ---: | ---: |
| 2 / 32 | 1 | 25.899 | 26.033 | 0.995 |
| 2 / 128 | 3 | 28.601 | 30.063 | 0.956 |
| 8 / 128 | 3 | 39.922 | 44.586 | 0.903 |
| 2 / 512 | 1 | 60.168 | 80.302 | 0.749 |

所有案例均未超过同轮 SDPA，推理速度比也仅为 0.452–0.824，`auto` 仍选 SDPA。
B2/N128 相对 SDPA 的配对速度比从基线 0.871 提高至 0.956，差距缩小；各阶段系统负载
有变化，不跨阶段直接用绝对毫秒数计算提升。N32 与 N512 只有单轮，属于范围检查，
不将它们视为稳定的跨形状性能保证，也不声称长序列必然有利于该内核。

最终四组输入的输出与梯度均有限，训练输出 relative RMS 最大为 0.00823，参数梯度
relative RMS 最大为 0.01375；未做长程训练质量试验。这些误差不构成任意输入的上限。

计时结束后，仅删除未使用的候选 tile 参数和非融合分支，固定为本次测量的 16×16
融合路径；功能复验与计时分开。证据分别保存测量版与交付版源码哈希，没有把删除死分支
后的代码冒称为另一次完整性能测量。

最终清理后复验：22 项算子测试、4 项集成测试，共 **26 passed**；Ruff、严格 mypy 和
差异空白检查通过。新增覆盖包括 packed-QKV、非整块 N33、编译、checkpoint、保留图
反向组合下的原始 packed 叶子梯度。无收益实验的临时源码和过期日志已清理。

## 代表性与后端核对

后续核对发现，上述四组形状遗漏了主要训练负载，不能据此评价所有实际训练组。
以当前关系布局重新抽取 32 条轨迹，按当前默认训练计划形成 6 个微批，再调用真实
`_scene_batches` 与 `_scene_batch_width`，得到 14990 个普通 Scene、471 个普通分组；
另有 15 个水晶 Scene，不包含在以下普通分组比例中。

| 普通 Scene 分组 | 组数 | 占比 |
| --- | ---: | ---: |
| B32/N64 | 232 | 49.26% |
| B32/N96 | 170 | 36.09% |
| B32/N32 | 37 | 7.86% |
| B32/N128 | 27 | 5.73% |

B32 共占普通分组 98.94%。未补齐长度（含 4 个摘要）p50=58、p95=99、p99=113；
token padding 约 21.92%，attention cells padding 约 37.03%。这是固定 seed 的 32 轨迹
样本，不是完整 epoch；[分布证据](evidence/scene-training-shapes-2026-10-24.json)保留索引、
采样轨迹与源码哈希。主力基准应至少覆盖 B32/N64、B32/N96，并保留真实 padding 和尾组。

实际 Inductor 缓存也证实 SDPA 训练已使用生成的 MSL：QK/PV 保留外部 BMM，mask、
softmax 与全 mask 归零融合；反向的 softmax VJP 也有融合。推理调用原生
`aten._scaled_dot_product_attention_math_for_mps`，不能只用训练 math 路径描述推理。
外部 BMM/原生 SDPA 的内部具体 shader 与耗时不能仅从这些缓存确定。

另一个方法缺口是：此前基准脚本没有显式应用训练 YAML 中的 `prefer_metal: true`，
也未记录 MPS 环境变量；此前结果不证明与生产训练的矩阵乘法后端完全一致。
脚本现已记录相关环境变量，主力形状补测在全新进程显式设置
`PYTORCH_MPS_PREFER_METAL=1`，并移除 fast-math/fallback 标志，与当前训练配置一致。

对这两个主力形状的三轮交错[补测](evidence/scene-attention-training-shapes-2026-10-24.json)：

| 形状 | SDPA 前后向 ms | TileLang 前后向 ms | 配对速度比中位数 |
| --- | ---: | ---: | ---: |
| B32/N64 | 147.472 | 147.924 | 0.991 |
| B32/N96 | 216.222 | 221.123 | 0.978 |

推理速度比相应为 0.862、0.823。主力训练形状接近持平，但仍没有稳定优势；本次没有
改变内核或默认选择。数据为规模对齐的合成张量，mask 仍由基准生成，尚未逐组回放真实
padding。环境条件已改变，不能拿这些绝对耗时与前面不同环境、不同形状的结果直接比较。
这两组覆盖样本普通分组的约 85%，不是全部训练/推理负载。

## 深入诊断：负载、编译路径与内核结构

本轮只增加诊断工具和证据，未修改生产内核或配置。正式计时不启用 profiler/Event，
各环境使用独立进程，GPU 工作串行。交互栈仍为 6 层 × 4 次、BF16 AMP、FP32 参数，
训练含 checkpoint 与反向，不含优化器、主体编码、Trace 或模拟器。
[逐轮测量证据](evidence/scene-deep-diagnosis-2026-10-24.json)保留环境、有效长度、
源码哈希及各次样本；实测输入值仍为同种子的合成张量，真实的是长度和 padding。

### 真实输入覆盖

`scripts/benchmarks/scene_workloads.py` 按生产分组流程重建真实有效长度与 padding。
首个 32 轨迹样本共 473 组：471 个普通组，另有 B6/N10、B9/N11 两个水晶组。
保存所有组及 16 个代表组，分别提供调用次数权重与 attention cells 权重；
额外 B1/N10 探针权重为零，不计入真实分布。
[真实有效长度清单](evidence/scene-real-workloads-2026-10-24.json)可直接作为诊断脚本输入。

另取不重叠的 32 轨迹验证，B32 占普通组 99.10%，N64/N96 合计 87.16%，
与首样本 85.35% 接近；N128 占比从 5.73% 降到 0.30%，尾部分布仍不稳定。
这是轨迹均匀采样后在样本内重建微批，不代表完整 epoch 或在线推理队列。
主要计时使用 N64/N96 的中等 padding 代表组；生成更多代表组不等于全部完成性能测量。

### 公共矩阵路径比 attention 替换更值得先处理

相同真实 mask、种子及编译设置下，首次完整栈对照如下，单位 ms：

| 工作负载 | `prefer_metal` 未设置 | `prefer_metal=1` | 耗时倍数 |
| --- | ---: | ---: | ---: |
| B32/N64 SDPA 推理 | 11.795 | 31.981 | 2.71 |
| B32/N64 SDPA 前后向 | 67.333 | 146.658 | 2.18 |
| B32/N64 TileLang 前后向 | 67.457 | 148.832 | 2.21 |
| B32/N96 SDPA 推理 | 15.253 | 46.253 | 3.03 |
| B32/N96 SDPA 前后向 | 96.184 | 220.641 | 2.29 |
| B32/N96 TileLang 前后向 | 100.195 | 221.737 | 2.21 |

独立算子进一步定位：N96 的 BF16 eager `F.linear` 未退化，但显式 `torch.mm`
与 compiled Linear 明显退化；FP32 参数在 BF16 autocast 下的 compiled QKV、FFN
也复现。两种 attention 后端共同受影响，不能解释为 TileLang 独有开销。

把两种环境的进程顺序反过来后，SDPA 前后向仍为 N64 的 69.585/147.969 ms、
N96 的 97.532/218.105 ms（未设置/开启），对应 2.13/2.24 倍；TileLang 为
67.166/155.828 ms、100.360/221.236 ms。反序短复测排除了测试顺序作为主要解释，
但并非温度和外部系统负载完全受控的实验。

当前安装的 PyTorch Git 提交中，`use_metal_mm` 按环境变量是否存在选择强制 Metal
路径，并将结果缓存为进程静态值。未设置变量和设置字符串 `0` 不等价；本项目 runtime
已正确通过删除变量实现 `false`，无需修复这段逻辑。
[固定版本源码](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/mps/operations/LinearAlgebra.mm#L497)
说明该开关选择矩阵实现，不是启用或关闭 GPU。

单独的有界 OP_STATS 诊断进一步确认：eager 两边均调用 `mps_linear`；compiled
`F.linear` 的缓存产物调用 `extern_kernels.mm`，未设置变量时统计为 graph 类
`mm_out_mps_impl`，开启后变为 kernel 类 `matmul`。证据文件保留最小日志片段；
采集时延不混入正式计时。源码选择、显式 mm 微测与完整栈反序复测相互支持。

### 独立 attention 与完整栈的结论不同

未强制 Metal，真实中等 padding、packed-QKV、BF16，两个顺序相反轮次的中位数，
下表为前后向 ms：

| 形状 | eager SDPA | eager TileLang | compiled SDPA | compiled TileLang |
| --- | ---: | ---: | ---: | ---: |
| B32/N64 | 1.213 | 0.688 | 1.077 | 1.144 |
| B32/N96 | 1.715 | 1.025 | 1.460 | 1.432 |

TileLang 对 eager 前后向有局部优势，compiled 下接近持平；本轮独立推理均为 SDPA
较快。N64 的轮次波动较大，不能依据小差值选择赢家。完整栈还包含公共 Linear、
归一化、残差及 checkpoint，不能把这个单算子速度比乘到训练吞吐上。

独立 attention 初次编译把 head count/width 也视为动态，遇到 MetalExprPrinter 的
FloatPow 限制；诊断脚本改为固定架构 H4/D32，仅保留 B/N 动态。生产完整栈没有遇到
这个问题。本轮没有把它当作生产故障，也没有据此放宽生产编译要求。

### 手写内核仍有明确的优化候选

生成的 MSL 确认 TileLang 使用 BF16 simdgroup 矩阵操作数与 FP32 累加，
并非因操作数意外转成 FP32 才慢。但这只确认编译表示，不证明硬件吞吐已充分利用。

- 当前 16×16、D32 前向，每个 K tile 有 8 次 threadgroup barrier，N64/N96
  分别循环 4/6 次。softmax 行阶段仅 16/128 个线程执行串行行归约。
- 两处 GEMM 完成后、shared store 前的 barrier 是最小候选：结果为各 simdgroup
  私有 fragment，生成代码中的输出 shared 区域与仍读取的输入不重叠；store 后的
  barrier 必须保留。候选将每块 8 次减至 6 次，尚未实施或测得收益。
- 下一候选是在 FP32 fragment 内 scale 后写 FP32 shared，再同步；保留极负分数
  所需的物化边界。需重新检查 lowering、共享内存别名和极端分数测试，不能直接删同步。
- simdgroup 行归约需要重新安排线程职责，不能把包含整组 barrier 的归约工具直接放入
  当前仅部分线程执行的分支。其潜力存在，但改动与验证面更大。
- 当前 backward 重算分数及概率，dQ 与 dKV 两半合计 7 次分块 GEMM；保存概率的
  dense backward 通常对应 4 次。B32/H4 下，两个 FP32 N×N 矩阵仅为 N64 的 4 MiB、
  N96 的 9 MiB。短序列上，减少全局中间量未必抵得过重算与同步成本。

上述判断区分了源码事实与待测候选，没有把 barrier 数、MSL 语言相同或理论内存量
直接当作速度结论。SDPA 的编译训练路径也已融合 mask/softmax，不能以未融合 eager
实现的成本估计它；原生推理路径还需单独比较。

精度也要分开解释：默认 math SDPA 对 BF16 QKV 使用 FP32 中间计算，而当前 TileLang
保留 BF16 矩阵操作数与 FP32 累加。两者已不是逐位相同的精度契约；BF16 输入标签
不能代替实际 lowering 检查。本轮没有改变全局低精度 math SDPA 开关。
[math SDPA 实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/transformers/attention.cpp)

### 计时解释边界

N96 预打包输入的阶段探针，前向预分配 shader 调用约 0.222 ms，含分配的 native
wrapper 约 0.230 ms，custom-op 约 0.262 ms；预分配 backward 约 0.527 ms。
这些是批量调用的同步 wall time，不是 GPU 硬件计时。不同阶段独立测量，不能把相减值
当作完整栈中的精确占比；但仅移除 Python/custom-op 包装不足以解释整个前向耗时。

未强制 Metal 的单轮 eager 栈中，SDPA N64/N96 前后向为 91.737/120.434 ms，
TileLang 为 70.592/94.256 ms。与本轮 compiled 栈结果对照，SDPA 明显从编译中获益，
TileLang 则未表现出一致收益。这是不同批次的探索性比较，不作为稳定加速比例；
后续应把「是否编译」与「attention 后端」作为两个独立选择验证。

诊断脚本记录批量提交后一次同步的 wall time、提交 wall time、提交线程 CPU time。
这些不是可相加的 GPU/CPU 占比：后台编码、阻塞及异步执行都会影响它们。
MPS Event 的实现使用 shared-event listener 的完成时间戳，record 还会结束 kernel
coalescing，不能据此宣称纯 GPU 内核耗时或用相减得到框架开销。
[Event 实现](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/mps/MPSEvent.mm)
仅支持其作为单独的诊断信号。

### 后续实验优先级

1. 先用 `prefer_metal: false` 作为当前机器的候选配置，做真实训练步与评估吞吐对照。
   当前证据足以反对默认认为 `true` 更快，但尚未测完整训练吞吐或长期训练质量。
2. 固定公共矩阵后端后，单独验证删除两处同步，再验证 fragment scale；每次仅改一个
   因素，保留极端分数、全 padding、非整块、packed-QKV、梯度和 checkpoint 验证。
3. 若同步优化仍不足，比较 simdgroup 行归约，以及针对 N64/N96 的短序列方案。
   可以研究减少在线 softmax 更新或保存概率、减少 backward 重算的代价，不能只沿着
   长序列 Flash Attention 的无二次中间量目标调大 tile；此前更大 tile 已出现负收益。
4. 以真实组权重汇总耗时，并分别评估 eager/compiled、推理/训练；尾组与在线 batch
   需要独立覆盖。只有完整交互栈及实际训练步有稳定收益时才改变自动选择。

本轮没有重新测量 GDN-2；关于公共 Linear 的发现值得在那里验证，但不能将 Scene
attention 的同步计数、重算代价或速度结论直接套用到递推内核。

复测主力形状可使用以下命令，再以全新进程改为 `--prefer-metal 1` 做对照。
运行需要本机 MPS；两个进程必须串行，避免竞争 GPU。

```sh
PYTHONPATH=src uv run --project . python scripts/benchmarks/scene_attention_profile.py \
  --mode stack --compiled compiled --prefer-metal unset \
  --manifest docs/validation/evidence/scene-real-workloads-2026-10-24.json \
  --ids ordinary-b32-n64-medium ordinary-b32-n96-medium \
  --warmup 3 --rounds 2 --samples 3 --burst 1 --output /tmp/scene-stack-recheck.json
```

新增两份诊断脚本通过 Ruff、`MYPYPATH=src` 下的严格 mypy；证据 JSON 可解析，
代表组两类权重分别合计为 1，mask 长度与 batch 一致。未修改生产实现，因此本轮
未重跑已有 26 项内核/集成测试；后续实施同步或计算路径变更时必须重新验证。

## SIMD 行归约优化

本轮按上述路线逐项实验。示例训练配置的 `runtime.mps.prefer_metal` 改为 `false`，
保持 BF16、编译及其余配置。所有 GPU 实验串行，明确移除 prefer-metal、fast-math、
fallback 环境变量；旧版指本轮起点的 TileLang 内核，不是 Git HEAD。

### 候选与保留决定

| 候选 | N64 原生前向 / 前后向速度比 | N96 原生前向 / 前后向速度比 | 决定 |
| --- | ---: | ---: | --- |
| 删除两处 GEMM 后、shared store 前同步 | 0.999 / 1.004 | 1.010 / 1.001 | 噪声级，撤回 |
| fragment 内 FP32 scale 后物化 | 1.021 / 1.010 | 1.017 / 1.001 | 收益不足，撤回 |
| 独立 SIMD 行归约 | 1.427 / 1.106 | 1.511 / 1.124 | 保留 |

速度比为旧版耗时除以候选耗时；预分配原生前后向测量采用同进程 5 轮交错，
每轮 7 个样本、每样本 30 次调用，最后同步。未把 wall time 解释为纯 GPU 时间。
删除同步候选未通过本轮原生性能门槛，SIMD 候选通过：两个主力形状前向至少 1.20 倍、
前后向至少 1.05 倍。该门槛用于本轮候选筛选，不作为跨设备保证或 CI 时间断言。

fragment scale 的直接 TileLang 表达曾生成非法 Metal 矩阵类型乘标量代码；局部 MSL
helper 绕过后通过 22 项测试，但前后向收益仍不足。该变通及其他未保留代码均不进入
生产实现。最终候选直接从原始内核改行归约，不依赖这两个候选。

保留方案用 `T.import_source` / `T.call_extern` 调用 Metal `simd_max`、`simd_sum`，
128 个线程分成四个完整 SIMD 组，四轮覆盖 16 行。每行的 16 个非 key lane 使用中性值，
所有 lane 都参与归约；只由 lane 0 更新行统计。原有八处整组同步、FP32 shared scale
物化、BF16 概率存储及 backward 不变。概率求和使用 FP32 寄存器值，未先转 BF16。

### 完整交互栈与扩展形状

完整栈仍为 6 层 × 4 次、compiled、BF16 AMP、训练 checkpoint。同一 TileLang 模型与
编译图通过 opaque custom-op 调用旧/新 native 内核；SDPA 使用相同种子和输入的独立
模型。三种路径在同进程交错运行 3 轮，每轮 5 次同步计时，预热不计入。

| 主力形状 | 推理相对旧版速度比 | 训练相对旧版速度比 | 训练相对 SDPA 速度比 |
| --- | ---: | ---: | ---: |
| B32/N64 | 1.044 | 1.021 | 1.010 |
| B32/N96 | 1.086 | 1.037 | 0.990 |

表中为逐轮配对比值的中位数，三轮训练对照均改善；完整栈收益低于单个前向内核，
不能把 1.43–1.51 倍外推到模型或游戏吞吐。相对 SDPA 的推理速度比仍仅 0.714/0.667，
训练接近持平，因此 `auto` 不变。

真实 low/high padding 的原生前后向速度比：N64 为 1.099/1.095，N96 为 1.132/1.123；
B32/N32、B32/N128、B31/N160 约 1.11–1.12。水晶 B6/N10 接近持平、B9/N11 约 1.058。
扩展覆盖仅为原生算子对照，不能冒称所有形状均完成完整栈测量；未见稳定退化。

独立审查核对了生成 MSL 的行/线程唯一映射、全组归约、尾部 bounds、全 mask、
FP32 概率求和、shared 区域不重叠及统计更新后的同步，无阻断问题。树形归约改变
浮点求和顺序，仍依赖当前 32-lane SIMD 与固定版本 TileLang lowering；不要求逐位一致。
未修改模型结构、权重格式或公开 attention 接口，也未实施专用 Linear 或 GDN-2 改动。

[本轮完整证据](evidence/scene-attention-simd-2026-10-24.json)保留起点源码、候选差异、
临时比较程序、精确命令、逐轮样本与源码哈希；测量版到交付版仅注释不同，单独记录。
最终 26 项算子/集成测试通过（45.72 秒），包含 FP32/BF16、非整块、全 mask、极负
并列分数、packed 输入梯度、编译/checkpoint、真实优化器更新与批量合法解码。
配置与运行时 44 项测试通过；Ruff、严格 mypy、差异空白检查通过。
归档并校验最终源码哈希后，已清理本轮独占临时目录；未触碰全局编译缓存或用户日志。
未做完整训练吞吐或长期训练质量实验。

## 专用 Linear 有界原型

后续按请求测试专用 Linear，未修改生产实现。原型以 TileLang `T.gemm` 生成真实
simdgroup 矩阵运算，BF16 操作数、FP32 累加，比较 16/32 输出分块及一个 split-K=4
权重梯度候选。测试主力 M=32×64=2048、M=32×96=3072，全部无 bias：
QKV 128→384、输出投影 128→128、FFN gate/value 各 128→344、down 344→128。
gate/value 共用相同形状测量，不将两次实际投影算作一次。

### 公平比较与正确性

纯 BF16 GEMM 的 forward、dX、dW 单独计时，另测带 FP32 master 参数的完整层。
完整层包含权重转换、分配、必要的连续化、autograd 与梯度转换；dW 先舍入为 BF16
再转成 FP32 master 梯度，保持现有 AMP 边界。训练前向开启 autocast、反向显式关闭；
编译沿用生产 `compile_training_function`，未放宽精度或使用 fast math。

完整层比较 eager/compiled Torch 与 eager/compiled 原型，以及每调用独立 autocast
和共享外层 autocast 两种作用域。原型将 master 转换放在 custom-op 内，未实现普通
Torch Linear 的 autocast 权重缓存。因此外层作用域结果描述当前封装的实际成本，
不能把全部差距归因于矩阵算法；本轮没有实现跨 Scene loop 的权重转换复用。

原型初版非整块 K/N=344 的生成代码出现先读取后 mask 的越界访问，数值正确也不足
以接受；已改为分支内读取，并核对生成 MSL。旧 `gemm.json` 测量作废，结论只使用
修复后的 `gemm-safe.json` 及其完整层对照。outer AMP 初版反向作用域亦在正式完整层
测量前修正。检查覆盖 FP32 随机 master、M17、344 尾部及非连续输入/输出梯度，
最终独立审查无未解决的阻断问题。

### 结果与选择

纯 GEMM 的输出投影有局部优势：前向约 1.26–1.36 倍、dX 约 1.08–1.30 倍，
dW 约 0.97–1.10 倍。QKV/FFN up 的 dW 速度比仅约 0.54–0.63；split-K=4
增加了中间缓冲和归约调用，未解决这个瓶颈。

共享外层 autocast 的完整层前后向结果如下。速度比为测得的较快 Torch 方案耗时
除以较快原型方案耗时，均从 eager/compiled 中选取；大于 1 才表示原型更快。
这是独立完整层比较，不等同于完整 Scene 编译图的收益。

| 投影 | M2048 速度比 | M3072 速度比 |
| --- | ---: | ---: |
| QKV 128→384 | 0.708 | 0.668 |
| 输出投影 128→128 | 0.958 | 0.869 |
| FFN gate/value 128→344 | 0.648 | 0.618 |
| FFN down 344→128 | 0.764 | 0.678 |

只比较 compiled 对 compiled，输出投影初轮约为 1.057/1.006，未体现跨主力形状的
稳定优势。其余投影的权重梯度劣势也不能由单次前向加速抵消。当前结论为不接入生产，
并未据此声称所有专用 Linear 或 GEMM+激活融合都不可能更快。

对最有希望的输出投影进行了独立反序确认，outer 训练速度比为 0.933/0.876，
仍未超过较快现有方案。另加预转换权重辅助对照：只在计时前将 master 转 BF16 一次，
custom-op 接收 BF16 权重，梯度仍经 cast 回传 FP32 master；不跨优化器更新保存权重副本。
该辅助排除了重复权重转换，却仍未超过较快现有实现：训练 0.963/0.912，
推理 0.962/0.927。它不是完整生产训练成本，不能拿来宣称已实现安全的参数转换缓存；
结果说明重复转换也不是当前原型差距的唯一原因。

由于没有稳定完整层收益，本轮未进入完整 Scene 栈替换实验，生产 Linear、配置与
公开接口保持本轮开始时的状态。未测 GEMM 与激活融合、更多 tile 搜索或长期训练。

[Linear 试验证据](evidence/scene-linear-probe-2026-10-24.json)包含有效逐轮结果、所有
原型与比较程序源码、哈希、精确命令、代表生成 MSL、被排除尝试及复现说明。
纯 GEMM 对照 CPU FP32 计算后舍入 BF16；完整层输出、dX、master dW 对照 eager Torch，
M17 非连续用例也对照 CPU。保留测量的数值断言全部通过且结果有限，记录的最大
relative RMS 约 9.15e-5、最大绝对误差 1.0（随机矩阵规模相关）；这不是任意输入误差上限。
独立源码与生成代码审查无剩余阻断项。归档后核对六份内嵌源码哈希，并清理了本轮
独占临时目录，没有保留未接入生产的实验模块，也没有改动全局缓存或用户日志。
