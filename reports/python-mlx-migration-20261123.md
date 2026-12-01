# Python MLX 迁移验收记录

2026-11-23 · Apple Silicon · CPython 3.14.10t · MLX 0.32.4

Python 已通过真实 C# 引擎采集、诊断归档冷读、训练提交、恢复和留出评估。正式切换还取决于 48 局吞吐、热轮行为审计和完整 Muon 更新的差异。 [迁移规格](../specs/python-mlx-migration-20261123.md)

## 固定输入

Swift 和 Python 使用同一组冻结权重、8 局、494 个策略决策和 494 个差分标签。同步剖析使用与无同步在线吞吐各自对应的证据。 [固定输入身份](../.local/python-mlx-migration/swift-reference/fixed-input.json) · [固定数值与设备对照](../.local/python-mlx-migration/fixed-variants.log)

| 检查 | 结果 |
|---|---:|
| FP32 25 步批量与增量完整动作 logP 最大误差 | 2.38×10⁻⁷ |
| BF16 冻结组完整动作 logP 最大误差 | 0.00134，验收门槛 0.005 |
| 126 个参数数组的梯度相对 L2 误差 | 0.286% |
| 端到端 AdamW / Muon 更新相对 L2 误差 | 1.81% / 30.21% |
| 给两种优化器同一份 Swift 梯度时的 AdamW / Muon 更新相对 L2 误差 | 6.45×10⁻⁶ / 1.49×10⁻⁵ |

Muon 更新差异集中在 GRU 循环权重的正交化。该矩阵的原始梯度相对误差约 0.584%，经过 Muon 后该矩阵更新的相对误差为 75.3%。两边全局更新 RMS 约 5.09×10⁻⁴。 [跨语言数值报告](../.local/python-mlx-migration/fixed-update/comparison.json)

| 同一固定组的 Python 更新策略 | 墙钟 | MLX 峰值 |
|---|---:|---:|
| 单局梯度分块 | 12.52 秒 | 1.20 GB |
| 跨局设备拼批 | 13.63 秒 | 1.22 GB |
| 跨局拼批加整局历史梯度复用 | 14.08 秒 | 1.41 GB |

单次对照用于判断有无明显收益。默认示例保持现有梯度分块规模，整局历史梯度复用供对照。当前样本的开销集中在图构建及设备更新。 [固定策略测量](../.local/python-mlx-migration/fixed-variants.log)

## 在线实局

48 局实验用同一引擎、采样计划和 Swift 冷轮初始参数。BF16 计算和采样调度会改变动作选择，两条路径提交的有效工作量分别计数。

| 指标 | Swift 48 局基线 | Python 48 局冷轮 |
|---|---:|---:|
| 已提交策略决策 | 2,755 | 2,796 |
| 采样和资格墙钟 | 14.20 秒 | 31.25 秒 |
| GRPO 更新墙钟 | 17.13 秒 | 81.79 秒 |
| 整轮墙钟 | 31.67 秒 | 113.20 秒 |
| 已提交决策每秒 | 86.99 | 24.70 |
| 在线策略响应 p95 | 32.0 ms | 75.6 ms |
| 轮内 MLX 峰值 | 1.51 GB | 1.47 GB |
| 全部原始槽均合格 | 是 | 是 |

首次热轮尝试使用第 1 轮已提交权重采完 48 个槽和 3,295 个策略决策。行为 logP 审计误差 0.00624 超过 0.005，保留第 1 轮检查点。涵盖两轮和审计失败的进程墙钟 177.45 秒，macOS time 报告的峰值物理内存占用为 5.95 GB。该项指标与历史基线的进程树 RSS 口径不同。 [Swift 原生基线](../.local/grpo-protobuf.lbr1xF/fast/matrix-summary.json) · [Python 实局日志](../.local/python-mlx-migration/perf-48-recovery.log)

从同一第 1 轮检查点恢复后的 48 槽复测提交了第 2 轮，使用相同预承诺种子和引擎。合格决策 3,292 次，采样 32.08 秒、更新 94.11 秒、墙钟 126.33 秒，吞吐 26.06 次/秒。审计误差 0.00350，策略响应 p95 为 70.1 ms，MLX 峰值 1.60 GB。调度和最新观测优化使实际动作工作量略有不同。首次超限仍是未定位的稳定性风险。 [热轮复测日志](../.local/python-mlx-migration/perf-48-warm-retry.log) · [热轮指标](../.local/python-mlx-migration/perf-48/rollouts/attempt-4/metrics.json)

Python 40M BF16 Transformer 的 4 槽真实组成功更新，提交 216 次策略决策。采样 4.23 秒、更新 7.23 秒，MLX 峰值 1.60 GB。同步剖析中，梯度图构建 4.03 秒、梯度求值 2.28 秒，优化器合计约 0.19 秒。 [40M 日志](../.local/python-mlx-migration/live-40m.log) · [同步剖析](../.local/python-mlx-migration/live-40m/rollouts/attempt-1/metrics.json)

同一热轮权重和种子的前 12 个原始槽独立导出并通过 Python `profile-grpo --device-memory`，合格局共 898 次策略决策，最大误差为 0.00369。23.01 秒更新中，梯度图构建占 16.11 秒，梯度求值占 3.88 秒。该样本不足以覆盖 48 槽热轮失败。 [热轮受信小样本剖析](../.local/python-mlx-migration/warm-audit-sample.log)

## 已保留的改进

- 锁定 Buf 的 Rust Protobuf 0.7.0。CPython 3.14t 的 GIL 保持关闭。同一 39,077 字节原生回复的严格解码中位数从官方纯 Python 后端的 62.12 ms 降到 0.92 ms。该结果仅覆盖解码阶段。Buf 的 Python 包版本为 Alpha。 [线协议测试](../tests/autospire/test_engine_transport.py) · [Buf 发布文件](https://pypi.org/project/protobuf-py-ext/0.7.0/#files)
- 固定 48 槽对照中，同样 2,796 个策略决策和原生回复字节，投影线程化将采样墙钟从 35.50 秒降到 31.25 秒。48 局性能示例将 `rolloutProjectionConcurrency` 设为 4。 [轮内对照](../.local/python-mlx-migration/perf-48/rollouts/)
- 5 个留存原生帧的卡牌分组投影中位耗时从 2.66 ms 降到 1.43 ms。61 个分组键字节和完整投影相符。这项变更晚于表中 48 局测量。 [观测回归](../tests/autospire/test_observation.py)

## 256 局流水线放大

256 局配置使用同一冷轮初始权重、32 个 C# 引擎、4 个场景投影 worker 和 3 个独立的局后准备 worker。局后队列有容量上限，训练准备完成就释放原始轨迹，只保留模型输入和紧凑的槽位证据。默认训练集中验证原生边界和组资格，轨迹内部重复复核移到 `--debug-validation`，累计梯度的全量有限性检查移到应用优化器前。 [256 局配置](../configs/training/grpo-local-256.yaml)

| 采样指标 | 原 Python 48 局 / 8 引擎 | 新 Python 256 局 / 32 引擎 |
|---|---:|---:|
| 合格决策 | 2,796 | 14,775 |
| 采样和资格墙钟 | 31.25 秒 | 119.06 秒 |
| 采样决策每秒 | 89.48 | 124.10 |
| 实际平均批宽 | 1.81 | 9.75 |
| 最大实际批宽 | 5 | 21 |
| 策略响应 p95 | 75.6 ms | 251.5 ms |
| 原始轨迹峰值预算占用 | 1.51 GB | 0.82 GB |
| 组结束时原始轨迹预算占用 | 1.51 GB | 0 |

256 局原始槽全部合格，组资格累计 32.0 ms，局后准备的收尾约 1.24 秒。这个放大对照同时改变了组大小、引擎数和流水线实现，量出的是组合效果。 [组摘要](../.local/python-mlx-migration/scale-256/experiment/rollouts/attempt-1/group-1/summary.json) · [资源采样](../.local/python-mlx-migration/scale-256/resources.jsonl)

本次 256 局实验进程运行 417.25 秒。更新在原始槽 184（从 0 开始）的结算步 30 触发行为概率误差 0.00585，超过 0.005 门槛，因此只保留第 0 轮检查点。实际峰值为 32 个引擎，系统监测最小空闲百分比为 29%，未触发中止保护。macOS time 报告的进程峰值物理内存占用为 12.75 GB，原始轨迹预算和进程占用分别计量。 [运行日志](../.local/python-mlx-migration/scale-256/run.log) · [审计定位](../.local/python-mlx-migration/scale-256/experiment/rollouts/attempt-1/behavior-audit.json)

用同一初始权重、开局和原始槽随机流单独采集槽 184，仍为 69 次策略决策、回报 7/191。可信归档上，该步在单决策、24 步和 48 步梯度块下的最大评分误差为 0.00137。仅此对照无法重现 32 引擎的推理批次和候选组成。 [单槽对照](../.local/python-mlx-migration/scale-256/reproduce-audit.log)

## MLX 编译分桶与 logP 分层实验

设备为 Apple M4 Pro，运行 CPython 3.14.10t 和 MLX 0.32.4。实验使用槽 184 的已验归档及同权重，未重新跑游戏。GRU 测量采用该局的真实历史编码和固定合成余切，场景主干是用生产 BF16 Metal 核的形状样本。两项均测前向与反向，未测整个 GRPO 更新。 [MLX 编译文档](https://ml-explore.github.io/mlx/build/html/usage/compile.html)

| 测量项 | 直接运行 | 编译和分桶 |
|---|---:|---:|
| GRU 和历史读出，扫描 14 个真实前缀长度的稳态中位数 | 90.5–97.3 ms | 精确形状 60.3–62.2 ms，16 步桶 70.4 ms，32 步桶 78.1–79.1 ms |
| 四层场景主干 128 token 桶的暖态前反向中位数 | 3.285 ms | 2.886 ms |
| 四层场景主干 256 token 桶的暖态前反向中位数 | 4.141 ms | 3.961 ms |

GRU 每个实验用四次交错扫描。精确形状追踪 14 次，16 步桶追踪 5 次，32 步桶追踪 3 次。仅填充、不编译时，16 步桶由 91.5 ms 增至 106.8 ms，32 步桶同一轮由 90.5 ms 增至 118.1 ms。首次编译时长受 Metal 缓存和顺序影响。首次扫描精确形状耗时 2.41 秒，后续进程中同一候选耗时 0.145–0.151 秒。采用相同形状时，编译 GRU 的输出和梯度与直接运行一致。分桶与未填充差异为 readout 最大绝对差 0.000122、梯度相对 L2 0.382%，在两种分桶粒度都观察到。缓存命中后更改输入、余切和读出权重也经过对照。 [初次 GRU 对照](../.local/python-mlx-migration/compile-buckets/history.json) · [反序对照](../.local/python-mlx-migration/compile-buckets/history-bucket-first.json) · [16 步桶](../.local/python-mlx-migration/compile-buckets/history-16.json)

场景主干每个候选 24 个交错暖态样本，动态场景边界、索引和关系边作为参数。同一容量只追踪一次。四个样本前向输出和输入梯度逐元素一致，同一桶参数梯度最大差 5.82e-11。首个编译前反向调用约 740 ms。该实验从主机布局准备完毕开始计时。 [场景主干对照](../.local/python-mlx-migration/compile-buckets/kernel-scene-compile.json)

固定槽 184 的第 30 步动作，保持场景、动作及场景打分批次一致，仅将历史读出换成混合 32 行计算的结果，完整动作 logP 变化 0.005273。三次重复相同混合批次得到逐元素一致的输出。根动作是唯一选择，logP 为 0，变化体现在三次后继选择。该条件最早在历史池化观察到差异。将焦点 GRU 状态固定、仅改变 readout 投影批宽，原生 BF16 改变 373/1,408 个元素，完整动作 logP 变化 0.002534。保留 BF16 舍入后的状态、权重和偏置，用 FP32 运算投影后再转回 BF16，在所测固定状态条件下消除了跨批差异，并逐位保留这次测得的旧训练参考 readout。状态本身也允许随批改变时，仍有约 0.002739 的 logP 波动。完整在线与训练打分的混合批对照最大误差为 0.00499988。实际 256 局失败时的同批成员未留存，因此原始 0.00585 无法逐位重放。 [批宽对照](../.local/python-mlx-migration/compile-buckets/logp-sweep.jsonl) · [分层替换](../.local/python-mlx-migration/compile-buckets/logp-target.jsonl) · [投影精度干预](../.local/python-mlx-migration/compile-buckets/logp-readout.jsonl)

实验入口为同目录的 `history.py --bucket-step 16 --bucket-first`、`kernel-scene-compile.py` 和 `logp-sweep.py`。正式实现保持既有路径和审计门槛。 [GRU 脚本](../.local/python-mlx-migration/compile-buckets/history.py) · [场景脚本](../.local/python-mlx-migration/compile-buckets/kernel-scene-compile.py) · [logP 脚本](../.local/python-mlx-migration/compile-buckets/logp-sweep.py)

## 完整更新对照

在 M4 Pro 上复用已验归档。主对照为 8 局、494 个决策，热轮对照为 4 局、340 个决策。每个候选从对应归档的固定权重做一次完整 GRPO 更新，使用现有行为 logP 审计和 Muon 优化器。候选与基线交错运行，基线重复从相同初始参数开始。

| 对照 | 基线墙钟 | 候选墙钟 |
|---|---:|---:|
| 历史 GRU，精确形状和 16 步桶，494 决策 | 12.01–12.90 s | 12.31–12.85 s |
| 历史显式编译 VJP，494 决策 | 12.11–12.14 s | 12.06–12.13 s |
| 场景容量分桶，494 决策 | 12.10–12.16 s | 11.94 s，附加显式编译 VJP 为 12.50 s |
| 动作评分形状分桶和显式 VJP，494 决策 | 12.10–12.16 s | 12.34 s |
| 梯度块从 24 增至 32、48、64，494 决策 | 11.87–12.13 s | 11.99、12.09、12.13 s，设备批次数从 22 降到 19、18、18 |
| 历史跨梯度块复用反向，340 决策 | 8.33–8.50 s | 普通 episode adjoint 7.90–8.20 s，移到求导外侧编译 8.07–8.26 s |
| 根动作合并打分，340 决策 | 8.63–8.66 s | 8.60 s |

场景容量桶将 62 种实际形状降到 14 种，但 59 次进入编译包装均执行了原始函数。MLX 0.32.4 在有 tracer 输入时直接调用原函数，稳定形状无法在这层获得普通编译缓存。显式把历史反向移到求导外侧后，热轮的两次调用只追踪一次。热轮普通 adjoint 快约 4%，增量 MLX 峰值由 1.09–1.10 GB 增至 1.35 GB。同一热轮基线复跑的 Muon 更新相对 L2 差为 21.7%，adjoint 相对首次基线约 37.7%。64 个真实决策的在线模型路径对照也未量出稳定的编译收益。 [MLX 实现](https://github.com/ml-explore/mlx/blob/36969c094354086e15d2a327a9c50feb20b9cf11/mlx/compile.cpp#L1064-L1069) · [GRU](../.local/python-mlx-migration/compile-selection/history-grpo.jsonl) · [历史 VJP](../.local/python-mlx-migration/compile-selection/history-vjp-grpo.jsonl) · [场景和动作](../.local/python-mlx-migration/compile-selection/scene-action-grpo.jsonl) · [梯度块](../.local/python-mlx-migration/compile-selection/schedule-grpo.jsonl) · [热轮历史](../.local/python-mlx-migration/compile-selection/warm-split-grpo.jsonl) · [在线模型](../.local/python-mlx-migration/compile-selection/inference.jsonl) · [热轮动作](../.local/python-mlx-migration/compile-selection/warm-vector-grpo.jsonl)

494 决策剖析墙钟 11.91 s，梯度图构建 8.33 s（70%），设备梯度求值 2.00 s（17%）。图构建内，实体字段准备自耗时 4.51 s，实体编码构图自耗时 3.22 s，后者包含 NumPy 去重和 MLX 张量构造。场景主干构图 0.025 s，根动作打分构图 0.008 s。该组未触发后继动作打分。 [热点剖析](../.local/python-mlx-migration/compile-selection/host-attribution.json)

## 实体字段去重与稀疏投影

将 `PreparedRecordColumns.distinct_rows` 的多字段行排序改成对每行的定长原始字节键调用 `np.unique`，沿用首出现顺序和逆索引。494 决策归档的 44 次去重累计读取 296.97 万条字段记录，根据现有容量规则保留 7.35 万条用于投影。逐批对照主样本 44 批和热轮样本 36 批的代表行、存在位和逆索引，结果完全一致。 [去重原型](../.local/python-mlx-migration/compile-selection/byte_rows.py)

| 样本 | 原去重耗时 | 字节键去重耗时 | 原完整更新 | 字节键完整更新 |
|---|---:|---:|---:|---:|
| 494 决策 | 3.07–3.16 s | 0.61 s | 11.60–11.80 s | 9.19 s |
| 340 决策 | 2.19–2.20 s | 0.47 s | 8.17–8.20 s | 6.42 s |

完整更新耗时分别下降约 21% 和 22%。494 决策的最大 logP 误差均为 0.00137，340 决策在基线和候选中均低于 0.00369。494 决策的梯度相对 L2 差为 0.238%，同权重基线复跑为 0.236%–0.239%。340 决策的梯度相对 L2 差为 0.258%，基线复跑为 0.189%–0.191%，去重后的张量输入仍逐位一致。 [494 决策对照](../.local/python-mlx-migration/compile-selection/rows-grpo.jsonl) · [340 决策对照](../.local/python-mlx-migration/compile-selection/warm-rows-grpo.jsonl)

历史提交 `82e344b` 用 `gather_mm` 按场景选择共享查询矩阵，为动态动作候选打分。`ac78dc8` 在跨注意力里按场景和头索引共享 K/V。当前字段投影也可按字段选择权重块。对照从一局归档的 25 步历史取样，使用现有宽度 352 的投影权重，按存在位打包字段，计算后用 FP32 scatter-add 汇总到原始记录。每组取五次交错暖态样本的中位数，计入活跃字段打包和归并。[MLX `gather_mm` 文档](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.gather_mm.html) · [字段投影原型](../.local/python-mlx-migration/compile-selection/sparse-fields.py)

| 字段投影样本 | 活跃字段比例 | Dense 前向加反向 | `gather_mm` 前向加反向 |
|---|---:|---:|---:|
| BF16，去重后 1,682 行 | 64.7% | 3.05 ms | 3.21 ms |
| BF16，原始 16,384 行 | 67.4% | 30.67 ms | 30.48 ms |
| FP32，去重后 1,682 行 | 64.7% | 3.75 ms | 2.91 ms |
| FP32，原始 16,384 行 | 67.4% | 33.30 ms | 26.55 ms |

去重后的 BF16 样本前向 99.978% 逐位一致，最大绝对差为 0.00391，梯度相对 L2 差为 0.0136%。FP32 有局部收益。本次 BF16 选型为字节键去重、dense 投影和 24 决策梯度块。字节键去重已在完整更新原型中验证。256 局在线采样中的原始 logP 超限仍待复现。

字段投影之后，现有路径按字段逆索引 gather，再按实体 scatter-add。对同一局 25 步历史固定已投影向量，将完全相同且顺序一致的字段序列归并一次，然后 gather 回各实体。593 个实体对应 326 种序列，gather/scatter 的字段出现次数从 34,917 降至 17,997。仅在单实体内合并相同字段可消除的出现次数为 6.3%。七次交错样本的中位数包含主机索引构建，前向由 0.796 ms 降到 0.754 ms，前向和对投影向量的 VJP 由 1.408 ms 降到 1.159 ms，其中主机索引构建耗时 0.338 ms。前向最大绝对差为 2.98e-8，梯度相对 L2 差为 1.18e-7。该项只覆盖单局字段聚合算子。 [原型](../.local/python-mlx-migration/compile-selection/pool-operators.py) · [原始测量](../.local/python-mlx-migration/compile-selection/pool-operators.jsonl)

## Gather 投影的适用规格

将字节键去重接入正式编码器，新增模型配置 `fieldProjection: "gather"`。该模式按存在位打包字段，按字段选择投影权重，以 FP32 归并后转回模型计算精度。FP32 gather 也可以使用字节键去重。投影模式随模型配置进入检查点，在线与训练采用同一模式。省略选项时解析为 dense。 [编码器](../src/autospire/mlx_model/embedding.py) · [配置](../src/autospire/config.py)

宽度扫掠复用一局真实字段和固定种子。宽度 352 使用归档权重，其余宽度使用同布局的随机权重。单算子计入索引打包，取五次暖态中位数。下表为 16,384 行 FP32 样本。

| 宽度 | Dense 前向 | Gather 前向 | Dense 前向加反向 | Gather 前向加反向 |
|---:|---:|---:|---:|---:|
| 32 | 0.79 ms | 0.97 ms | 2.04 ms | 3.18 ms |
| 128 | 3.31 ms | 3.47 ms | 7.91 ms | 6.67 ms |
| 256 | 8.18 ms | 8.20 ms | 21.94 ms | 17.93 ms |
| 352 | 17.06 ms | 15.09 ms | 36.40 ms | 27.49 ms |
| 512 | 23.88 ms | 34.56 ms | 67.50 ms | 50.80 ms |

在同为 506 行的 FP32 样本上，47.3% 的字段活跃率使宽度 256、352、512 的前反向分别快约 6%、8%、15%，71.8% 活跃率时三者均变慢。BF16 去重样本中，FP32 归并版 gather 在宽度 352 为 3.15 ms，dense 为 3.02 ms，宽度 512 两者约 5 ms。原生 BF16 gather 的局部前反向更快，但宽度 352、512 只有约 69% 的输出逐位一致，最大绝对差为 0.015625。现在提供的是 FP32 归并版。 [宽度、精度和稀疏率扫掠](../.local/python-mlx-migration/compile-selection/sparse-fields-widths.jsonl)

将字节键去重固定开启，在宽度 352 的现有 BF16 归档上比较投影与实体字段序列复用。投影走正式配置，聚合复用走实验原型。两个归档分别对候选前后各运行一次基线。

| 样本 | Dense 基线 | Gather | Dense + 序列复用 | Gather + 序列复用 |
|---|---:|---:|---:|---:|
| 494 决策 | 9.06–9.10 s | 9.29 s | 8.99 s | 9.02 s |
| 340 决策 | 6.44–6.45 s | 6.53 s | 6.40 s | 6.51 s |

两组所有候选均完成 Muon 更新，行为 logP 最大误差分别不超过 0.00148 和 0.00369。序列复用将进入聚合的字段条目分别压至原来的 28% 和 35%，但在默认 dense 路径上整轮只节省约 0.04–0.11 s，增量 MLX 内存峰值无稳定改善。该对照使用序列复用原型。宽度扫掠是单算子证据，完整更新只覆盖现有 BF16 宽度 352。 [494 决策组合对照](../.local/python-mlx-migration/compile-selection/gather-combined-grpo.jsonl) · [340 决策组合对照](../.local/python-mlx-migration/compile-selection/warm-gather-combined-grpo.jsonl)

## 历史分桶和编译边界

旧 Python 的 Scene 物理容量桶对短 token 数取 2 的幂次，长段按 256 向上取整，pair 数独立分桶。测试在同桶改变实际实体数、关系路由和权重时，具体数组的编译调用仍命中。后续完整更新把多轴容量改成 4 的幂次，trace 仅从 1,333 降到 1,323，墙钟从 5.30 增至 6.88 s，active 内存从 1.53 增至 2.48 GB，候选被弃用。`5b03980:src/policy/host_scene_inputs.py:172-179` · `ac78dc8:tests/policy/test_mlx_scene_compile.py:108-133` · `ac78dc8:.scratch/training-performance-design-20261111/issues/12-capacity-template-experiment.md:31`

MLX 0.32.4 的旧探针已复现当前的 tracer bypass。`value_and_grad` 内的 `custom_function` 使用多个去追踪尝试，三次调用仍各执行一次函数体。移到变换外后，首次追踪，后两次命中。旧分段训练将具体参数、激活、整数路由和余切直接传给已编译的原生 VJP。真实 BF16 两微批中，嵌套桥接耗时 1.511／1.418 s，分段 Tape 为 1.018／0.949 s，峰值 active 分别为约 3.42–3.45 GB 与 1.30–1.31 GB。旧系统退役前的自动微分训练已恢复原生方式，编译仅用于在线和显式数值区域。`e421268:experiments/mlx-training-20261103/README.md:324-363` · `04caf1d:src/policy/mlx_bounded.py:189-260` · `ac78dc8:docs/guides/training.md:185-188`

Swift 历史宽桶按实体记录数分组，只为真实记录投影 K/V，约束填充行数，得到更少的 Metal dispatch。独立 allocator 实验将空闲 buffer 从 16.70 降到 2.00 GiB，Python trace 两边均为 296。上述形状、主机准备、Metal pipeline 和 allocator 缓存各自有独立度量。当前可复用的编译边界是已有显式反向的单个数值段，候选需另测整轮和 padding 成本。 [Swift 历史汇聚](../swift/Sources/AutoSpireModel/HistoryTransformer.swift) · `f7aebcf:docs/validation/evidence/allocator-cache-budget.json:8-11,311-314`

## 实体序列复用与 GRU 编译集成

正式编码器在投影行去重后识别相同的有序字段序列。每种序列只聚合一次，经 gather 恢复为完整实体张量后叠加各实体的机制标签。340 决策固定归档中，36 个满足投影去重条件的批有 30 个减少了聚合工作。累计聚合条目从 2,193,132 降至 760,064（减少 65.3%）。两次交错对照墙钟为 6.26–6.32 s，关闭序列复用为 6.34–6.41 s。 [编码实现](../src/autospire/mlx_model/embedding.py) · [序列复用对照](../.local/python-mlx-migration/compile-selection/production-reuse-grpo.jsonl)

训练配置 `compileHistoryAdjoint` 可启用 GRU 反向编译。各场景块先累积读出余切，之后在外层自动微分之外调用数值 VJP，显式传入当前权重、步向量、余切和有效位置。实体编码与历史汇聚继续由 MLX 自动微分，递归和读出反向按精确形状复用至多 16 个编译 callable。该配置默认关闭，可作为训练执行选项调整。 [训练入口](../src/autospire/grpo.py) · [配置](../docs/engine.md#整局-grpo-训练)

340 决策的第二次交错完整更新中，常规基线耗时 6.25–6.27 s，未编译 adjoint 为 5.99–6.08 s，编译 adjoint 两次为 6.01 和 5.97 s。两个 `[4, 91, 352]` 调用只进入编译函数体一次。两次编译更新最大 logP 误差均为 0.00257。编译路径增量 MLX 峰值约 1.29 GB，常规基线为 1.09–1.10 GB。该组的整轮改善主要来自跨块累积后统一反传，编译本身的耗时差较小。固定归档包含 4 局，未量出 256 局或跨轮形状分布的命中率。冻结 GRU 层的梯度树、补齐位置溢出和同形状更换权重与余切均经定向测试。 [最终编译对照](../.local/python-mlx-migration/compile-selection/production-compiled-grpo.jsonl)
