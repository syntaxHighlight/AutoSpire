# GRPO 的 GRU、Muon 和本机吞吐

48 局、12 个引擎是本次最快配置，端到端 **72.48 已提交策略决策/秒**，热轮 **78.20 决策/秒**。32 局、8 个引擎已达 **70.65 / 75.66 决策/秒**，响应 p95 低 36.7 ms。扩大到 48 局时整机 CPU p95 升到 98%，GPU 利用率 p95 约 83%，系统内存仍有余量。小规模三臂的端到端吞吐接近，扩规模收益包含更多引擎并行、CPU 准备和更宽的设备包。

## 实现和数值验收

- GRU 复用真实已结算动作与观测差分、现有查询汇聚和场景读出。采样用冻结策略的逐层递归状态。训练按完整因果前缀生成历史读出，场景按 token、attention pair 和估算激活内存分包。每包反传、累加、释放，再把累加到历史读出的梯度回传到 GRU。单个超预算的局或决策保留完整训练信号并计数。 [架构配置](/Users/unlikely/projects/AutoSpire/swift/Sources/AutoSpireModel/SceneModelConfiguration.swift:14) · [训练实现](/Users/unlikely/projects/AutoSpire/swift/Sources/AutoSpireModel/GRPOTraining.swift:455)
- Muon 管理隐藏矩阵，GRU 的输入门和递归门矩阵也在这一组。AdamW 管理嵌入、归一化、偏置和输出头。Muon 的耦合衰减单独保存，实验取零。检查点保存超参、路由和优化器状态。策略身份由模型结构和权重绑定。 [分组](/Users/unlikely/projects/AutoSpire/swift/Sources/AutoSpireModel/GRPOOptimizer.swift:17) · [检查点](/Users/unlikely/projects/AutoSpire/swift/Sources/AutoSpireModel/TrainingCheckpoint.swift:31)
- Swift 全套通过，30 项 XCTest 和 151 项 Swift Testing，合计 181 项。覆盖 FP32/BF16 历史因果与增量一致性，GRU 完整历史梯度和一次更新，晚块审计失败时拒绝优化器提交，以及 Adam 和 Muon 从检查点精确续训。实局 GRU+Muon 已提交两轮，重启后以第 2 轮策略身份接续并提交第 3 轮。 [测试日志](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/swift-test.log) · [续训日志](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/pilot-muon/pilot-gru-muon/segments/resume-third/events.jsonl)

## 小规模实局和 Muon 校准

20M 档 BF16，4 局/组、2 个引擎、2 个 CPU 在线准备工作者，历史缓存 64 MiB。每臂前两轮均有合格 GRPO 组和一次更新。端到端分母为外部计时器记录的训练器进程墙钟，包含首轮预备和检查点发布。Transformer 与 GRU 分别采集匹配各自冻结权重的行为日志。同种子的两个 GRU 臂共用第 0 轮策略 ID。切换历史架构也改变其后初始化所消费的 RNG，跨架构实局包含实际轨迹和场景工作量的差异。

| 两轮实局 | 参数量 | 已提交决策 | 进程秒 | 决策/秒 | 整轮最大 MLX 活跃峰值 | 最大行为 logP 误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer + Adam | 19.94M | 408 | 14.34 | 28.46 | 1.52 GB | 0.00197 |
| GRU + Adam | 19.19M | 542 | 19.14 | 28.32 | 1.29 GB | 0.00166 |
| GRU + Muon/AdamW | 19.19M | 551 | 18.99 | 29.01 | 1.21 GB | 0.00209 |

固定回放用与归档日志匹配的第 0 轮 GRU 权重和新优化器状态。首轮四局搜索确认原始较小 Muon 学习率给出的步幅偏小，随后从同一清单按分数选三局、179 个决策验证 RMS 附近的三档。每档三次重复，耗时为两次热态测量范围。两个优化器始终用同一组隐藏矩阵取 RMS。

| 优化器 | 学习率 | 隐藏矩阵更新 RMS | 仅优化器阶段 |
| --- | ---: | ---: | ---: |
| Adam | 0.0003 | 0.0005795 | 13.8–14.7 ms |
| Muon | 0.045 | 0.0002935 | 62.0–62.4 ms |
| Muon | **0.09** | **0.0005867** | **62.1–62.2 ms** |
| Muon | 0.18 | 0.0011736 | 60.9–63.2 ms |

本次 Muon 实局使用 `0.09`，AdamW 仍用 `0.0003`。两者的隐藏矩阵首步 RMS 相差约 1.2%，近似校准依据为本模型与本批输入。优化器阶段多约 48 ms，实局及重启共三轮通过更新和行为校验。奖励和胜率的长期效果超出三轮实局的测量窗口。 [小规模对照](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/pilot-control/summary.json) · [Muon 实局](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/pilot-muon/summary.json) · [校准](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/pilot-optimizer-near-rms/summary.json)

## 有界扩规模

每档用本档冻结策略独立采集两轮新轨迹，同一档使用相同调度配置。各档以不同种子启动，表中比较的是整套运行配置。主机为 14 逻辑核、24 GiB 统一内存。试验以约 16 GB 为工作参考，MLX 分配器软上限设 10 GiB，整机内存可用比例连续低于 30% 时停止。表中 p50/p95 响应取两个组对应分位的较高值。CPU 和 GPU 是约每秒采样一次的整机和整设备利用率，包含其他进程。

| 组局数 / 引擎 / CPU 准备 | 已提交决策 | 端到端决策/秒 | 热轮决策/秒 | 实际采样均宽 / 训练最大宽 | 响应 p50 / p95 | CPU p50 / p95 | GPU p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 2 / 2 | 1,102 | 36.43 | 39.96 | 1.11 / 3 | 19.0 / 26.9 ms | 26 / 33% | 35 / 82% |
| 16 / 4 / 3 | 2,054 | 53.83 | 59.18 | 1.29 / 3 | 22.6 / 38.1 ms | 34 / 55% | 45 / 83% |
| 32 / 8 / 4 | 4,177 | 70.65 | 75.66 | 1.64 / 3 | 32.0 / 53.8 ms | 55 / 84% | 52 / 81% |
| **48 / 12 / 6** | **6,332** | **72.48** | **78.20** | **2.31 / 3** | **53.8 / 90.5 ms** | **77 / 98%** | **40 / 83%** |

| 组局数 | 整轮 MLX 活跃峰值 | 训练进程 peak footprint | 进程树采样 RSS 峰值 | 最低系统内存可用比例 | 合格组 / 最大行为 logP 误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.34 GB | 2.97 GB | 1.26 GB | 70% | 2/2 · 0.00264 |
| 16 | 1.36 GB | 3.45 GB | 1.96 GB | 69% | 2/2 · 0.00343 |
| 32 | 1.36 GB | 4.69 GB | 3.31 GB | 68% | 2/2 · 0.00438 |
| 48 | 1.60 GB | 6.08 GB | 4.77 GB | 72% | 2/2 · 0.00224 |

进程树 RSS 是各进程在每个采样点的 RSS 之和，可能重复计共享页，也可能漏掉采样之间的峰值。单进程 footprint、设备活跃张量和 RSS 口径各异。各档观察到的 swapout 增量为零，行为门槛为原有的 0.005。

32→48 局时，端到端只增 2.6%，CPU p95 从 84% 升到 98%，GPU 利用率采样中位数从 52% 降到 40%。48 局热轮的采样及归档资格校验用 27.17 秒墙钟，组尾用 2.34 秒。逐局核验和准备分别占 28.43、107.07 worker·秒，跨 worker 累加并与采样重叠。训练更新用 14.68 秒，其中场景前反向与累加 10.04 秒，构图 2.13 秒，历史前向 0.77 秒、反向 1.60 秒，优化器 0.06 秒。这些数据指向 CPU 并行与准备开销成为当前扩容约束，场景仍是训练更新内耗时最多的阶段。

同一冻结权重和八局 494 决策的固定对照补测了训练设备包。将局宽上限从 1 改为 4、同用 32 步梯度块，三对更新耗时中位数从 2.512 秒变为 2.371 秒，约省 5.6%，两边皆通过行为校验。这个对照使用 Adam 来固定优化器。 [8 局](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/scale-small/small-gru-muon/summary.json) · [16 局](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/scale-middle/middle-gru-muon/summary.json) · [32 局](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/scale-large/large-gru-muon/summary.json) · [48 局](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/scale-wide/large-gru-muon/summary.json) · [固定批宽对照](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/best-fixed-batching/events.jsonl)

## 设备包内存

独立同步诊断取最快配置首组的八局，按真实决策数分层，覆盖 25–92 步。场景及差分视图在设备包中各算自己的 token 和 pair，单视图最长 128 token。前反向的增量均相对各自阶段入口已活跃字节，设备包绝对峰值包括当时仍驻留的张量。附加同步用于归因。

| 场景包 token | 包数 | attention pair p95 | 前向增量 p50 / p95 | 反向增量 p50 / p95 | 整包绝对峰值 p50 / p95 | 包耗时 p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <2,048 | 1 | 156,480 | 272 / 272 MB | 289 / 289 MB | 602 / 602 MB | 37 / 37 ms |
| 2,048–4,095 | 2 | 390,830 | 462 / 491 MB | 415 / 424 MB | 908 / 947 MB | 72 / 72 ms |
| 4,096–8,191 | 19 | 539,707 | 602 / 642 MB | 500 / 576 MB | 1,110 / 1,204 MB | 92 / 117 ms |

八局同步更新的全程 MLX 峰值为 1.37 GB，22 个包中最大场景包峰值为 1.20 GB。完整 48 局实训峰值为 1.60 GB。固定回放 Transformer 基线另测了两局、五个包，最大场景包峰值 1.34 GB，其中部分包的诊断阶段包含历史重算。三档里小包样本量只有 1–2 个，p95 等同或接近最大样本。 [GRU 分层摘要](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/best-device-memory/summary.json) · [逐包原始测量](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/best-device-memory/events.jsonl) · [Transformer 诊断](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/pilot-transformer-memory/summary.json)

## 复现入口

从仓库根目录执行。下列命令另开一个实验目录，份数、并发、模型、种子和内存预算与最快档一致。

```sh
bench="$PWD/.local/grpo-gru-muon.9s8MVu"
model_bin="$(swift/build-performance.sh --disable-sandbox)"
node "$bench/matrix.mjs" prepare --name reproduce-48 --suite scale --tiers large \
  --variants gru-muon --muon-learning-rate 0.09 --rounds 2 --seed 2026112341 \
  --training-overrides "$bench/scale-wide-overrides.json"
node "$bench/matrix.mjs" run --case "$bench/reproduce-48/large-gru-muon" \
  --exe "$model_bin" --sample-ms 1000 --max-seconds 300 --stop-free-under-percent 30
node "$bench/matrix.mjs" summarize --plan "$bench/reproduce-48/plan.json"
```

固定回放保留启动参数、检查点路径、受信清单 SHA-256 和所选真实局的 ID。训练与诊断均用性能构建，最末重建把 FP32 CLI 剖析模式与正式策略对齐，BF16 实验策略保持一致。 [运行器](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/matrix.mjs) · [最佳训练配置](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/scale-wide/large-gru-muon/training.json) · [模型配置](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/scale-wide/large-gru-muon/model.json) · [实训构建](/Users/unlikely/projects/AutoSpire/.local/swift-build-performance/provenance.PIMyEU/sources.sha256) · [最终构建](/Users/unlikely/projects/AutoSpire/.local/swift-build-performance/provenance.d5OTM0/sources.sha256) · [固定回放启动清单](/Users/unlikely/projects/AutoSpire/.local/grpo-gru-muon.9s8MVu/best-device-memory/invocation.json)
