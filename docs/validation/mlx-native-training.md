# MLX 原生训练与精度验收

2026-10-28，任务 12。生产路径采用 MLX 原生 Muon／AdamW、显式混合精度和阶段级状态准备。没有启动正式长训练；GDN-2 与 MFA 留给任务 13、14。

## 训练行为与精度

| 位置 | 实际方案 |
| --- | --- |
| 在线可训练权重、优化器动量／矩状态 | FP32；阶段切换保留已有状态，只初始化新解冻参数 |
| Scene、完整动作编码、Trace、Flow 的主体矩阵运算与激活 | BF16；`fp32` 配置可切换计算精度 |
| 计算权重 | 在可微计算图内临时转换，不缓存脱离梯度的副本 |
| Q/V 整个读出、动作价值投影、GDN 门控 | FP32 |
| GDN 长期 memory / 卷积缓存 | FP32 / 随主体计算精度 |
| 梯度累积、范数、损失、TD 目标、优势、EMA | FP32 |
| 局部 scatter 累加 | FP32 累加后返回主体精度，避免 BF16 累加漂移 |
| SDPA、RMSNorm 内部累加 | 交给 MLX 原生内核 |

这不是自动 AMP。`ComputeLinear`、`ComputeEmbedding` 只表达所需的可微转换，主权重不随前向降为 BF16。数值测试验证小于 BF16 在 1.0 附近间隔的 `1e-5` 更新仍写入 FP32 权重，以及读出、导出恢复、微批累积和 EMA 行为。阶段日志报告实际参数／优化器 dtype 和计算策略，不每步遍历状态。

原生 Muon 接受 MLX 0.32.4 的耦合衰减和内部缩放；AdamW 接受原生默认 `bias_correction=False`。删除自写衰减、额外缩放、每参数步数和递归初始化适配。旧 `muon_adjust_lr_fn` 配置现在在解析边界报错，不再接受但忽略。学习率调度交给优化器公开构造接口，总进度随检查点恢复。

精度选择的结论是保留上述数值基线：完整 BF16 更新已实测，Q/V 有跨精度容差测试，FP32 主权重有有效小更新测试。没有证明低精度 Q/V、Muon 内部降精度或跨更新缓存更快／更准，故不采用这些额外优化；不宣称当前分配是最优解。

## 校验、失败与恢复

结构、配置、认证转移和样本计数在准备边界处理；纯数组损失不读取 GPU 标量或转 NumPy。微批求值／重算保留长轨迹内存边界。正常更新集中检查总损失与全局梯度范数，不穷举扫描每个参数、优化器和 EMA 数组；这些检查不能捕获所有更新内部的静默数值错误。

训练不再每步复制并回滚整个状态。更新中失败会停止，不能覆盖最近完整磁盘检查点，也不能把部分更新交给自动重试；恢复最多重跑上次完整保存之后的工作。首次更新前建立完整检查点。成功更新后的日志异常、安全边界中断仍允许保存。故障注入测试验证检查点内容未被失败更新覆盖，并验证恢复后的下一次更新。检查点身份升级为 `query-interleaved-flow-iql-mlx-training-v2`，旧训练状态不能静默续训。

PolicySession 的动作失败回滚仍保留，计算精度或权重变化后旧会话失效。两种验证沿用同一个评估入口。

## 真实负载与测量口径

硬件 Apple M4 Pro、24 GiB，macOS 27.0.1、Python 3.12.9、MLX 0.32.4。旧基线为规格发布提交 `96969e4`，新版为任务 12 实现。两者均为完整 33,566,175 参数模型、Muon、BF16、同一数据与随机配置。模型尺寸和来源指纹均记录在 [原始证据目录](evidence/mlx-native-training/)。

短轨迹 44 个决策／87 个交替位置；长轨迹 1394 个决策／2787 个位置，均完整保留。每组 1 次冷启动、2 次稳态更新，另用 1 次更新采样内存。计时含前后向、转换、梯度累积、优化器、EMA 和更新校验，不含数据集初始读取、保存与额外内存采样。MLX 分配限制设置为 12 GiB、缓存 512 MiB；分配限制并非严格峰值硬上限，旧版长 joint 的实际峰值超过了该设置。

| 负载 | 旧 / 新冷启动秒 | 旧 / 新稳态中位数秒 | 旧 / 新 MLX 活跃峰值 GiB |
| --- | --- | --- | --- |
| 短 BC | 0.520 / 1.325 | 0.356 / 0.309 | 0.951 / 1.238 |
| 短 joint | 0.510 / 0.501 | 0.500 / 0.453 | 1.716 / 1.731 |
| 长 BC | 17.016 / 16.577 | 22.245 / 16.677 | 7.358 / 6.393 |
| 长 joint | 56.876 / 18.399 | 61.818 / 18.553 | 20.989 / 6.537 |

各组损失和梯度范数有限，joint 的四次完整更新均提交 EMA。长 joint 的旧峰值已超过设备推荐工作集；新版内存改善明显，但短 BC 的冷启动和峰值没有改善。新长 joint 最终进程 footprint 为 11.255 GiB，不能用 6.537 GiB 的 MLX 活跃峰值替代整进程需求。

只有两个稳态样本，按组顺序执行，未控制温度和系统热状态；不能将中位数比值当作稳定提速倍率。MLX 活跃分配峰值不含缓存和其他进程内存；进程 footprint 与生命周期 RSS 又是不同口径，不能互换。原始 JSON 保留冷启动、每次耗时、采样限制、进程内存和数值结果。

## 可选 MC 与数据覆盖

认证数据共 4551 条轨迹、1,614,145 个决策；完整 MC 结局覆盖 1337 条／444,079 个决策（27.51%），TD 有效决策 1,606,540。MC 的闭合回报与 joint 的 TD 目标不同，不能将覆盖缺口补成零回报。

MC 可设为零；默认仍保留一轮。对照从同一个 BC 检查点出发，比较 MC 1 次 + joint 2 次与直接 joint 3 次；总后续更新／决策预算相同，Flow 随机键按预算位置对齐。为限制预算，对照使用缩小模型，不能用于推断生产模型的胜率或最优阶段安排。

[对照原始结果](evidence/mlx-native-training/mc-comparison-bf16.json)使用 421,327 参数模型、44 决策真实训练轨迹和另一条 55 决策开发轨迹：

| 项目 | MC 1 + joint 2 | joint 3 |
| --- | --- | --- |
| 后续更新 / 决策数 | 3 / 132 | 3 / 132 |
| 后续墙钟秒（含额外数值诊断） | 0.510 | 0.680 |
| 其中额外诊断秒 | 约 0.052 | 约 0.064 |
| 开发完整动作准确率 | 16/55，29.09% | 16/55，29.09% |
| 开发 Flow loss | 0.66617 | 0.66201 |
| TD RMSE | 0.017337 | 0.017614 |
| 原生验证 | 五角色各三个动作，无引擎错误 | 五角色各三个动作，无引擎错误 |

原生验证均正常达到动作预算而结束，没有完整对局胜率。共同 BC 检查点 SHA256 为 `233691d8e90245b6f65e42dc15fc0507597cf77c79e7f94e246492a0fabfea76`。BC 实际改变 182 个参数叶、MC 改变 22 叶、joint 改变 204 叶；EMA 每步改变 166–169 叶，L2 变化非零。额外诊断确认小模型的主权重、优化器、EMA 均为 FP32 且有限。这些全扫描只在验收探针执行，不进入生产每步热路径。

此预算只能证明跳过 MC 的链路、预算对齐和实际更新成立，不能分辨 MC 长期收益。因此允许跳过，默认保留一轮，质量结论仍未决。

## 官方实现与依赖取舍

参考固定版本 MLX-LM **v0.32.2** 的 [训练器](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/trainer.py) 与 [GDN](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gated_delta.py)。采用原生优化器、状态准备和原生 Q/K RMSNorm 的做法；没有照搬语言模型的截断、等微批归一化或 Trainer。GDN 数值变化不承诺与旧公式逐位相同。

该版本 GDN 自定义 Metal 推理路径不能直接证明本项目所需的训练 VJP、packed 重置和增量契约，继续使用已有可训练 `mx.fast.gated_delta_update`。已有 GDN 编译结果见 [首阶段报告](mlx-resources.md#实际编译与数值边界)，只覆盖固定参数的局部前后向；纯数组 MC/IQL 目标也可编译，但这些证据不足以宣称整段训练提速。生产完整更新仍 eager，`compile.enabled` 是允许标志，证据明确记录 `graph_captured=false`。

不引入 MLX Data。已有 derived cache 可直接重建准备好的数组、动作和地图对象，缺失才回退底层数据读取；热路径不能概括为每次 SQL 解压。迁移到 dict-of-arrays 仍需处理嵌套游戏对象或 Python 回调，不能自动解除 GIL。现有跨更新数据准备尚未与 GPU 更新重叠，是后续 profiling 的具体候选；当前没有证据支持新增依赖或预取架构。

原始性能记录分列元数据、sidecar 校验、选中轨迹读取和设置耗时。另用 [短轨迹成本诊断](evidence/mlx-native-training/short44-cost-diagnostic-bf16.json) 补齐分项抽样：一次生产尺寸、44 决策 joint 完整更新共 515.7 ms，提交一次 EMA。

| 诊断位置 | 实测 |
| --- | --- |
| 真实 loader 首次 `next` 等待 | 32.52 ms，未与 GPU 重叠 |
| 轨迹准备两次（含重算） | 5.95 ms |
| 认证动作绑定 / 静态选项校验 | 0.028 / 0.0045 ms |
| 总损失与范数有限值检查 | 0.354 ms，输入已完成显式求值 |
| 九次 `mx.eval` 合计 | 398.27 ms，含等待 GPU 执行 |
| 优化器及 EMA 提交 | 165.35 ms，包含其内部求值 |
| 更新结束后的 `synchronize` | 0.047 ms |
| 已求值布尔标量读回 | 0.00058–0.00371 ms |
| 已就绪损失／范数重新计算有限标志并读回 | 0.160–0.223 ms |
| 真实 768×768 计算权重的独立 BF16 转换并求值 | 0.134–0.152 ms |
| 同一矩阵的可微转换／均值目标与梯度求值 | 0.176–0.199 ms，主权重梯度为 FP32 |

分项是嵌套包含时间，**不能相加**；`mx.eval` 的等待不是纯同步开销，也不能因此删除它。独立转换参考包含分配、派发和等待，不是生产图中全部转换的归因。只有一次有插桩的完整更新，缓存及冷启动没有隔离；不将其并入上面的吞吐统计。此次抽样没有显示标量检查是主要成本，也没有证据支持新增权重缓存或 MLX Data。没有追加纯 FP32 完整更新性能对照，不能据此宣称 BF16 相对 FP32 的收益；没有新增完整训练编译收益证据。

## 验证与审查

最终完整 `pytest -q`：2846 通过、616 跳过、3 个旧精度契约断言失败。三处断言已改为 FP32 主权重与独立计算精度，所在两个文件定向复测 **32 通过**；BF16 微批与会话边界两个文件 **18 通过**。没有为测试修改产品行为。616 个跳过项主要是需要显式原生环境的集成测试，本次没有把全部原生集成套件算作已执行；真实引擎覆盖来自上述两臂原生验证。相关代码和证据探针通过 Ruff 与严格 mypy。

Standards 独立审查发现的 1 个 P2（已无作用却仍接受的 Muon 选项）已修复，复核无新增问题。Spec 独立审查没有阻塞发现；其提示的会话计算精度变更失效已补齐。审查基线为规格发布提交 `96969e4`。

BF16 微批测试采用损失／范数相对容差 0.2%，实际参数更新 L2 差容差 2% 加每个 FP32 权重的一个舍入间隔；比较更新量而非初始大权重，避免掩盖漏更新。FP32 原有更严格容差保持不变。

完整更新复现示例（从项目根运行；原始 JSON 含其余组合配置）：

```sh
PYTHONPATH=.:src uv run --project . --no-sync python docs/validation/evidence/mlx-native-training/probe.py performance --dataset .local/data/replay-traces-merged-20261026 --output /private/tmp/mlx-new-long-joint.json --workdir /private/tmp/mlx-ticket12-recheck --index 1289 --stage joint --precision bf16 --optimizer muon
PYTHONPATH=.:src uv run --project . --no-sync python docs/validation/evidence/mlx-native-training/probe.py mc-comparison --dataset .local/data/replay-traces-merged-20261026 --output /private/tmp/mlx-mc-comparison.json --workdir /private/tmp/mlx-ticket12-mc-recheck --precision bf16 --optimizer muon --engine vendor/sts2-cli --dotnet .local/runtime/dotnet/dotnet
PYTHONPATH=.:src uv run --project . --no-sync python docs/validation/evidence/mlx-native-training/probe.py diagnostic --dataset .local/data/replay-traces-merged-20261026 --output /private/tmp/mlx-cost-diagnostic.json --index 3205 --stage joint --precision bf16 --optimizer muon
```

旧基线须从 `96969e4` 单独导出源码，并以该源码设置 `PYTHONPATH` 后运行同一个探针，加 `--baseline --code-id 96969e4`；不能只加标志却仍导入新版代码。探针仅用于留存验收证据，调用现有更新／保存／评估入口，不提供另一套产品训练流程。
