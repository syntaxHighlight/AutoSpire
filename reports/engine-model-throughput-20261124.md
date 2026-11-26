# 引擎与模型交互提速验收

2026-11-24 · [实施工单](../issues/perf-006.md) · [规格](../specs/engine-model-throughput-20261124.md)

正常 Python 训练入口完成 48 个原生槽、一个合格 GRPO 组和一次检查点更新。2,796 次策略决策通过行为概率审计，最大绝对 logP 误差 0.002182，门槛为 0.005。这次运行同时启用了帧内查询、地图剪枝、显式动作续行、牌面参数列及宿主优化。

## 48 局整轮

使用 Apple Silicon、.NET 9.0.20、Python 3.14t、MLX 和 19,192,669 参数的 BF16 GRU。8 个引擎完成 8 次冷开、40 次暖开，40 次暖开均通过牌面列格式校验。批宽上限 12，就绪窗口 2 ms，投影并发 4，在线准备并发 6，局后准备并发 3。在线准备及历史缓存各 64 MiB，局后准备和端点留存各以 64 MiB 为上限，MLX 缓存上限 1 GiB。本轮在精确模式运行，游戏 build `24724944`，公开开局的引擎摘要 `0a95d408…e5e8`，原版摘要 `9cb4f1ad…12b4`，冻结策略 `2d301937…8f4b`。 [组计划](../.local/engine-model-throughput.IJ4X9a/experiment/rollouts/attempt-1/group-1/grpo-plan.json) · [实际配置](../.local/engine-model-throughput.IJ4X9a/training.json)

| 指标 | 已有 Python 48 局 | 本轮 Python 48 局 |
| --- | ---: | ---: |
| 原始槽合格 | 48/48 | 48/48 |
| 已提交策略决策 | 2,796 | 2,796 |
| 采集及资格墙钟 | 31.25 秒 | 16.17 秒 |
| 合格采集决策每秒 | 89.46 | 172.90 |
| GRPO 更新墙钟 | 81.79 秒 | 56.53 秒 |
| 整轮墙钟 | 113.20 秒 | 72.82 秒 |
| 整轮已提交决策每秒 | 24.70 | 38.39 |
| 策略响应 p95 | 75.59 ms | 38.10 ms |
| 原生回复总字节数 | 221.85 MB | 157.61 MB |
| 独立自动续行命令 | 158 | 0 |
| 可信后继／自动步 | 3,446／177 | 3,446／177 |
| 原始轨迹峰值估算 | 1.51 GB | 0.26 GB |
| 轮内 MLX 活跃内存峰值 | 1.47 GB | 1.44 GB |

两轮的 48 个槽逐项比较了步数、策略决策数、终止原因、胜负与分数，全部一致。初始权重有 116/126 个同名 tensor 的类型、形状和原始字节一致，10 个不同。旧轮还使用不同版本的流水线，轨迹保留范围也不同。计时用于比较两个完整版本。各补丁的局部收益以固定输入测量为准。两轮的场景投影调用均为 3,494 次。 [旧轮日志](../.local/python-mlx-migration/perf-48-recovery.log) · [本轮组摘要](../.local/engine-model-throughput.IJ4X9a/experiment/rollouts/attempt-1/group-1/summary.json) · [提交日志](../.local/engine-model-throughput.IJ4X9a/train.log) · [更新审计与指标](../.local/engine-model-throughput.IJ4X9a/experiment/rollouts/attempt-1/metrics.json)

## 本轮分项

- 无暖开故障、重复、执行拒绝、未确认结果或策略失败。两轮直接动作写均为 3,269 次，另有的 158 次独立续行写在本轮归入动作回复。固定原生配对也验证了预算和修订拒绝，以及动作后继至战斗续行的语义。故障夹具覆盖首步拒绝、抛异常及未确认，保留已执行的显式后继。 [协议](../docs/engine.md#自动推进) · [原生输出与操作检查](../.local/engine-model-throughput.IJ4X9a)
- 在线重复利用 2,748 个差分端点，局后使用 357 个索引及 313 份已结算历史。局后留存峰值约 67.11 MB，组结束时活跃端点和局后留存均为零。在线主机准备请求耗时求和从 74.65 s 降到 35.02 s。局后管线跨度中，准备收尾约 146 ms，峰值挂起局数为 1。请求耗时存在并发重叠。 [本轮在线批指标](../.local/engine-model-throughput.IJ4X9a/train.log)
- 就绪队龄 p95 9.35 ms，实际批宽 1–6。430 行在各自批次结束前交付，领先批结束的时长累计 43.46 ms。本组设备记录只有根构图和求值，长组合同行收益由单独固定样本验证。批次根构图 4.26 s、求值 7.20 s、实际读回 13.84 ms，均为累计服务时间。解码工作 7.34 s，等待解码资源 1.44 s，同样按回复求和。 [在线日志](../.local/engine-model-throughput.IJ4X9a/train.log) · [长组合对照](engine-model-perf-008-20261124.md)
- 两个真实引擎的另一个固定混合批分别停在双敌战斗和 Purity 选择。固定权重和独立种子给出相同动作路线、完整 logP 和可信后继。有限动作从批开始到引擎发令的等待从 11.69 ms 降到 6.06 ms，发令领先组合批结束 9.31 ms。数值是一次配对，包含模型波次和实际 Python 调度。 [计时及证据](../.local/engine-model-throughput.IJ4X9a/mixed-live-dispatch.log)
- 进程运行的 `time -l` 最大 RSS 为 2.53 GB。该指标、MLX 活跃字节和轨迹估算分别计量，未采集八个引擎的合计 RSS。 [本轮日志](../.local/engine-model-throughput.IJ4X9a/train.log)

## 验收范围

原生 `Observation.Checks`、`Projection.Checks` 的相关组已在各切片验证，`Operations.Checks` 的动作续行故障组及 `Output.Checks` 的 UTF-8、并发写入和 Protobuf 检查通过。最终 `tests/autospire` 在真实 C# 和 Metal 下 184 项全部通过。48 局与一次更新已提交。现有 256 局的采集证据为 14,775 合格决策、119.06 秒和策略响应 p95 251.5 ms，其更新因 0.00585 的行为误差而未提交。本轮沿用 0.005 门槛，复用已有 256 局证据。 [Python 测试](../.local/engine-model-throughput.IJ4X9a/final-python-tests.log) · [原有 256 局与审计](python-mlx-migration-20261123.md#256-局流水线放大)

48 局后另行验收了可选的战斗动作 IR。普通战斗、Purity 选择和提交后继的路线、冻结策略 logP 及两种格式的公开语义一致。三帧在线体积在牌面列基础上再少约 0.5–1.5 KB。两种开关独立启用和暖开对照通过，双开的一次正常采集形成可信终局，暖开和冷读分别有固定回归。新增动作 IR 仍由配置显式开启。 [动作切片和原生分配](../issues/bridge-018.md) · [可信终局及采集摘要](/private/tmp/autospire-card-columns-01/sample-checkout/action-ir-terminal/summary.json)

完整领域场景、直接训练组批及中间场景快照压缩继续验收。采集尚未单独测量开启每项优化后的整轮差异，也未测量在线跨槽共享前向的真实同时到达率。 [场景与动作回执](../issues/bridge-018.md) · [续行验收](../issues/bridge-019.md) · [模型交互实验](../issues/perf-008.md)
