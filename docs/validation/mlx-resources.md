# MLX 真实轨迹资源验收

2026-10-28；关联 [ticket 10](../../.scratch/query-scene-interleaved-flow/issues/10-mlx-evaluation-resources.md)。本记录覆盖有界资源与数值验收。实际同一检查点开发验证和原生游戏验证另见 [工作流证据](evidence/mlx-workflow-2026-10-28.json)。没有启动正式训练或完整游戏质量评估。

## 环境、数据与计数

Apple M4 Pro，24 GiB 统一内存，MLX 0.32.4，Python 3.12.9。GDN 实际使用 `mlx.core.fast.gated_delta_update` 的 16 heads × 128 key/value 原生 Metal 路径；Scene/Flow 使用 MLX 原生 SDPA。没有 M5 专用内核或 GDN-2/MFA 替换。

真实输入为 `.local/data/replay-traces-merged-20261026`，4,551 条可用轨迹，加载报告排除既有 6 条失败轨迹。数据指纹 `3f7c2be7315101cb7c05c71062ef4459366d90affdcc3fa604600326d2e5828d`，词表指纹 `ef7375b2c83ce5d0657f05507ed0face7ddca2b77878db5f9b8ecae662ecbce7`。原 SQL 文件保持 7,655,739,392 bytes，修改时间仍为 2026-10-26 19:14:47；没有重建数据、覆盖既有日志或写入训练权重。

生产尺寸为 Scene 192 / Trace 768 / Flow 192，4 个 summary query、2 个独立 query block、1 个独立 GDN 层循环 4 次、2 层 Flow。训练分块为 64 个历史位置，Scene 批预算 32 场景 / 8,192 主体槽，启用重算。每条轨迹完整参与反向；最后一个 Action 无后继读出，实际物理位置数为 `2T−1`。

| 模块 | MLXPolicy 参数 | FlowIQLModel 参数 |
| --- | ---: | ---: |
| Scene 字段 | 162,740 | 162,740 |
| Scene query 与结构 | 2,787,972 | 2,787,972 |
| 完整动作编码 | 1,361,220 | 1,361,220 |
| 历史输入适配 | 1,181,184 | 1,181,184 |
| GDN | 12,613,024 | 12,613,024 |
| Flow | 1,299,648 | 1,299,648 |
| V | 4,130,305 | 4,130,305 |
| Q 与动作投影 | 589,824 | 10,030,082 |
| **物理总数** | **24,125,917** | **33,566,175** |

共享循环不复制物理参数；MLXPolicy 展开逻辑计数为 61,962,685。完整 `parameter_metadata`、模型配置、设备信息、来源身份和逐阶段数值保存在 [results.json](evidence/mlx-resources/results.json)。构造时的全在线参数、BC 冻结状态和 EMA 副本不能混作同一个计数。

`--analyze` 使用完整 FlowIQLModel，和训练、评估统计同一在线模型。当前 `--measure` 也构造完整在线模型并冻结 Q/V，仅优化 `online.policy`；报告分别列出 `full_online_parameters`、`measured_policy_parameters` 和优化器参数范围。下表既有 BC 测量来自显式独立 MLXPolicy 的证据脚本，保留其原始 24,125,917 参数及内存口径，没有改写成完整在线模型测量。

## 完整更新与内存

使用 AdamW、seed 42、BF16 参数。更新包含确定性准备、Scene、完整动作、交替 Trace、Flow endpoint 损失、反向、梯度有限性检查与裁剪、优化器实际提交。每种轨迹仅执行一次冷启动、一次独立稳态样本和一次额外内存诊断，共 3 次更新。计时前后同步 MLX；内存诊断不进入计时样本。

| 完整真实轨迹 | 决策 / 历史位置 | 冷启动 | 稳态 | 有效决策/秒 | MLX 活跃分配峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中位长度；index 2631，`932c9a8463a4c00b` | 268 / 535 | 2.155 s | 2.120 s | 126.40 | 3,707,609,423 B（3.45 GiB） |
| 最长；index 4142，`eac0a9b9ef5496f5` | 1,617 / 3,233 | 31.898 s | 27.382 s | 59.05 | 10,210,871,992 B（9.51 GiB） |

中位轨迹含 25,475 个原始实体、10,873 个主体交互位置，最大场景 92 主体，9 个 Scene 组。最长轨迹含 322,913 个原始实体、124,572 个主体交互位置，最大场景 153 主体，51 个 Scene 组，跨战斗、地图、奖励、卡牌选择、事件、营地与商店共 8 种场景。最长轨迹有 92 个保守保序选择点，最多 24 个候选、选择容量 2；实际 Flow 槽最大为 4。

元数据供给分别为 4.348 / 4.519 s，选中轨迹读取为 0.190 / 1.272 s；这些磁盘读取不进入更新计时。当前样本没有量化多 worker 预取吞吐，也没有将独立组件估时拼成端到端吞吐。

MLX 分配器限制为 12 GiB，缓存限制为 512 MiB；在安全更新边界检查当前进程物理 footprint。最长路径结束时 footprint 为 4,506,837,248 B，进程生命周期 RSS 高水位为 3,484,958,720 B。MLX 峰值包含已存活模型与优化器数组，排除缓存及非 MLX 进程内存；RSS 是进程生命周期高水位，两种数值不可相加。10 ms 采样的最长路径共 1,784 个有效样本，实际最大间隔 1.223 s；采样最大值只是下界，活跃分配器峰值另由 `reset_peak_memory/get_peak_memory` 记录。

## 实际认证 BC / MC / IQL

使用真实归档 index 3205，run `b42c42c5977a89fc`：44 个决策、45 条记录、87 个历史位置。既有 sidecar 的 `serial-executor-v3` 证据认证 44 个有效 TD 转移与 1 个真实死亡终局，闭合 MC returns 可用；没有制造合成 certificate，也没有把记录结束当作终局。

在同一共享在线模型上依次各执行一次 BC、MC、joint 更新，joint 前创建独立完整 Q 目标，joint 后 EMA 计数为 1。FP32 和 BF16 两种路径均通过有限损失、梯度、参数、优化器状态与目标更新检查。

| 精度 | BC / MC / joint 更新耗时 | BC Flow loss | joint Q loss | joint V loss |
| --- | --- | ---: | ---: | ---: |
| FP32 | 0.651 / 0.111 / 0.369 s | 0.677352 | 1.473273 | 0.431166 |
| BF16 | 0.354 / 0.124 / 0.416 s | 0.677436 | 1.341659 | 0.387560 |

这些是各阶段单个有界更新，不是稳态吞吐比较。初始 BC 损失相差约 0.0124%；经过两个不同精度更新后，joint Q/V 分别相差约 8.9% / 10.1%。此证据确认两条数值路径可执行；训练轨迹与学习质量的长期等价性尚未验证。

## 实际编译与数值边界

完整 Scene/Trace/Flow 更新仍为 eager MLX。`runtime.compile.enabled=true` 仅允许变换，资源入口报告 `graph_captured=false`，不把开关视为已编译模型。

另对生产宽度 768、4 次循环、17 个事件的 GDN 标量目标与输入梯度执行了真正的 `mx.compile` 调用，再独立测量首次调用与后续调用。它使用固定参数，覆盖原生 GDN 前后向；不代表整段训练更新已被编译。

| 精度 | 实际编译首次 / 后续调用 | eager 与 compile 梯度相对 L2 误差 | 最大绝对误差 |
| --- | --- | ---: | ---: |
| FP32 | 4.714 / 0.0112 s | 5.93e−7 | 4.42e−9 |
| BF16 | 4.890 / 0.00930 s | 0.00622 | 4.58e−5 |

两种精度 eager / compile 标量损失均相同。BF16 eager 与 FP32 的输入梯度相对 L2 差为 0.01833，标量损失绝对差为 0.000184。脚本保留明确的 FP32 / BF16 `assert_allclose` 容差，编译失败会直接传播。

## 发现与修复

初始完整中位轨迹在 GDN checkpoint replay 的 CPU padding 检查处触及 Metal `Resource limit (499000) exceeded`。关闭重算能通过；将 padding 检查保留在公共入口、内部重放只运行已校验计算后，中位完整重算也通过。

最长轨迹还会在逐实体 Scene 延迟图构建阶段触及相同对象数上限。仅添加标准 checkpoint 分组仍不足。最终按已有 Scene 预算逐组求值并重算，同类字段跨组内场景统一投影，附件按归属深度和公开关系批量聚合。所有实体、精确十进制转换、当前 Act、候选身份、归属和地图关系都保留；没有裁历史、跳过梯度或缩小生产维度。

原始逐场景字段与递归主体实现用于输出及全参数梯度对照，覆盖地图、嵌套附件、商店/选择与水晶等实际协议夹具。批量浮点归约可能改变最后几个 FP32 位，主体隔离和引用不变性检查使用 2e−6 容差；完整参数梯度另有对照。GDN 跨分块、packed reset、padding 梯度及微批分母检查继续通过。

验证：69 项相关 MLX 模型、动作、历史、字段、IQL、资源与 CLI 分析测试通过；7 个修改源文件的严格 mypy 和相关 Ruff 检查通过。完整仓库回归由主代理统一执行。

## 复现与边界

从项目根、具备原生 MLX Metal 权限的终端运行；每次使用新的输出路径：

```bash
PYTHONPATH=.:src UV_CACHE_DIR=/private/tmp/autospire-uv-cache uv run --project . --no-sync python docs/validation/evidence/mlx-resources/probe.py longest bf16 --dataset .local/data/replay-traces-merged-20261026 --output /private/tmp/mlx-longest-fresh.json
PYTHONPATH=.:src UV_CACHE_DIR=/private/tmp/autospire-uv-cache uv run --project . --no-sync python docs/validation/evidence/mlx-resources/compile_probe.py /private/tmp/mlx-compile-fresh.json
```

将 `longest` 替换为 `median` 可重现代表性完整轨迹；`closed fp32` / `closed bf16` 重现真实认证的三阶段更新。脚本拒绝覆盖已有证据，不保存权重。

本次完整负载没有水晶场景、新版无序语义缓存、选择容量大于 2 的真实多选、全库最大实体场景、最长轨迹 FP32 / joint 更新、8,192 位置累积批或正式优化器 Muon 的资源测量。对应语义及 Muon 实际更新由定向测试覆盖，不能据此推断这些极值的峰值内存。稳态仅一个样本，结论不包含置信区间；旧 PyTorch/MPS/GDN-2 历史测量在架构、数据口径和运行时均有差异，此处不作倍数比较，也不据此宣称胜率提升。


## 集成复核

2026-10-28，完整非原生引擎集成回归为 **2850 passed、2 skipped、614 deselected**，耗时 79.18 秒。614 项原生集成用例没有执行；上面的五角色短程原生检查与真实轨迹资源验收是单独证据。`ruff check src tests` 通过；encoding、policy、training、monitoring、cli 五个源码目录（92 文件）的 `mypy --strict --follow-imports=silent` 通过。全仓库严格类型检查仍有既有回放／诊断模块的 113 项错误（12 文件），未为本次迁移放宽配置。

规范审查无实质发现；规格与主代理复核发现的分析参数漏计双 Q 已修复，最终无未解决项。`--analyze` 与训练／验证同用完整 FlowIQLModel；`--measure` 在计时前实际分配完整在线参数，并单列参与 BC 的 policy 范围。上表的历史 policy 独立测量不改标成完整在线模型测量。

初始训练预设采用 4 条轨迹／2048 事件位置微批、8192 事件累积目标。单条超预算轨迹仍完整执行；这是保守起点，不是所有形状与 IQL 的内存保证。临时实现工作树已在合并后清理，原始数据与既有训练产物保留。
