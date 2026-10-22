# 训练加载与混合 MPS 性能验收

2026-10-22。任务见 [training-performance](../../.scratch/training-performance/spec.md)。

## 固定条件与测量口径

Apple M4 Pro，24 GiB 统一内存，macOS 27.0.1 (26A434)，PyTorch 2.14.1。
使用[冻结配置](evidence/training-performance-2026-10-22/config.yaml)，保留用户已有的
2 个 Trace 独立层、4 次共享循环、BF16 autocast、FP32 主参数、Muon/AdamW、
cosine/warmup 调度及完整轨迹。未改变学习率、监督分母或数据格式。

数据 fingerprint 为 `7f532e2f564546ce8119f533313f4de2ec729e010ab06ec30bc15f9a899bfcda`。
以生产 `plan_epoch`、seed 42 的第 0、1、2 个更新作为代表集；每个微批保持完整。
首更新有 38 条轨迹、9057 个 step（含 19 个真实终局），8574 个有效动作监督、
19 条价值监督轨迹、12892 个价值位置。精确索引和长度在 JSON 中。

`training_performance.py` 直接调用生产加载器、`update`、优化器和调度器。
序列 `0,0,0,1,2` 分别测新进程首更新、两次同形状热更新及两次新形状更新。
每次更新都重读 CPU 输入，学习率调度随成功更新推进。新进程冷启动不等于清空
文件系统或持久化编译缓存；数据清单初始化另外计时。

计时在阶段边界同步 GPU，无 profiler。`forward` 包括编码及监督构建，
`backward` 包括损失合并、反向及损坏校验，`reduction` 包括梯度归约和裁剪，
`optimizer` 包括参数更新。调度器推进计入端到端时间，不在阶段和内。
正常训练不启用诊断回调，不增加阶段同步。

MPS 计时一次只运行一个基准进程；其他代理的测试与数据测量暂停。
未关闭用户应用或系统活动，因此报告实际样本与波动，不承诺精确加速倍数。
RSS、footprint、MPS 张量和驱动分配分别记录，不能相加。更新结束值不等于峰值；
独立采样诊断仅覆盖加载后的 `update`，采样峰值仍是下界，不能证明长期无泄漏。

## 独立检查

[数据等价结果](evidence/training-performance-2026-10-22/data-equivalence.json)：
38 条轨迹全部原始／prepared 场景字段、dtype/shape/内容、引用、动作结构及示范、
终局、地图版本和长度与基线精确一致。解码采用单次 `as_strided`，保持池 Storage
共享；地图仅复用裁切后位置和内容未变的实体组，不跨更新保存学习结果。

[加载分项](evidence/training-performance-2026-10-22/loading.json)的探索性三次中位数
12.371 → 9.186 秒，下降 25.7%。NumPy/from_numpy 候选虽更快，但每字段形成独立
Storage 包装，可能损害显式 worker 传输，已撤销。分项计时不代表同等端到端提升。
worker 保持同步配置 0，未把此前首批 worker 对照外推为整轮结果。

[GDN2 布局对照](evidence/training-performance-2026-10-22/gdn2-layout.json)：
融合 pack 的补零/mask/布局/FP32 转换，以及 unpack 的裁切/布局/梯度 mask；
保持 WY、工作区 ABI、fake/autograd 和 BF16 舍入契约。五种形状的输出、状态、
工作区及七项输入梯度逐位一致。非对齐长度 129/513/1025 的完整算子前反向热中位
1.278/1.878/2.569 → 0.725/1.364/2.125 ms。对齐长度 768 的单 pack 变慢，
整体差异落波动内；完整模型验收另列，不能以单算子收益替代。

[原始形状调查](evidence/training-performance-2026-10-22/shapes-baseline.json)与
[仅动作 padding 候选](evidence/training-performance-2026-10-22/shapes-candidate.json)
来自四条完整真实轨迹的 CPU BF16 诊断；Trace 旁路，仅用于观察形状，不是性能证据。
动作对象三维投影变体 70 → 42，候选投影 68 → 62，动作编码输入 16 → 15。
最终 Scene 按含 headers/summary 的总 token 数向上对齐 32；预算按实际物理宽度
计算，不新增 dummy Scene，超预算 singleton 不再额外 padding。
[最终形状调查](evidence/training-performance-2026-10-22/shapes-final.json)中 Scene
注意力形状变体从 60 降至 13。字段投影仍有离散行数：attribute 64 → 69、card
61 → 66，因重新分组略增；本次没有为这些稀疏字段增加独立桶或缓存。

## 完整更新结果

时间单位为秒，包含加载。各更新仍执行相同优化器及 warmup/cosine 调度。
原始记录：[基线](evidence/training-performance-2026-10-22/baseline.json)、
[最终组合](evidence/training-performance-2026-10-22/candidate.json)、
[prefer Metal](evidence/training-performance-2026-10-22/metal.json)。

| 窗口 | 基线 | 最终组合，默认后端 | 最终组合，prefer Metal |
| --- | ---: | ---: | ---: |
| 新进程首更新 | 172.81 | 120.49 | 79.22 |
| 同形状热运行中位数 | 68.02 | 50.11 | 53.19 |
| 热运行范围（2 次） | 66.37–69.67 | 49.64–50.59 | 53.13–53.26 |
| 新形状更新 1 | 167.55 | 122.32 | 73.20 |
| 新形状更新 2 | 188.20 | 116.47 | 72.29 |
| 五次更新总计 | 664.59 | 459.52 | 331.09 |

默认后端总耗时下降 30.9%，热更新中位数下降 26.3%。最终同一 harness 的
[基线独立首更新复测](evidence/training-performance-2026-10-22/baseline-repeat.json)
为 167.04 秒，[组合复测](evidence/training-performance-2026-10-22/candidate-repeat.json)
为 116.57 秒，下降 30.2%，支持首次观察；两份源码 SHA 与原对照分别一致。
首更新两次样本中位数为 169.93 → 118.53 秒，范围为 167.04–172.81 →
116.57–120.49 秒。独立复测仅重复首更新，不与五步训练窗口混算。首更新加载为
12.33 → 9.40 秒，前向 44.54 → 33.81 秒，反向 114.80 → 76.51 秒。
[仅加载与 GDN2 改动](evidence/training-performance-2026-10-22/core.json)的三步
对照为 168.46、75.16、64.42 秒，热中位数 69.79 秒；局部收益被完整更新噪声盖住，
不能单独声称它们使端到端更快。实际形状补齐后，组合收益才明确。

| 第五次更新结束内存（GiB） | 基线 | 最终组合 | prefer Metal |
| --- | ---: | ---: | ---: |
| physical footprint | 30.12 | 23.56 | 12.58 |
| 当前 RSS | 1.09 | 1.56 | 1.95 |
| MPS 驱动分配 | 7.86 | 5.85 | 5.86 |
| MPS 活跃张量 | 0.061 | 0.061 | 0.061 |

默认后端的 footprint 降低 21.8%。同形状三次的最终组合 footprint 为
12.40、12.69、12.72 GiB；新形状后增至 19.52、23.56 GiB。活跃张量在更新后
回落，但驱动池及非张量 footprint 随新形状增长；未据此把全部剩余内存归因于
编译缓存，也未证明无限形状序列下的内存有界。Python 新布局库缓存只有两个 dtype，
WY 工厂沿用既有有界缓存，不缓存训练计算图。

## 执行策略与数值

保留现有整层 checkpoint。独立诊断均为计划第 0 批，带形状 hooks 和 50 ms
后台内存采样，因此不与上表直接计算加速比。

| checkpoint | 完整更新（秒） | footprint 采样峰值下界（GiB） | MPS 张量峰值下界（GiB） |
| --- | ---: | ---: | ---: |
| 开启 | 123.02 | 12.43 | 0.82 |
| 关闭 | 328.59 | 21.79 | 10.32 |

原始记录：[开启](evidence/training-performance-2026-10-22/checkpoint-on.json)、
[关闭](evidence/training-performance-2026-10-22/checkpoint-off.json)。每个 Trace
投影模块调用数 64 → 32，证实关闭消除了整层重算；调用次数不代表编译次数。
checkpoint 证据中的形状明细已提炼为逐模块调用总数和变体数；完整直方图可用 `--shapes` 重建。
关闭后保存更多中间结果，内存和耗时均恶化，不进入默认配置。

[选择性保存诊断](evidence/training-performance-2026-10-22/checkpoint-selective.json)
仍开启整层 checkpoint，只对 `autospire::gdn2_wy_bucket_forward` 使用 SAC MUST_SAVE。
它保存输出、最终状态及五个工作区，共七个张量输出；Scene/action 的 checkpoint 不变。
首次采用默认 autocast 权重缓存时，在共享循环的反向出现 `_to_copy` 次数不匹配，
[失败记录](evidence/training-performance-2026-10-22/checkpoint-selective-cached-failure.json)
保留这一结果。原因由小模型复现确认：首次 forward 复用权重 cast 缓存，重算面对冷缓存。

候选在 Trace checkpoint 内局部关闭 autocast 缓存，保持 BF16 dtype、FP32 主参数及
一致性／mutation 检查。[极小 MPS 对照](evidence/training-performance-2026-10-22/checkpoint-selective-probe.json)
证实 WY 前向实际执行 8 → 4 次，所有输出与梯度满足既有 BF16 容差；这些是执行次数，
不是编译次数。关闭共享权重缓存改变了梯度累加舍入，不是逐位等价的纯调度优化。
完整首更新诊断 110.50 秒，footprint 峰值下界 12.68 GiB、MPS 张量峰值下界
1.03 GiB，均高于常规 checkpoint。单次诊断不足以证明连续变长更新的稳定收益；
保留它作为显式 benchmark 选项，不进入训练默认路径，也不声称它无效。
[完整更新数值比较](evidence/training-performance-2026-10-22/checkpoint-selective-numerics.json)
对照独立常规首更新：455 项参数、444 项非空梯度的键、shape、dtype 一致且全有限；
全部通过既有 BF16 容差，参数相对 L2 差异 0.0041%、梯度 0.0440%，最大参数绝对
差 0.00103。首步 loss 和监督数量相同，裁剪前 grad norm 10.621863 → 10.621895。

prefer Metal 保持显式可选：它改善本窗口冷启动、新形状耗时及 footprint，但
同形状热中位数比最终默认后端慢约 6%。对真实混合新形状训练可显式启用并继续观察，
不偷偷修改用户环境或默认训练配置。

五次更新动作及价值监督数量逐次相同，loss、梯度、最终参数均有限。
[组合对基线](evidence/training-performance-2026-10-22/update-numerics.json)最终参数
相对 L2 差异 0.087%，梯度 0.426%；末步 loss 为 2.127079 → 2.127088。
Scene padding 改变矩阵物理尺寸与批次归组，在 BF16 下允许浮点舍入差异；
专项测试覆盖 FP32/BF16、checkpoint 开关、完整监督和所有参数梯度。
[Metal 对默认组合](evidence/training-performance-2026-10-22/metal-numerics.json)参数
相对 L2 差异 0.091%，梯度 1.233%，末步 loss 2.126438。跨后端不要求逐位一致；
这些结果只排除有界窗口内的明显异常，不是长期质量或收敛保证。

## 复现

在项目根运行；系统若限制 Metal 设备访问，需要允许基准访问本机 MPS。
仅使用已有数据，不重建数据或执行完整 epoch。

```sh
env -u PYTORCH_MPS_PREFER_METAL PYTHONPATH=src uv run --project . --no-sync python scripts/benchmarks/training_performance.py \
  --config docs/validation/evidence/training-performance-2026-10-22/config.yaml \
  --sequence 0,0,0,1,2 --output /tmp/training-current.json
```

默认后端对照必须在新进程中删除 `PYTORCH_MPS_PREFER_METAL`，不能设为 `0`。
Metal 对照将命令开头的 `env -u PYTORCH_MPS_PREFER_METAL` 替换为
`env PYTORCH_MPS_PREFER_METAL=1`，保留 `PYTHONPATH=src`；不能在删除变量的命令前赋值。采样诊断另加
`--memory-sample-ms 50 --shapes --sequence 0`，并以 `--checkpoint on`、
`--checkpoint off`、`--checkpoint selective` 独立比较。selective 仅用于 MPS/GDN2，
在 Trace checkpoint 内关闭 autocast 权重缓存，并保留 SAC mutation 检查。
可用 `--max-footprint-gib 32` 限制诊断阶段边界的 footprint。

基线固定为 `c0dc800331911bdd0a901f87ef366d20f54e406f` 的 `src/`，仅移植本次
`trainer.py` 的可选计时回调；回调开关的完整更新 loss/梯度/参数逐位等价测试已通过。
通过 `PYTHONPATH=<baseline-root>/src` 选择基线，同一 harness 和冻结配置读取同一数据。
结果记录实际源码树 SHA-256，Git HEAD 仅标识启动目录，不能替代源码身份。
基线首份记录产生时尚未加入 harness SHA 字段；之后的独立复测使用最终 harness，
记录源码与脚本身份。新增采样、形状及 selective 诊断均默认关闭。

```sh
baseline_root=$(mktemp -d /tmp/autospire-baseline.XXXXXX)
git archive c0dc800331911bdd0a901f87ef366d20f54e406f src | tar -x -C "$baseline_root"
cp src/training/trainer.py "$baseline_root/src/training/trainer.py"
env -u PYTORCH_MPS_PREFER_METAL PYTHONPATH="$baseline_root/src" \
  uv run --project . --no-sync python scripts/benchmarks/training_performance.py \
  --config docs/validation/evidence/training-performance-2026-10-22/config.yaml \
  --sequence 0,0,0,1,2 --output /tmp/training-baseline.json
```

如需复核最终参数及梯度，两侧各加 `--save-state /tmp/<name>-state.pt`；按同名张量
比较，relative L2 为 `sqrt(sum((candidate-reference)^2) / sum(reference^2))`。
记录中保留 state 文件 SHA；重型权重文件在核对后清理，不作为后续测试依赖。

```sh
uv run --project . --no-sync python scripts/benchmarks/training_data_equivalence.py \
  --config docs/validation/evidence/training-performance-2026-10-22/config.yaml \
  --baseline-root <baseline-root> --output /tmp/data-equivalence.json
uv run --project . --no-sync python scripts/benchmarks/gdn2_layout.py \
  --baseline-ref c0dc800331911bdd0a901f87ef366d20f54e406f --output /tmp/gdn2-layout.json
```

## 自动检查

全量 `pytest -q` 在真实 MPS 环境运行：2954 passed、617 skipped、1 xfailed、
2 failed（226.40 秒）。两项失败为 `test_loop_config` 与 `test_model_analysis`
硬编码旧示例配置；用户已有的 `trace_layers: 2 / trace_loops: 4` 改动与旧期望
`4 / 2` 不同，已定向复现并核对 Git 差异。没有改回用户配置，也没有修改这两项测试。
真实游戏引擎环境变量在本次验收中删除，依赖它们的集成测试按项目规则跳过。

本次修改的源代码、基准脚本通过 strict mypy，源代码／脚本／测试通过 Ruff；
全部源码 strict mypy 的 115 条存量错误与基线逐条一致（去除增量缓存后核对）。
[检查摘要](evidence/training-performance-2026-10-22/verification.json)记录了命令与限制。
已有 GDN2 MPS、自动求导/fake、布局分桶、Scene/action padding 与联合更新测试
包含在验收范围；未新增高阶自动求导或全模型编译支持承诺。

## 当前限制

本次为有界真实更新与专项数值验收，不宣称长期收敛、整轮耗时改善，
也不宣称历史 65 GB 已被完全解释或解决。既有 GDN2 正式性能和完整首轮训练任务
仍独立保留。
