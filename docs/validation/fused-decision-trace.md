# 融合决策 Trace：有界结构对照

2026-10-26。固定小模型与两个种子的从头对照已完成。融合将Trace位置减半，完整更新吞吐提高5.3%–12.5%；验证动作CE降低，但完整动作准确率未一致改善。融合V的验证MSE更接近常数基线，仍未超过它。8局真实引擎均被操作预算截断，没有自主胜率提升证据；当前结果支持结构可执行和继续有界验证，尚不足以作质量优胜或生产配置性能承诺。

## 范围与预算

基线固定为 `f8893ecbd620ba1e4cfbc7cdcbf7307afd5c669d`。实验脚本仅在基线进程临时替换价值桶：Scene／完整 Action 交替历史保持，价值头只读取 Scene 位置，按每条轨迹的决策平均 Huber，再按轨迹平均；优势权重同样读取动作前 V。未增加永久生产架构。

这是随机初始化的 **607,457／615,713 参数小模型**（原交替／融合），不是 20m 生产配置，也未加载、冻结或复用任何 checkpoint 特征。Scene 宽32、4 heads、1层执行1次、2摘要；Trace 宽64、GDN2 4 heads、key/value16、chunk32、1层执行2次；动作头和值头宽32。共享循环次数、宽度及层数在两臂中固定；融合新增8,256参数（1.36%）。并未固定共有参数逐张量相同的初始化或作等参数量对照，两个种子不能消除此因素。

数据为只读 `replay-traces-all`：3105条记录、2957条 succeeded。先对全部成功来源按玩家或种子连通关系切分（332组，split seed61026，验证组比例20%），再从各侧按长度、run hash确定性选取最短且有真实终局与有效回报标签的4条完整轨迹。固定[清单](evidence/fused-decision-manifest.json)含来源身份、动作数、回报摘要哈希和数据指纹。回报哈希按实际FP32监督字节计算：新实现按奖励累加回报时出现Python float末位差，8条轨迹的实际FP32目标已逐条核实完全相同。训练236动作（57/57/58/64），验证244动作（55/60/62/67）；玩家及种子均不跨两侧。只覆盖 IRONCLAD 与 DEFECT，样本均是短失败轨迹、回报范围窄；4条验证轨迹含3个玩家组。

初始化种子为20261026、20261027。每个种子从头运行3 passes，每条轨迹单独一次全参数更新，共12 updates／708个完整动作；无提前按时间停止或超参数搜索。AdamW lr3e-4、weight decay0.01、全局梯度裁剪1.0；动作损失加1倍价值损失。按pass起点计算的优势渐入系数为0、0、1，温度1、权重范围[0.2,5]且停止梯度。相同系数在融合臂复用。

设备为本机 MPS，PyTorch2.14.1、macOS27.0.1，BF16激活，4个CPU线程，激活checkpoint开启。两臂均关闭 `torch.compile`，仍使用真实GDN2 Metal内核及完整反向；初始评价预热前向，首个训练更新包含首次反向内核成本。训练计时期间无其他已协调的MPS任务。

## 已完成的原交替仅 V 结果

下表为3 passes后的结果；V指标先按每条轨迹平均再平均，动作CE为未加权choice CE总和／含非强制选择的完整动作数，动作准确率采用示范前缀下完整动作全部非强制选择正确的口径。

| 初始化种子 | 训练V MSE / MAE | 验证V MSE / MAE | 训练动作CE / 准确率 | 验证动作CE / 准确率 |
|---|---:|---:|---:|---:|
| 20261026 | 0.001544 / 0.03463 | 0.001854 / 0.03691 | 1.4665 / 44.81% | 1.5463 / 40.69% |
| 20261027 | 0.001142 / 0.02774 | 0.001258 / 0.02780 | 1.3592 / 45.28% | 1.4894 / 37.25% |

常数基线仅使用训练集等轨迹权重均值0.0268675：训练MSE0.00035984、MAE0.0158334；验证MSE0.00051918、MAE0.0215751。两个种子的V均未超过此常数基线。初始→最终训练动作CE分别为1.8545→1.4665、1.7873→1.3592，验证动作CE为1.9807→1.5463、1.9420→1.4894。少量更新产生拟合改善，但不是完成价值学习的证据。

| 初始化种子 | 全更新累计秒数 | 完整动作/秒 | 更新/秒 | Trace位置/pass | 训练阶段进程峰值RSS |
|---|---:|---:|---:|---:|---:|
| 20261026 | 8.3061 | 85.24 | 1.445 | 472 | 2317.34 MiB |
| 20261027 | 8.0740 | 87.69 | 1.486 | 472 | 2456.56 MiB |

计时包括重新编码Scene／Action、Trace、动作和值损失、反向、裁剪、AdamW及设备同步，不含磁盘读取、独立评价和引擎I/O。不是单独Trace kernel计时；首个更新2.37／2.06秒，其余更新约0.44–0.69秒。进程RSS为操作系统高水位，包含导入、数据和初始评价；不是独立GPU峰值。

内存采样与上述计时分开：在全部模型评价后再做一次独立、丢弃结果的64动作完整更新，每10ms采样 `torch.mps.current_allocated_memory()`、`driver_allocated_memory()` 和本进程物理footprint。种子26／27分别测得 allocated峰值15.59／19.21MiB、driver峰值129.47／129.39MiB、footprint2514.10／2492.78MiB。采样不能保证捕获持续时间不足10ms的瞬时峰值；这些数值不可相加，额外探针更新不进入拟合预算、性能计时或引擎评价。

每种子在真实引擎固定种子套件中评估IRONCLAD、DEFECT各1局，greedy、ascension0、2引擎／batch2、每局80次原生操作或30秒、单次请求10秒。种子26两角色分别到第7／7层；种子27到第5／9层。**全部4局均因80操作预算截断，胜率0/4、死亡0、引擎错误0**。这里的timeout是预算截断而非30秒墙钟超时；没有完整结局，不能据此判断自主胜率。

逐种子完整初始、逐pass、最终指标及有界游戏结果见[种子20261026](evidence/fused-decision-alternating-seed20261026/result.json)和[种子20261027](evidence/fused-decision-alternating-seed20261027/result.json)。重复的引擎恢复journal已在提取运行时身份和结果后删除，没有保留逐动作完整trace。

## 融合仅 V 与配对结果

融合源码运行自`/private/tmp/autospire-fused-01/src`，原交替运行自固定基线源码，两个进程的`PYTHONPATH`均明确指向各自版本。每条证据记录源码Python树SHA256；融合树为`9d1a7b3ccc163be5b11a90e26abd253ad56bb433800b634e6dd40b01623bc730`，原交替树为`05692be43a22cd1451f205eaded7d7db15e3769b035fc2dcd2ca478be6d27ce3`。融合实验运行时生产改动尚未提交，树摘要在两次运行结束、整合前核对；后续源码变化需区分是否影响该证据。

| 初始化种子 | 训练V MSE / MAE | 验证V MSE / MAE | 训练动作CE / 准确率 | 验证动作CE / 准确率 |
|---|---:|---:|---:|---:|
| 20261026 | 0.0003830 / 0.01619 | 0.0005202 / 0.02141 | 1.3818 / 41.04% | 1.4892 / 35.29% |
| 20261027 | 0.0004440 / 0.01763 | 0.0005404 / 0.02092 | 1.3055 / 46.70% | 1.4443 / 37.75% |

融合的初始→最终训练动作CE为1.8538→1.3818、1.8295→1.3055，验证CE为1.9727→1.4892、2.0116→1.4443。两个最终验证CE均低于对应基线；完整动作准确率分别下降5.40个百分点、上升0.49个百分点。融合初始V MSE也已低于原交替，因此最终V误差差异不能直接解释为更快收敛或更优价值表示。两个融合种子的验证MSE仍略高于常数MSE0.00051918，MAE略低于常数MAE0.0215751，尚未形成稳定的价值质量优势。

| 初始化种子 | 全更新累计秒数 | 完整动作/秒 | 相对原交替吞吐 | Trace位置/pass | 训练阶段进程峰值RSS |
|---|---:|---:|---:|---:|---:|
| 20261026 | 7.3840 | 95.88 | 1.1249× | 236 | 2219.45 MiB |
| 20261027 | 7.6687 | 92.32 | 1.0529× | 236 | 2002.19 MiB |

Trace位置减半并未让完整更新速度加倍。Scene／Action编码、动作解码、优化器和其他成本仍存在；这是短轨迹、小模型、未启用torch.compile的完整更新实测，不能外推生产模型。基线临时V桶直接按有效长度构造，融合使用生产capacity桶，这一小部分值头padding差异也包含在真实成本中。没有重复性能统计或置信区间，5%–12%的波动范围不支持精确加速承诺。

融合独立探针的allocated峰值16.70／15.87MiB、driver峰值129.39／121.41MiB、footprint2503.57／2503.71MiB。原交替与融合的footprint约2.5GiB且driver约121–129MiB，未显示清楚的一致内存优势；RSS还受导入、编译和进程历史影响。所有数值使用与基线相同的分离计时／10ms采样方法。

融合种子26到第7／7层，种子27到第7／9层，两种子平均7／8层；对应原交替平均7／7层。融合4局同样全部80原生操作预算截断、胜率0/4、死亡0、引擎错误0。少量截断前的层数差异不能证明完整游戏质量提升。

原始融合结果见[种子20261026](evidence/fused-decision-fused-seed20261026/result.json)、[种子20261027](evidence/fused-decision-fused-seed20261027/result.json)；[汇总JSON](evidence/fused-decision-summary.json)保留四组指标和配对吞吐比值。没有开展额外长训练或通过扩大引擎预算追求有利结果。

## 复现与验证

### 实现与检查范围

生产实现提交为 `aa9b6d7`，集成审查基点为 `f8893ec`（保留实施前工作区内容的快照）。对运行时源码摘要复核后确认：实验结束至该实现提交的唯一 Python 源码差异是 `training/config.py` 将默认入口改为现存的 `scene-trace-20m.yaml`；将此文件还原为基线内容后，整个 `src` 树摘要与融合实验记录完全匹配。因此该默认路径修正不影响已测模型或训练设置。

实际 MPS 定向检查通过 11 项，覆盖 GDN2 FP32/BF16 策略优化、SDPA/GDN2 批量会话和编译推理。CPU 大组完成 1,369 项、跳过 164 项后，在已有子进程测试处停滞并中断；随后补查后半组及相关回归。会话专项 28 项、缓存长度 sidecar 12 项、修正默认配置后的入口与资源检查 12 项通过。不同定向组有重叠，不累加为独立测试总数。

全仓 Ruff 通过。严格 mypy 与固定基线逐条比较相同：12 个文件共 113 个存量错误，没有新增类型错误。两个 `query_reuse` 的 BF16 梯度容差用例仍失败；固定基线也存在相关编译/BF16失败。沙箱中的预处理子进程失败与停滞也已在基线复现，因此没有宣称全仓测试全部通过。未验证 CUDA、长训练、完整游戏胜率或 20m 生产配置的性能。

独立双轴审查：Standards 无需修复的发现；Spec 发现一处奖励诊断边界问题——更远的缺失进度不应抹去已确认的前缀转移奖励。修复提交 `1ff0554` 已通过原审查者复核；45 项相关测试通过，8 条完整实验轨迹的 FP32 目标哈希逐条不变。该修复只保留缺失边界之前已知的诊断奖励，MC 监督仍屏蔽整条不完整轨迹。实验记录对应修复前源码摘要，其完整轨迹训练计算未受影响。

实际执行的关键检查命令如下，工作目录为被检查源码的项目根；各命令均设置 `UV_CACHE_DIR=/private/tmp/autospire-fused-uv-cache`、`UV_PROJECT_ENVIRONMENT=/Users/unlikely/projects/AutoSpire/.venv` 和 `PYTHONPATH=src:.`。MPS 命令另设 `TORCHINDUCTOR_CACHE_DIR=/private/tmp/autospire-fused-01-inductor`，并在允许设备访问的权限下运行。

```sh
uv run --project . --no-sync pytest -q tests/policy/test_progress_returns.py tests/policy/test_complete_action_value.py tests/policy/test_value_buckets.py tests/training/test_value_training.py
uv run --project . --no-sync pytest -q tests/policy/test_policy_session.py tests/policy/test_batched_policy_session.py -k 'not mps' tests/policy/test_progress_returns.py
uv run --project . --no-sync pytest -q tests/policy/test_batched_policy_session.py tests/policy/test_gdn2_policy.py::test_gdn2_mps_complete_policy_optimizer_update tests/policy/test_trace_precision.py -k mps
```

从待测源码项目根执行，`PYTHONPATH`必须指向该版本的`src`。以下是历史实验实际环境形式；`prepare`与`run`输出路径必须不存在。2026-10-27 集成时，历史 `.local/data/replay-traces-all` 已不在当前目录，历史清单与证据仍保留；不能用新的合并数据替代后宣称复现同一结构对照。当前可用数据上的独立集成冒烟见文末。

```sh
UV_CACHE_DIR=/private/tmp/autospire-fused-uv \
UV_PROJECT_ENVIRONMENT=/Users/unlikely/projects/AutoSpire/.venv \
PYTHONPATH="$PWD/src:$PWD" \
uv run --project . --no-sync python scripts/diagnostics/fused_decision_compare.py prepare \
  --dataset /Users/unlikely/projects/AutoSpire/.local/data/replay-traces-all \
  --output docs/validation/evidence/fused-decision-manifest.json

UV_CACHE_DIR=/private/tmp/autospire-fused-uv \
UV_PROJECT_ENVIRONMENT=/Users/unlikely/projects/AutoSpire/.venv \
PYTHONPATH="$PWD/src:$PWD" \
uv run --project . --no-sync python scripts/diagnostics/fused_decision_compare.py run \
  --arm alternating-v --seed 20261026 \
  --dataset /Users/unlikely/projects/AutoSpire/.local/data/replay-traces-all \
  --manifest docs/validation/evidence/fused-decision-manifest.json \
  --output /private/tmp/fused-decision-reproduction-20261026 \
  --engine /Users/unlikely/projects/AutoSpire/vendor/sts2-cli \
  --dotnet /Users/unlikely/projects/AutoSpire/.local/runtime/dotnet/dotnet
```

融合臂用其源码路径与`--arm fused-v`，复用相同清单，其余参数相同；第二次将seed改为20261027。MPS在当前沙箱内不可见，实测需使用已授权的沙箱外设备访问。数据与原项目环境均只读使用。

已通过脚本ruff检查和`MYPYPATH=src ... mypy --strict --follow-imports=silent scripts/diagnostics/fused_decision_compare.py`。独立张量检查验证了基线adapter的Scene-only Huber归约、奇数Action位置无直接价值梯度、每动作一个公开V与AWR停止梯度。四个MPS/GDN2完整训练及8局真实引擎有界运行均完成。

结构对照的本轮有界预算已完成。保留融合实现继续下一阶段验证具有可执行性依据，但本轮不足以确认质量优胜或作生产性能承诺。未运行长训练、完整游戏胜率评估或生产20m配置性能测试；正确性、保存恢复与更广契约测试由生产实施验收记录另行说明。


## 后续：硬标签动作 Softmax 数值修复

2026-10-26，用户要求将 [A Fix for Softmax and Cross-Entropy](https://jonbarron.info/softmaxfix/) 的硬标签数值修复用于新架构，提交 `e892586`。这不属于上面的架构对照，也不改变数学优化目标或模型参数。普通候选、多选、Crystal、监督及采样／log-prob 重算共用稳定公式；Attention 与软标签蒸馏未改。

实现排除一个 argmax，以常量零替换该位置，用 `log1p` 累加其他项。合法候选显式传入，单候选损失及梯度精确为零，非法 padding 不参与归约，合法 NaN/Inf 仍暴露为错误数值。对于 `[9,-9,-9]`，损失为 `3.0459959e-8`、目标梯度为 `-3.0459959e-8`，未被舍入成零；梯度和接近零。

实际编译检查发现 PyTorch 2.14.1 的 MPS Inductor 将 `log1p(x)` 降为 `log(1+x)`，导致原问题重现。仅在 MPS 编译且归约结果 `x<=1` 时采用恒等式 `2*atanh(x/(2+x))`；另将有效性检查合并为一次候选轴归约，避开动态 singleton 布尔归约的 codegen 错误。未修改 PyTorch 安装、添加依赖、增加编译入口或手写 TileLang 内核。

检查包括：实际 CPU/MPS、FP32/BF16、eager/AOT/Inductor 数值矩阵和动态 Crystal 共22项通过；动作相关组49项通过、3项跳过；更广组688项通过、170项跳过，仍有两个已确认的基线 BF16 梯度容差失败。实际 MPS Inductor 在线采样与重算一致。Ruff通过，新增模块严格mypy通过，全src仍是基线113个错误。独立审查无未解决发现，并专项复核了两个编译器修正。

同一数据、种子与12次完整更新预算的短测如下。首次更新包含反向内核初用成本；后11步时间不是严格稳态统计。MPS执行已协调独占，但不同运行的CPU负载没有严格隔离。

| 数值版本 | 12次更新总秒数 | 完整动作/秒 | 去掉首步后的11次更新秒数 |
|---|---:|---:|---:|
| 原公式，融合模型 `e2498ff` | 7.5405 | 93.89 | 5.5910 |
| 初版稳定公式，非最终代码 | 7.9550 | 89.00 | 5.7299 |
| 最终稳定公式 `e892586` | 6.9527 | 101.83 | 4.8832 |

短测波动不能支持精确的速度收益或回退结论。正确版本的编译算子在不同形状上也有快有慢，目前没有足够证据说明它构成整体训练的明显瓶颈，因此暂不增加 TileLang 维护成本。上述架构对照的5.3%–12.5%收益对应数值修复前版本，不与此处数字叠加。此次未运行新的完整游戏质量评估，不能声称胜率改善。

完整更新沿用本页复现命令，分别使用 `e2498ff` 和 `e892586` 源码、`--arm fused-v --seed 20261026`，省略 `--engine/--dotnet`，输出到独立目录。数值回归入口为 `tests/policy/test_action_numerics.py`；实际编译候选变长回归位于 `tests/policy/test_crystal_policy.py`。逐步耗时、源码摘要、完整指标以及有效编译微基准和复现代码保存在[本次数值修复证据](evidence/fused-decision-softmax-fix-2026-10-26.json)；错误lowering版本的编译耗时未作为有效证据。


## 2026-10-27：当前启动目录集成验收

融合实现已由 `417c726` 合并到当前工作区快照 `38e4da9`，配置与回归后续为 `0bb988e`；主目录已 fast-forward 至此版本。保留后续的公开命令稳定贪心同分、Huber／半均方误差、独立验证、多难度游戏评估和凑批窗口。价值诊断改为每决策一次的 `decision_*`。当前生产 YAML 保留 Scene 192／Trace 768 宽度、Scene 4 层重复 2 次及原预算，输出为独立 `.local/training/scene-trace-20m-v16`。旧工作树、模型和实验产物未改。

本次 CPU 集成检查按风险补查，组间有重叠，不合计通过数：

- 核心价值、奖励、稳定贪心与损失配置组 100 通过／1 跳过。TDD red 已在基线公开 `supervise` 入口确认单决策有两个价值位置；融合后为一个。
- 广组中断前 1,423 通过／173 跳过；沙箱阻止子进程与 Numba 缓存写入，另有 Crystal 固定随机夹具前提变化和两个 BF16 容差失败。子进程、缓存与 Crystal 定向补查在授权环境中 48 通过／1 跳过。
- 训练、CLI、编码与监控后半组 1,347 通过／1 跳过；其中 6 处陈旧配置断言更新后，相关配置与价值／贪心回归组 169 全通过。
- 两个 `test_query_reuse` BF16 梯度容差用例在原目录基线也复现相同用例失败（2 失败／7 通过），未扩大容差。`ruff check --no-cache src tests scripts` 通过；全仓另有历史 evidence 脚本 5 条 lint。严格 mypy 仍为未改模块的 113 条错误／12 文件。没有宣称全仓全绿。

主代理在实际 MPS 上执行如下检查，**28 通过／64 未选中，31.30 秒**，覆盖 packed GDN2、完整策略和 Scene attention 的对应设备路径：

```sh
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -m pytest \
  tests/policy/test_packed_trace.py tests/policy/test_gdn2_policy.py \
  tests/encoding/test_scene_attention_integration.py \
  -k 'mps or same_capacities' -q
```

另在当前原目录使用新的只读合并数据 `.local/data/replay-traces-merged-20261026` 运行固定预算的融合集成冒烟。[清单](evidence/fused-integration-20261027/manifest.json)与[完整结果](evidence/fused-integration-20261027/result.json)独立保存，不替换上面的历史两臂证据。实际 Python 源码树 SHA256 为 `430d92cf68d5153686971a6bc7967f48aae57d8f71a13b4737fc58869ffa8de2`，记录的导入路径为当前主目录 `src/policy/scene_trace.py`。

此轮使用原报告的 615,713 参数小模型，PyTorch 2.14.1、MPS／BF16、GDN2、初始化种子 20261026、AdamW；按种子分组划分后选 4 条训练、4 条验证完整轨迹，玩家可以跨两侧。训练每 pass 213 个完整动作，3 passes 共 12 次完整更新；每 pass 也是 213 个 Trace 位置。验证 323 个完整动作。该数据身份及选中轨迹与历史结构对照不同，**本轮用于确认合并后的训练、价值和引擎接口可执行，不是质量或吞吐对照**。

| 指标 | 初始 | 3 passes 后 | 训练集常数预测在验证集的误差 |
| --- | ---: | ---: | ---: |
| 验证未加权动作 CE | 2.16162 | 1.70663 | — |
| 验证完整动作准确率 | 16.90% | 35.17% | — |
| 验证 V MSE | 0.00604329 | 0.000469718 | 0.000457668 |
| 验证 V MAE | 0.0747202 | 0.0185490 | 0.0181925 |

验证 V 仍略差于训练集拟合的常数基线，不能由短程动作拟合改善推断自主质量。12 次更新计时累计 5.9170 秒，包含首次反向内核成本且关闭 `torch.compile`；完整记录中的速度与分离内存探针只描述本次运行，不和旧数据实验作配对比较。

真实引擎为当前 `vendor/sts2-cli` 与 `.local/runtime/dotnet/dotnet`，IRONCLAD／DEFECT 各一局，ascension 0、greedy、2 引擎／batch 2、每局 80 次原生操作或 30 秒、单次请求 10 秒。两局均正常运行至 **80 次原生操作预算截断**，分别到第 5／7 层；引擎错误 0，胜利／死亡均 0。结果中的 timeout 表示操作预算耗尽，不是实际终局；没有完整游戏胜率结论。

从当前项目根可按以下命令复现；使用新的、不存在的输出目录，实际 MPS／引擎访问须在允许设备和子进程的环境中执行：

```sh
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python scripts/diagnostics/fused_decision_compare.py prepare \
  --dataset .local/data/replay-traces-merged-20261026 \
  --output .local/diagnostics/fused-integration-reproduce-20261027/manifest.json
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python scripts/diagnostics/fused_decision_compare.py run \
  --dataset .local/data/replay-traces-merged-20261026 \
  --manifest .local/diagnostics/fused-integration-reproduce-20261027/manifest.json \
  --output .local/diagnostics/fused-integration-reproduce-20261027/fused-smoke \
  --arm fused-v --seed 20261026 --passes 3 --device mps --precision bf16 \
  --engine "$PWD/vendor/sts2-cli" --dotnet "$PWD/.local/runtime/dotnet/dotnet"
```

独立双轴审查覆盖 `38e4da9...0bb988e`：Standards 与 Spec 均无实质发现。随后仅补本文、任务记录、必要 JSON 证据及训练指南／配置注释澄清，待主代理最终差异核对。未开展新的配对结构实验、生产配置性能测试、CUDA、长训练或完整游戏质量评估。
