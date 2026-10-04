# 模型结构与验证

2026-10-02 的模型与基准记录；数值对应当时词表和目录，不代表当前重放数据上的新训练结果。当前数据验收见 [重放 V1](replay-v1-100.md)。

2026-10-04 已改用[共享身份词表](vocabulary.md)，补全非战斗静态类别并更新 tensor schema。以下历史参数量、性能和旧 checkpoint 不代表这次接口修复后的训练成绩；最新数据见[决策提取](replay-decisions.md)。

## 实现边界

`PolicyModel` 从随机权重初始化：实体属性拼接投影和三轮非线性有类型关系消息（求和保留数量） → 两层双向 Transformer → 一层带交叉注意力的动作解码器。默认维度 64、4 heads、FFN 256、FP32，共 319,803 个参数（使用本次目录与样本词表）。

复用 Transformers 5.18.0 的 `BertEncoder`、`BertConfig`、`PreTrainedModel` 和 checkpoint 生命周期，注意力使用 PyTorch 2.14.1 SDPA。[BERT 文档](https://huggingface.co/docs/transformers/model_doc/bert)说明解码与交叉注意力配置；[自定义模型文档](https://huggingface.co/docs/transformers/custom_models)说明配置与权重保存机制。项目直接使用 Transformer 层栈，不使用文本 tokenizer、BERT 词向量或语言模型预训练权重。观察侧无位置向量；只有动作前缀添加顺序向量。

观察通过 `encode` 计算一次。`score` 读取固定观察、已选前缀及其合法候选；符号分类与实体指针评分合并后仅保留合法项。`loss` 对实际动作前缀做教师强制；`act` 逐步解码直到动作完整。候选评分和前缀实体读取使用批量 gather，避免逐候选 GPU 索引。关系投影收到非零梯度，实体重排保持对应指针分数。

## 协议与目录

`data/catalog-24724944.json` 通过原生已初始化 ModelDb 导出 1,660 个注册 ID 及 20 类静态类别字段，约 135 KB；仅含静态定义，无隐藏运行状态或 RNG。复现脚本 `scripts/capture_catalog.py`。`Vocabulary.with_catalog` 将静态类别与指定观察语料的运行时键合并，随后冻结索引；目录哈希与完整类别映射随模型配置保存。

目录不声称枚举了每种动态事件页面/选项键或所有运行时属性组合。未见的运行时类别仍明确报错，须在训练前补充语料并重建版本化词表，不能中途扩表改变已有索引。批处理携带词表指纹；模型拒绝不匹配映射。配置另保存布局、数值方案、尺度与动作符号的 schema 指纹，并拒绝不兼容值。

实体与动作前缀具有可配置资源上限；当前默认 4,096 个实体、512 个前缀位置。该上限是明确失败的协议防线，不是已验证的最大吞吐/内存容量。未知关键字段、版本、类别以及超限分别在观察、collate 或模型入口失败。

终局可编码为胜负实体；原生死亡样本在 `terminal.json`。终局解码返回空动作，提交被拒绝；不把终局当作待行动状态。

## 验证与性能

本机 M4 Pro，macOS 26.6.2；MPS 必须在允许访问本机 GPU 的进程中执行，未启用 CPU fallback。五项模型测试全部通过：训练与合法动作解码、保存加载一致性、实体重排与前缀依赖、CPU/MPS 前向一致性与有限梯度、版本/词表/资源失败路径及终局行为（部分检查合在同一项）。CPU/MPS FP32 比较使用 `atol=rtol=2e-4`。

基准使用 33 个真实受控观察，九类决策、五角色，56–131 个实体；按实体数分桶，batch=4（末桶可更小），2 次预热、10 次测量。模型训练包含 forward、loss、backward、AdamW；张量准备与传输另计。数据见 [CPU 基准](policy-cpu-08.json) 与 [MPS 基准](policy-mps-08.json)。

| 指标 | CPU，4线程 | MPS |
| --- | ---: | ---: |
| 训练观察/秒 | 280.1 | 8.4 |
| 完整动作解码观察/秒 | 942.6 | 32.1 |
| 训练步中位数 | 13.6 ms | 197.5 ms |
| 进程最大 RSS | 365.6 MB | 1046.6 MB |
| MPS 当前张量/驱动分配 | — | 7.0 / 83.3 MB |

这是短程、极小模型的探索性测量。MPS 路径正确，但此规模的小算子与调度成本较高，CPU 更快；不能外推到更大 batch 或模型。当前 MPS 分配不是峰值显存。

修复前已单独记录的引擎单次测量（没有混入本次模型基准）：开局 1,501 ms、Neow 选择 18.6 ms、进入战斗 48.3 ms、结束回合 31.9 ms。引擎耗时未混入模型吞吐，也不将四次测量当作完整采样分布。

复现入口：

```sh
uv run --project . pytest tests/test_policy.py
uv run --project . python scripts/benchmark_policy.py --device cpu --steps 10 --output .local/cpu.json
uv run --project . python scripts/benchmark_policy.py --device mps --steps 10 --output .local/mps.json
```

本票不包含策略训练至通关、胜率评估或完整强化学习系统。静态目录与小样本验证不能证明所有游戏机制已穷尽覆盖。

最终审查修复了单跳线性关系传播造成的卡包歧义。回归覆盖属性归属交换、属性类别/数值配对以及重复关系数量；schema 指纹随算法更新，旧 checkpoint 会明确拒绝。新增 `reward_screen` 的领取、跳过和离开符号；奖励原生多级提示包含在最终样本中。初始验收全套 43 项测试（含 MPS 和真实引擎）通过；当前覆盖与测试入口见 [协议验证](protocol.md)。

## 首次行为克隆实验（历史基线）

2026-10-02 对最初 100 条公开日志提取 11 局、21 场战斗、345 个动作，训练 8 个 epoch。CPU 4 线程、batch 16、AdamW、学习率 0.0003、随机种子 42；按已知玩家和种子分组，训练 8 局、验证 3 局。详细指标保留在 [bootstrap 证据](bootstrap-100.json)。

训练使用 182 个动作；验证原有 163 个，其中 98 个因旧词表未覆盖类别被排除，剩余 65 个动作、51 个非强制决策。验证 token 交叉熵从 0.7656 降至 0.5632，非强制完整动作匹配率从 1.96% 到 39.22%（20/51）。这些指标只说明旧训练管线可运行，不能作为当前数据、词表或自主通关能力的成绩。缺少玩家标识时也不能保证玩家独立性。

后续补齐了固定类别、目录和动作映射，重放 V1 已重新筛选数据并通过全量编码审计，但没有重训模型。2026-10-04 已清理旧的 `.local/bootstrap-100/` 原始日志、转换结果和检查点，仅保留历史指标。当前训练使用 `.local/replay-decisions-2026-10-04/`，入口见下文。

## 调整训练配置与 Muon

训练入口支持 `--dimension`（默认 64）、`--encoder-layers`（2）、
`--decoder-layers`（1）、`--heads`（4）。维度必须能被头数整除。
FFN 宽度固定为维度的 4 倍，实体类别嵌入宽度和关系传播轮数仍由协议实现固定。
`--max-entities`（4096）和 `--max-action-tokens`（512）是资源上限，
不是截断长度；越界报错。完整模型配置随 checkpoint 保存。

默认优化器仍为 AdamW，便于复现旧入口行为。传入 `--optimizer muon` 启用
PyTorch 原生 Muon：隐藏线性层的二维权重使用 Muon，所有嵌入、归一化、
偏置以及符号／指针输出头使用 AdamW。两个优化器共用一次反向传播和全局梯度裁剪。
参见 [PyTorch Muon 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)。
若环境没有原生 Muon，明确报错，不静默退回 AdamW；当前锁定的 PyTorch 2.14.1 支持它。

以下命令使用当前模型尺寸和最新数据；学习率是实验起点，尚未在完整数据上调优：

```sh
UV_CACHE_DIR=.local/uv-cache uv run --project . python -u scripts/bootstrap_policy.py \
  --dataset .local/replay-decisions-2026-10-04 \
  --output .local/train-muon-d64 \
  --dimension 64 --encoder-layers 2 --decoder-layers 1 --heads 4 \
  --optimizer muon --muon-lr 0.02 --muon-momentum 0.95 \
  --lr 0.0003 --weight-decay 0.01 --epochs 8 --batch-size 16
```

`--lr` 控制 AdamW 学习率，`--muon-lr` 单独控制 Muon；权重衰减同时应用于两者。
Muon 使用原生默认的 Nesterov、5 次 Newton–Schulz 迭代及默认学习率缩放规则。
训练默认使用 CPU、4 线程、种子 42，可由配置调整；training.seed 控制初始化和训练打乱，data.split_seed 独立控制数据划分。
可将维度改为 128 做容量对照，头数仍可为 4；同时更换输出目录以保留实验结果。
增大维度会提高参数量及内存开销，不能直接沿用不同尺寸的旧权重。

指标写入输出目录的 `bootstrap-metrics.json`，包含训练参数、优化器分组参数量和每轮指标；
模型在全部 epoch 完成后写入 `model/`。不传 `--output` 时仍写入数据集目录。
非恢复运行使用已有训练产物的输出目录会被拒绝，避免覆盖模型或混合曲线；支持下述断点续训；尚无自动最佳模型保存。


## YAML 实验配置与训练可视化

完整配置示例位于 [muon-d128.yaml](../../configs/train/muon-d128.yaml)。
在项目根目录执行：

```sh
uv sync
UV_CACHE_DIR=.local/uv-cache uv run --project . python -u scripts/bootstrap_policy.py \
  --config configs/train/muon-d128.yaml
```

命令行参数优先于 YAML，YAML 优先于默认值。比如对照更大模型：

```sh
uv run --project . python -u scripts/bootstrap_policy.py \
  --config configs/train/muon-d128.yaml \
  --dimension 128 --output .local/training/muon-d128
```

YAML 按 model、optimizer、training、data、output、logging 分组；
未知字段、重复键、错误类型及无效参数会报错。相对路径统一相对于启动工作目录
（上述命令使用项目根），不相对于 YAML 文件。最终生效配置包含所有默认值和覆盖值，
保存在输出目录的 resolved-config.yaml，可作为下一次运行的配置，但需覆盖输出目录。
旧的纯命令行启动方式继续支持。

training.device 可选 cpu、mps、cuda；不可用的设备明确报错，不自动回退。
模型、输入及保存后重载模型都使用指定设备。当前新增训练流程只在 CPU 上验收，
Muon 的 MPS/CUDA 运行尚未验证。training.threads 控制 PyTorch CPU 线程数。

默认开启 TensorBoard。在另一个终端启动：

```sh
uv run --project . tensorboard --logdir .local/training --host 127.0.0.1 --port 6006
```

浏览器打开 http://127.0.0.1:6006，可比较该目录下不同实验。
事件文件位于每个实验的 tensorboard/。接入使用
[PyTorch SummaryWriter](https://docs.pytorch.org/docs/stable/tensorboard.html)。

- step 横轴：训练 batch 的 token 交叉熵、裁剪前梯度范数、Muon/AdamW 各自学习率。
- epoch 横轴：训练／验证 token 交叉熵、验证完整动作匹配率、随机合法前缀基线、
  非强制决策数、每轮训练耗时（不含验证）。
- 初始验证记录在 epoch 0，之后每轮写入并刷新；有效配置记录在文本面板。

logging.log_every（默认 50）控制 step 指标与终端进度的记录间隔，
每轮第一个 batch 也记录；事件最多约 10 秒自动刷新一次。
加载数据及初始验证期间有阶段提示，曲线需等待对应计算完成。
设置 logging.tensorboard: false 或传 --no-tensorboard 可关闭事件写入，
JSON 指标与最终配置仍保留。writer 在正常结束或异常退出时关闭。
这些是离线模仿指标，不代表自主游戏胜率。


## 流式读取与数据拆分

训练不再缓存全部 Observation 和 ActionSpace。先流式扫描训练来源构建词表，
再逐条预检查训练／验证来源，保留计数和类别错误统计；之后每轮重新打开压缩文件。
完整预检查仍发生在第一次训练前，因此启动需要扫描时间，但不会保留全部样本。
验证来源不参与词表构建；缺失类别默认失败，显式允许排除时仍记录准确排除数。
动作合法性、关系与编码检查保持启用。

data 配置支持：

```yaml
data:
  dataset: .local/replay-decisions-2026-10-04
  shuffle_buffer: 256
  validation_fraction: 0.2
  split_seed: 42
  allow_vocabulary_exclusions: false
```

- shuffle_buffer 是常驻打乱缓冲区的样本数上限（正整数），不是字节上限。
  每轮先打乱训练来源顺序，再用有界缓冲区混合样本；每条样本恰好使用一次，
  包括最后不足一个 batch 的部分。它不是全局均匀随机排列。
  内存主要取决于缓冲区、batch、词表和模型；轨迹索引与统计仍常驻内存。
- validation_fraction 表示分给验证集的玩家／种子连通组比例，必须在 0 和 1 之间；
  四舍五入并保证训练、验证至少各一组。由于组大小不同，样本比例不保证恰好相同。
  目前只有训练集与验证集，没有额外测试集。
- split_seed 固定时，相同来源列表和比例产生相同划分；调整 training.seed 不改变划分。
  数据集来源变化后划分可能改变。共享玩家或种子的轨迹始终留在同一集合；
  仅一组时明确拒绝训练，不回退到逐样本随机划分。
- 验证集按来源顺序流式读取，不打乱。实际 run 划分、可用样本数和排除数仍写入
  bootstrap-metrics.json；现有数据目录中的 split.json 不会自动导入。

命令行对应 --shuffle-buffer、--validation-fraction、--split-seed。
减小缓冲区能降低样本常驻内存，代价是混合程度下降；每轮重新解压和编码也增加 CPU/I/O 开销。


## Step 检查点与断点恢复

配置文件支持以下设置（示例已启用）：

```yaml
checkpoint:
  every_steps: 100
  every_epoch: true
  keep_last: 2
  resume: ""
```

every_steps 表示每完成多少次优化更新保存一次，0 关闭按 step 保存。
every_epoch 控制完整训练和验证一轮后额外保存。
keep_last 为保留的最近检查点份数，至少为 1。
文件写入临时文件后原子替换，再清理超出份数的旧文件。
检查点位于输出目录 checkpoints/，文件名带累计 step 和下一步所在 epoch。
两种保存触发点均计入保留份数。

中断后，把 resume 改成 latest（从同一输出目录选择最近检查点），
或在命令行传 --resume latest；也可指定某个 .pt 文件路径。
恢复旧于当前输出最新记录的检查点时需指定新输出目录。
epochs 是目标总轮数，不是追加轮数；可以增加。
模型、优化器、batch 大小、种子、数据拆分及设备等训练参数必须保持一致；
保存频率、日志参数和输出目录允许改变。

检查点包含模型、Muon/AdamW 状态、Python/PyTorch/设备随机数状态、
global step、轮内累计损失、指标历史，以及打乱缓冲区索引和读取进度。
恢复会重新做词表及数据检查，并校验来源文件内容与目录的哈希，
拒绝数据、词表或 schema 变化。缓冲区通过重新扫描当前轮已读取部分来重建，
不重新执行这些样本的梯度更新；因此恢复不是即时跳转，压缩数据扫描仍有成本。
缓冲区排空阶段和最后不足一个 batch 的恢复也受支持。

恢复后的 TensorBoard 写入同一实验目录下独立 resume 子运行，
以避免旧事件中的 step 与 epoch 两种坐标混淆。模型更新指标保持累计，
轮内恢复的 train_seconds 只统计本次进程执行该轮的耗时。
CPU 测试验证了模拟轮内中断后，最终参数与不中断训练逐元素相同；
MPS/CUDA 续训尚未在本机验收。训练进程仍须重新启动，旧进程不会自动应用新代码。

## 终端进度与 Ctrl+C

终端使用 Rich 显示一条阶段进度和最近 6 条日志的固定面板，
包含词表构建、覆盖检查、训练 batch、验证 batch 和最终保存阶段。
不再连续打印 JSON；完整指标仍写入 JSON 和 TensorBoard。
logging.log_every 控制 step 摘要和 TensorBoard step 指标频率，进度每个 batch 更新。

训练更新期间第一次 Ctrl+C 请求安全停止：完成当前 batch 的两个优化器更新，
立即保存一个检查点（不受 every_steps 间隔限制），关闭日志 writer 后以退出码 130 退出，
不打印 KeyboardInterrupt traceback。随后可用 --resume latest 恢复。
再次 Ctrl+C 将立即中断，保留此前已完整写入的检查点，不保存半次更新。

预检查、验证或最终模型保存阶段收到 Ctrl+C 会直接干净退出；
这些阶段不尝试将进行中的操作写成新检查点。没有已保存检查点时，
需要重新启动；有检查点时从最近一次完整保存恢复。正在运行的旧进程必须重启才会采用新行为。
