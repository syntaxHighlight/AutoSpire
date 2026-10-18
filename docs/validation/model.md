# 模型结构与验证

> 历史验证记录：下述旧模型、配置和命令已退役。当前入口见 [Scene／Trace](scene-trace.md)。

## 当前结构：分离头、SwiGLU、关系偏置与 GRU

`configs/train/muon.yaml` 使用 d64、10 层 encoder、2 层 decoder、4 个注意力头，
身份／类别／数值嵌入宽度为 32/16/16。此前预检查词表对应 2,738,751（约 274 万）参数；
新起点的精确值随冻结词表与资源上限变化，训练报告会记录。输出目录为
`.local/training/imitation-baseline`。旧运行已归档，新的起点从头训练。
当前资源上限为 2,048 个实体和 128 个动作 token；
这不表示每个 batch 都填充到上限。

- 保留三轮共享参数的 GELU 消息网络、求和聚合和 GRU 更新。
- encoder/decoder 的 FFN 使用 Transformers `LlamaMLP` 的 SwiGLU，
  中间维度为 4d；保留 BERT 原有残差、LayerNorm 和 SDPA 注意力。
- encoder 的每个注意力头加入有向关系偏置，跨层共享，零初始化。
  对 source→target，`[target, source]` 表示接收者读取来源，反向使用独立参数；
  多种关系累加，无边为零偏置，仍允许全局注意力。padding 保持屏蔽。
  实现参考 [Graphormer GraphAttnBias](https://github.com/microsoft/Graphormer/blob/main/graphormer/modules/graphormer_layers.py)，
  未引入其最短路径预处理或图分类网络。
- 动作符号使用独立线性分类头，实体使用 query/key 指针头。
  两类 logits 在合法候选中共同归一化，`finish` 与卡牌可以直接竞争。
  状态编码和动作 decoder 仍由战斗／非战斗共享。
- 符号分类头、实体指针头、关系偏置 embedding 和 GRU 使用 AdamW；
  SwiGLU 等隐藏线性权重使用 Muon。

### 优化器与学习率调度

当前 YAML 将 Muon 的 `muon_adjust_lr_fn` 设为 `match_rms_adamw`，
Muon 与 AdamW 的峰值学习率均为 `3e-4`。`schedule.name: cosine` 使用
PyTorch `LinearLR`、`CosineAnnealingLR` 与 `SequentialLR`：前 5% 更新步数
（向上取整）线性 warmup，随后 cosine 衰减，最低学习率为峰值的 10%（`3e-5`）。
首步学习率为峰值除以 `(warmup_steps + 1)`，完成 warmup 后达到峰值；
完成最后一次更新后的学习率达到下限。只有一步的训练跳过 warmup。

调度在每次 optimizer 更新后推进，日志记录本次更新实际使用的学习率。
两组优化器共享调度进度，分别按各自峰值缩放；检查点保存并恢复全部调度状态。
启用 cosine 时总 epochs 属于恢复配置，续训不能修改总轮数，否则曲线会改变。
已完成轮次后可显式使用 `--continue-training --lr-schedule constant`，从轮末检查点
保留模型、优化器状态和随机状态，并按新配置设置固定学习率及总轮数。
该模式只允许改变学习率、调度和总轮数，要求检查点位于完整轮次边界；建议使用独立输出目录。
命令行默认仍为 `--lr-schedule constant`，可通过 `--warmup-ratio` 和
`--min-lr-ratio` 覆盖 YAML；constant 不执行 warmup。新输出目录保留旧基线结果。

### 按字段语义的数值嵌入

共享身份和类别嵌入保持 32/16 维。数值字段各自产生 16 维表示：

- 费用、升级、位置、能量、选择数量、布尔状态等采用常用范围内的独立整数桶。
  `DISCRETE_NUMBER_LIMITS` 只是桶范围，不是合法值上限；负值和超范围值使用
  下溢／上溢桶，并继续提供连续量级特征，不截断原始数据。
- HP、护甲、金币、价格、伤害、属性量等采用固定非均匀桶，阈值围绕零密集、
  在尾部稀疏。金币与价格统一以 100 缩放；桶不依赖当前 batch 或训练统计。
- 桶 embedding（8 维）、可用状态 embedding（4 维）和两个连续特征拼接，
  经 `Linear → SiLU → Linear` 映射到 16 维。连续特征为缩放值截取到 [-4,4]，
  以及有符号 `log1p` 值除以 4；尾部的量级仍由对数特征提供。
  未知／不适用值的桶和连续特征屏蔽，仅保留各自的状态表示，区别于已知 0。
- player/enemy/pet 补充 HP/max_HP；player 另补 energy/max_energy。
  每个比例同时提供有效性位。分母未知、不适用或非正时比例无效；
  有效比例裁到 [-4,4]，原始分子分母仍分别嵌入。

原始 int32 和 .NET decimal 的精确存储与数位仍保留，游戏观察协议不变。
模型不再将十进制数位逐个查表；浮点学习特征不保证区分源范围内的所有相邻极大数。
新嵌入及比例输入已记录在模型 schema 中，不提供旧嵌入适配路径。

2026-10-05 验证：115 项相关测试通过，2 项因 MPS 不可用跳过，ruff/mypy 通过。
覆盖缺失状态、零、符号、超范围值、完整 decimal 范围、比例有效性、端到端梯度、
保存恢复、编译入口、导出和 RL 调用。CPU 数值模块短测（1024 个值、FP32、
2 线程、5 次热身后 30 次前向反向均值）整数路径由 0.502 ms 降至 0.267 ms，
小数路径由 1.029 ms 降至 0.265 ms；不含打包、设备传输、优化器或整个模型，
不能据此推断完整训练加速或准确率改善。未进行新结构的正式训练。

### 编译与主干验证

新的基线 YAML 与命令行默认均不编译；先验证学习过程，再显式启用编译比较成本：

```yaml
compilation:
  enabled: false
  backend: inductor
```

使用 PyTorch 原地 `Module.compile(dynamic=True)`，保持参数名及保存格式；
动作协议、实体组装和关系偏置构建留在 eager。临时诊断 hook 通过 eager 探针运行，
避免反复编译监控图。首次验证、首次反向及新形状可能产生编译开销。
`--no-compile` 关闭，`--compile-backend aot_eager` 用于编译链路诊断而非加速。
编译错误直接报告，不静默降级；后端/开关可在恢复时调整，不保证跨后端逐位一致。

数值嵌入更新前的 2026-10-05 CPU 验证（FP32、2 线程、batch=2，
热身后 5 步前向反向均值；以下保留作编译链路测量记录）：

| 模型与输入 | 首次编译前向反向 | eager | Inductor |
| --- | ---: | ---: | ---: |
| d32、1/1 层、选牌夹具 | 35.6 s | 8.9 ms | 8.3 ms |
| 当前 d128、6/2 层、2 条真实决策（各 92 实体、2 token） | 45.5 s | 16.9 ms | 15.9 ms |

不含优化器更新和数据读取；loss 与参数梯度通过数值一致性检查。
相关测试 94 项通过、2 项因 MPS 不可用跳过，覆盖保存恢复、编译训练入口、
图导出、关系方向/多重边、实体重排、诊断探针与 RL 策略调用；ruff、mypy 通过。
短测提升约 6%，不代表完整数据吞吐或准确率收益；尚未启动正式训练，MPS 编译未验证。

## Trackio 本地监控

默认使用精简监控，仅记录 9 条曲线：训练／验证 CE、验证完整动作准确率、战斗／非战斗
准确率、最后一层实体表示趋同比例、全局梯度范数、裁剪比例和训练速度。
默认探针只读取固定验证样本的最后一层表示，不运行训练集探针、候选解码、案例表或逐层分析。
使用 `--diagnostics` 或 `logging.diagnostics: true` 才启用下文的完整诊断项。
已有实验的历史曲线保留；精简设置影响重启后的新记录，新实验界面最清晰。

当前 `configs/train/muon.yaml` 默认启用 Trackio、关闭 TensorBoard。安装依赖后运行：

```sh
uv run --project . python -u -m autospire.cli.train --stage imitation --config configs/train/muon.yaml
```

训练自动启动看板，访问 http://127.0.0.1:7860。项目名为 `autospire`，数据默认保存在 `.local/training/trackio/`。
已有本地 Trackio 服务时复用（应使用相同的存储目录），不会关闭它；本次训练启动的服务随训练退出关闭。
训练后独立查看结果：`TRACKIO_DIR="$PWD/.local/training/trackio" uv run --project . trackio show --project autospire --host 127.0.0.1`。
使用 `--no-dashboard` 或 `logging.dashboard: false` 关闭自动启动，仍继续记录数据。
可在训练和独立看板命令中设置同一个 `TRACKIO_DIR` 改变本地存储位置。
训练接入明确禁用环境变量中的远程 Space、Server、Bucket 和 webhook 目的地，不上传数据。
run 名由输出目录名及绝对路径摘要组成；同目录续训接入同一 run，新输出目录创建新 run。
默认参数保持旧 CLI 行为；使用 `--trackio` 显式开启，或使用当前 YAML。
已运行的训练进程不会热加载新监控。旧 TensorBoard 日志没有自动导入，也无法补回未采集的诊断指标。

```yaml
logging:
  tensorboard: false
  trackio: true
  dashboard: true
  diagnostics: false
  log_every: 10
  probe_every: 250
  probe_samples: 64
```

以下为完整诊断模式的指标说明；默认只记录上述关键曲线。

- 所有 Trackio 曲线使用累计优化步数；epoch 是诊断模式的附加指标。
- `train/`：batch CE、裁剪前全局梯度范数、窗口裁剪比例和样本吞吐。
  `gradient/`：各顶层模块裁剪前梯度范数；`update_ratio_sample/`：各模块首个有梯度参数
  的实际更新范数／更新前参数范数，是参数抽样而非整个模块的更新比例。
  学习率分别记录 Muon、AdamW；MPS 记录张量和驱动分配 MB，不等于峰值显存。
- `validation/`：每轮完整验证，按 domain（战斗／非战斗）、phase 和真实动作类型分项，
  记录样本数、非强制决策数、完整动作匹配率、合法随机基线及 token CE。
  `choice/` 只统计多候选步骤，并拆分真实 token 为符号还是实体；准确率使用教师强制前缀，
  与自由解码的完整动作准确率不同。战斗中的选牌按 context.round 归入战斗。
- `probe/train`、`probe/validation`：每 250 步运行固定的 64 条样本。
  分别对整个通过预检查的训练／验证来源做确定性蓄水池采样，扫描时只保留少量原始记录；
  使用独立 RNG，固定数据和 split_seed 下重启／续训选样不变。
  记录相同的分项评估，以及各编码层实体差异、相对差异、向量范数、差异小于 1e-5 的比例。
  每个观察取首对身份不同的卡牌，同时记录有效配对数量；这是诊断抽样，不代表全量分布。
  候选侧记录归一化熵、top-2 分数间隔、实体分数范围，以及近乎并列比例。
  同身份卡牌等合法等价候选也可能同分，不能仅凭 tie 比例断言模型退化。
- `cases/`：探针前 8 个样本的多候选步骤表，包含阶段、人类动作、自由解码动作、
  教师强制前缀、候选名称及概率。不是最坏案例排名。
- `probe/*/seconds` 单独记录诊断成本。探针无梯度、恢复模型模式和 Python／PyTorch／设备 RNG，
  不改变优化过程。窗口吞吐排除探针和轮末验证；轮训练耗时仍包含探针和保存成本。

`probe_every: 0` 关闭固定探针；分项全量验证仍然记录。Trackio 自动系统采集关闭，
避免额外 Apple GPU 采集依赖，当前仅直接采集 PyTorch MPS 分配和训练吞吐。
监控用于观察，不会因表示趋同自动中断训练或修改超参数。

验证包含真实 Trackio 本地 SQLite 写入、表格、续训同一 run，以及开关监控后的 CPU
模型权重逐元素一致性对照。监控和训练入口测试 54 项通过，本机 MPS 探针额外 1 项通过，
确认模式及设备随机状态保留；ruff、mypy 通过。本地看板 HTTP 返回 200。

## 历史结构：2026-10-05 门控关系传播与共享指针头

本节保留当时的结构和测量记录，已由上方当前结构替代。

入口仍沿有类型关系传播三轮，保留两层 GELU 消息网络与求和聚合，以传递
属性→卡牌→卡包→提示的归属及重复数量。目标更新改为 `GRUCell(聚合消息, 原表示)`，
三轮共享参数；无入边的实体保持原表示，padding 保持零。GRU 参数使用 AdamW，
消息网络中的隐藏线性权重仍按现有规则使用 Muon。

战斗与非战斗继续共享一个动作头。符号 embedding（不含 BOS）与上下文实体表示
组成候选库，统一通过 `pointer_key`，与 `pointer_query` 点积并按维度平方根缩放。
合法候选映射、动作前缀及教师强制协议保持不变；移除独立的符号分类头。
本次没有增加候选 glimpse、改变 Transformer 深度或归一化方式。

这两项变化更新模型 schema 指纹，旧 model/ 和训练检查点不能直接加载或续训，
需要新训练。`configs/train/muon.yaml` 使用独立输出目录
`.local/training/muon-gru-shared-d384`，历史结果不覆盖。

### 参数规模与表达能力

以下按已有训练模型的冻结词表统计，身份／类别／数值嵌入宽度固定为 32/16/16，
decoder 为 1 层、heads 为 8；是精确参数计数，不是新训练成绩。

| 维度 / encoder 层数 | 新结构总参数 |
| --- | ---: |
| 128 / 2 | 1,233,840 |
| 256 / 4 | 5,603,376 |
| 384 / 4 | 12,033,968 |
| 384 / 8 | 19,131,824 |

384/8 的入口实体编码为 2,070,320 参数，观察 encoder 为 14,195,712（约 74.2%），
动作 decoder 为 2,366,592，两个共享评分投影合计 294,912，其余为符号和位置嵌入。
旧结构同配置为 18,252,099；新增 GRU 887,040、删除符号分类头 7,315，净增 879,725。

已有实验使用 41,782 条训练决策，但轨迹内样本相关，不能把样本数当作独立观测数，
也不能仅凭参数／样本比例判断容量够不够。更直接的证据是旧 checkpoint 的表示趋同：
验证来源列表前 8 条轨迹各取前 8 个观察，在每个观察选择首对不同身份的卡牌，
64 对全部在最后一层达到最大绝对差小于 1e-5。输入差异中位数为 2.52，
encoder 第 2/4/6/8 层后依次约 0.462 / 0.0323 / 6.01e-5 / 5.96e-7。
该抽查并非随机全量评估，但表明问题在编码器之后已经发生，单纯增加评分头参数
无法恢复丢失的区别。本次入口和头修改是否改善它，需要重训验证，不能预先保证。

建议先保持 384/8 完成结构对照，再单独比较 384/4（深度）和 256/4（宽度），
固定数据划分，分别记录战斗／非战斗指标、逐层实体差异与固定训练子集拟合结果。
只有较宽模型在训练拟合和独立验证上稳定改善，才有依据继续扩容。
共享点积头的表达依赖 query/key 的上游非线性表示；小型输出头本身不是容量不足的证据。

验证：tensors、policy、bootstrap、policy_export 定向测试 68 项通过，沙箱内跳过的
MPS 前向／反向及 CPU 一致性测试在本机单独通过；ruff、mypy 和 diff 空白检查通过。
覆盖关系归属与重复数量、无入边实体保留、统一候选评分、梯度、保存加载、续训及图导出。
尚未运行新结构的完整训练，也没有新的胜率或收敛结论。

2026-10-02 的模型与基准记录；数值对应当时词表和目录，不代表当前重放数据上的新训练结果。当前数据验收见 [现行回放说明](../replay.md)。

2026-10-04 已改用[共享身份词表](vocabulary.md)，补全非战斗静态类别并更新 tensor schema。以下历史参数量、性能和旧 checkpoint 不代表这次接口修复后的训练成绩；最新数据见[决策提取](replay-decisions.md)。

## 实现边界

`PolicyModel` 从随机权重初始化：实体属性拼接投影和三轮非线性有类型关系消息（求和保留数量） → 两层双向 Transformer → 一层带交叉注意力的动作解码器。默认维度 64、4 heads、FFN 256、FP32，共 319,803 个参数（使用本次目录与样本词表）。

复用 Transformers 5.18.0 的 `BertEncoder`、`BertConfig`、`PreTrainedModel` 和 checkpoint 生命周期，注意力使用 PyTorch 2.14.1 SDPA。[BERT 文档](https://huggingface.co/docs/transformers/model_doc/bert)说明解码与交叉注意力配置；[自定义模型文档](https://huggingface.co/docs/transformers/custom_models)说明配置与权重保存机制。项目直接使用 Transformer 层栈，不使用文本 tokenizer、BERT 词向量或语言模型预训练权重。观察侧无位置向量；只有动作前缀添加顺序向量。

观察通过 `encode` 计算一次。`score` 读取固定观察、已选前缀及其合法候选；符号分类与实体指针评分合并后仅保留合法项。`loss` 对实际动作前缀做教师强制；`act` 逐步解码直到动作完整。候选评分和前缀实体读取使用批量 gather，避免逐候选 GPU 索引。关系投影收到非零梯度，实体重排保持对应指针分数。

## 协议与目录

`data/catalog-24724944.json` 通过原生已初始化 ModelDb 导出 1,660 个注册 ID 及 20 类静态类别字段，约 135 KB；仅含静态定义，无隐藏运行状态或 RNG。复现脚本 `scripts/maintenance/capture_catalog.py`。`Vocabulary.with_catalog` 将静态类别与指定观察语料的运行时键合并，随后冻结索引；目录哈希与完整类别映射随模型配置保存。

目录不声称枚举了每种动态事件页面/选项键或所有运行时属性组合。未见的运行时类别仍明确报错，须在训练前补充语料并重建版本化词表，不能中途扩表改变已有索引。批处理携带词表指纹；模型拒绝不匹配映射。配置另保存布局、数值方案、尺度与动作符号的 schema 指纹，并拒绝不兼容值。

实体与动作前缀具有可配置资源上限；当前默认 4,096 个实体、512 个前缀位置。该上限是明确失败的协议防线，不是已验证的最大吞吐/内存容量。未知关键字段、版本、类别以及超限分别在观察、collate 或模型入口失败。

终局可编码为胜负实体；原生死亡样本在 `terminal.json`。终局解码返回空动作，提交被拒绝；不把终局当作待行动状态。

## 验证与性能

本机 M4 Pro，macOS 26.6.2；MPS 必须在允许访问本机 GPU 的进程中执行，未启用 CPU fallback。五项模型测试全部通过：训练与合法动作解码、保存加载一致性、实体重排与前缀依赖、CPU/MPS 前向一致性与有限梯度、版本/词表/资源失败路径及终局行为（部分检查合在同一项）。CPU/MPS FP32 比较使用 `atol=rtol=2e-4`。

基准使用 33 个真实受控观察，九类决策、五角色，56–131 个实体；按实体数分桶，batch=4（末桶可更小），2 次预热、10 次测量。模型训练包含 forward、loss、backward、AdamW；张量准备与传输另计。数据见 [CPU 基准](evidence/policy-cpu-08.json) 与 [MPS 基准](evidence/policy-mps-08.json)。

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
uv run --project . pytest tests/policy/test_policy.py
mkdir -p .local/diagnostics
uv run --project . python scripts/maintenance/benchmark_policy.py --device cpu --steps 10 --output .local/diagnostics/cpu.json
uv run --project . python scripts/maintenance/benchmark_policy.py --device mps --steps 10 --output .local/diagnostics/mps.json
```

本票不包含策略训练至通关、胜率评估或完整强化学习系统。静态目录与小样本验证不能证明所有游戏机制已穷尽覆盖。

最终审查修复了单跳线性关系传播造成的卡包歧义。回归覆盖属性归属交换、属性类别/数值配对以及重复关系数量；schema 指纹随算法更新，旧 checkpoint 会明确拒绝。新增 `reward_screen` 的领取、跳过和离开符号；奖励原生多级提示包含在最终样本中。初始验收全套 43 项测试（含 MPS 和真实引擎）通过；当前覆盖与测试入口见 [协议验证](protocol.md)。

## 首次行为克隆实验（历史基线）

2026-10-02 对最初 100 条公开日志提取 11 局、21 场战斗、345 个动作，训练 8 个 epoch。CPU 4 线程、batch 16、AdamW、学习率 0.0003、随机种子 42；按已知玩家和种子分组，训练 8 局、验证 3 局。详细指标保留在 [bootstrap 证据](evidence/bootstrap-100.json)。

训练使用 182 个动作；验证原有 163 个，其中 98 个因旧词表未覆盖类别被排除，剩余 65 个动作、51 个非强制决策。验证 token 交叉熵从 0.7656 降至 0.5632，非强制完整动作匹配率从 1.96% 到 39.22%（20/51）。这些指标只说明旧训练管线可运行，不能作为当前数据、词表或自主通关能力的成绩。缺少玩家标识时也不能保证玩家独立性。

后续补齐了固定类别、目录和动作映射，重放 V1 已重新筛选数据并通过全量编码审计，但没有重训模型。2026-10-04 已清理旧的 `.local/bootstrap-100/` 原始日志、转换结果和检查点，仅保留历史指标。当前训练使用 `.local/data/replay-decisions-2026-10-04/`，入口见下文。

## 调整训练配置与 Muon

训练入口支持 `--dimension`（默认 64）、`--scene-layers`（2）、
`--trace-layers`（1）、`--heads`（4）。维度必须能被头数整除。
FFN 宽度固定为维度的 4 倍，关系传播保持三轮。
实体嵌入支持 `--identity-embedding-dim`、`--category-embedding-dim`、
`--number-embedding-dim`，分别控制共享身份、其他类别、数值特征的输出宽度，
均须为正整数，缺省为 8。实体拼接投影的输入宽度自动计算；关系嵌入仍使用 dimension。
对应 YAML 字段位于 model 下，完整保存到模型配置和训练检查点。
旧模型配置未包含这些字段时按 8 加载；修改宽度后需要新实验，不能恢复旧尺寸权重。
当前 muon.yaml 将身份嵌入设为 32，其他两类设为 16。
`--max-entities`（4096）和 `--max-action-tokens`（512）是资源上限，
不是截断长度；越界报错。完整模型配置随 checkpoint 保存。

默认优化器仍为 AdamW，便于复现旧入口行为。传入 `--optimizer muon` 启用
PyTorch 原生 Muon：隐藏线性层的二维权重使用 Muon，所有嵌入、归一化、
偏置以及符号／指针输出头使用 AdamW。两个优化器共用一次反向传播和全局梯度裁剪。
参见 [PyTorch Muon 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html)。
若环境没有原生 Muon，明确报错，不静默退回 AdamW；当前锁定的 PyTorch 2.14.1 支持它。

以下命令使用当前模型尺寸和最新数据；学习率是实验起点，尚未在完整数据上调优：

```sh
UV_CACHE_DIR=.local/cache/uv uv run --project . python -u -m autospire.cli.imitation \
  --dataset .local/data/replay-decisions-2026-10-04 \
  --output .local/train-muon-d64 \
  --dimension 64 --scene-layers 2 --trace-layers 1 --heads 4 \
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

完整配置示例位于 [muon.yaml](../../configs/train/muon.yaml)。
在项目根目录执行：

```sh
uv sync
UV_CACHE_DIR=.local/cache/uv uv run --project . python -u -m autospire.cli.imitation \
  --config configs/train/muon.yaml
```

命令行参数优先于 YAML，YAML 优先于默认值。比如对照更大模型：

```sh
uv run --project . python -u -m autospire.cli.imitation \
  --config configs/train/muon.yaml \
  --dimension 384 --output .local/training/muon-d384
```

YAML 按 model、optimizer、training、data、output、logging 分组；
未知字段、重复键、错误类型及无效参数会报错。相对路径统一相对于启动工作目录
（上述命令使用项目根），不相对于 YAML 文件。最终生效配置包含所有默认值和覆盖值，
保存在输出目录的 resolved-config.yaml，可作为下一次运行的配置，但需覆盖输出目录。
旧的纯命令行启动方式继续支持。

training.device 可选 cpu、mps、cuda；不可用的设备明确报错，不自动回退。
模型和输入使用指定设备。最终模型保存后直接结束训练；保存／重载一致性由模型测试覆盖。当前新增训练流程只在 CPU 上验收，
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

训练不缓存全部 Observation 和 ActionSpace。先流式扫描训练来源构建词表，
再逐条预检查训练／验证来源，保留计数和类别错误统计；训练读取支持全局和缓冲两种乱序。
完整预检查仍发生在第一次训练前，因此启动需要扫描时间，但不会保留全部样本。
验证来源不参与词表构建；缺失类别默认失败，显式允许排除时仍记录准确排除数。
动作合法性、关系与编码检查保持启用。

data 配置支持：

```yaml
data:
  dataset: .local/data/replay-decisions-2026-10-04
  shuffle_mode: global
  shuffle_buffer: 256
  validation_fraction: 0.2
  split_seed: 42
  allow_vocabulary_exclusions: false
```

- shuffle_mode: global 在启动时将通过预检查的训练记录解压到输出目录中的临时文件，
  内存仅保留记录偏移、长度、来源难度和样本排列。每轮对全部训练样本索引进行随机排列，
  跨玩家、跨轨迹混合，每个样本恰好使用一次；按需解码当前 batch。
  临时文件需要容纳未压缩训练记录，正常结束、异常和安全中断均关闭并清理。
  每次启动或恢复重建临时索引；验证集仍按来源流式读取，不写入训练索引。
- shuffle_mode: buffered 保留旧的有界缓冲方式，也是省略字段时的兼容默认值。
  当前 muon.yaml 显式启用 global。shuffle_buffer 只影响 buffered 模式，
  是常驻打乱缓冲区的样本数上限（正整数），不是字节上限。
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

命令行对应 --shuffle-mode、--shuffle-buffer、--validation-fraction、--split-seed。
buffered 模式下减小缓冲区能降低样本常驻内存，代价是混合程度下降；每轮重新解压和编码也增加 CPU/I/O 开销。
global 模式不保留轨迹内时间顺序，但保留每条样本内部的完整动作顺序。
按玩家／种子隔离训练与验证用于防止泄漏，与训练样本是否相邻无关。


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
恢复会校验来源文件内容与静态目录的哈希，并加载匹配的预检查缓存（未命中时重建），
拒绝数据、词表或 schema 变化。buffered 模式的缓冲区通过重新扫描当前轮已读取部分来重建，
不重新执行这些样本的梯度更新；因此恢复不是即时跳转，压缩数据扫描仍有成本。
缓冲区排空阶段和最后不足一个 batch 的恢复也受支持。

恢复后的 TensorBoard 写入同一实验目录下独立 resume 子运行，
以避免旧事件中的 step 与 epoch 两种坐标混淆。模型更新指标保持累计，
轮内恢复的 train_seconds 只统计本次进程执行该轮的耗时。
CPU 测试验证了模拟轮内中断后，最终参数与不中断训练逐元素相同；
MPS/CUDA 续训尚未在本机验收。训练进程仍须重新启动，旧进程不会自动应用新代码。

global 模式保存完整样本排列与已消费位置；恢复时重建磁盘记录索引后继续该排列，
不执行此前样本的梯度更新。旧检查点缺少嵌入宽度和 shuffle_mode 时，分别按 8 和 buffered
解释；修改嵌入宽度或乱序模式需要新实验。新检查点额外保存 policy_config（含冻结词表），
因此无需训练数据即可重建模型用于结构导出。

## 在 Netron 查看计算图

checkpoints/*.pt 是包含模型权重、优化器、随机状态和数据读取进度的续训快照，
不是计算图。model/ 是最终 Hugging Face 模型，配置与 safetensors 权重分开保存。
仅查看权重不能得到完整运算连接；无需为了可视化改变续训格式。

使用支持 torch.export 的新版 [Netron](https://github.com/lutzroeder/netron) 打开独立导出的 `.pt2`：

```sh
uv run --project . python scripts/maintenance/export_policy_graph.py \
  --model .local/training/muon-d256/model \
  --sample tests/fixtures/protocol/card-selection.json \
  --prefix select_cards \
  --output .local/training/muon-d256/policy-graph.pt2
```

--model 也接受本次更新后保存的 checkpoints/*.pt。旧续训快照没有完整词表配置，
应使用其最终 model/；不能仅凭权重猜测身份映射。
--sample 接受含 before/observation 的单条 JSON 或原始引擎响应，
--ascension 指定来源难度（默认 0），--prefix 指定尚未完成的合法动作前缀。

导出覆盖该观察的实体编码、三轮关系传播、Transformer 编码器、解码器和候选评分。
这是固定观察布局、实体引用、候选映射、动作前缀及张量形状的一步计算图，
仅包含该样本涉及的实体类型和分支；不包含 act() 的 Python 自回归循环、环境交互或全部协议分支，
不作为通用部署模型。可换代表性样本和前缀查看其他路径。
旁边的 policy-graph.json 记录输入名称、形状、候选和范围限制。
导出会检查原模型、导出图、保存重载图的评分一致性，并拒绝覆盖已有导出文件。
2026-10-04 使用选牌夹具的小模型验证导出重载一致性，并通过 Netron 上游 main
的 `test/models.js <graph.pt2> measure` 加载、校验和渲染检查；未验证用户本机的 Netron 版本。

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


## 词表与预检查缓存

默认启用缓存，供重复实验和断点恢复复用：

```yaml
cache:
  enabled: true
  directory: ""
  rebuild: false
  workers: 0
```

directory 为空时使用数据集下的 .cache/preflight/，也可指定共享缓存目录；
相对路径仍相对于启动工作目录。enabled: false（--no-preflight-cache）
关闭读取和写入缓存；rebuild: true（--rebuild-cache）强制重新预检查并替换对应缓存。
workers（--cache-workers）控制生成进程数：0 按 CPU 数自动选择，最多 8 个，
且不超过分区中的最大来源数；1 使用串行路径。词表构建和逐样本校验均按来源文件
并行处理，再按来源顺序汇总。每个 worker 的 Torch 运算线程数为 1，避免线程过量。

缓存保存冻结词表、词表指纹、实际 run 拆分、接受／排除样本数、错误类别统计、
每个来源中被排除样本的行索引。不缓存解码后的全部样本，保持流式内存边界。
key 绑定输入文件内容、来源元数据、静态目录、split_seed、validation_fraction、
排除策略。不绑定源码或依赖版本；预处理实现变化后需手动清理缓存或使用 rebuild。
模型尺寸、优化器学习率、batch 大小、乱序设置和 workers 变化不影响缓存。

每次启动仍读取压缩文件计算内容哈希，避免仅凭文件名或修改时间误用缓存；
命中后跳过 JSON 解压、词表重建和逐样本预检查。实际训练仍解压、适配观察、
检查动作合法性并按 batch 编码，不重复执行单样本 collate。
允许排除时依据绑定数据哈希的行索引跳过对应样本，其他记录保持原顺序。

缓存为带内容摘要的 JSON，通过临时文件原子替换写入；损坏或结构不匹配时重建。
Rich 日志显示命中／重建状态，指标 JSON 的 preflight_cache 字段记录结果。
不同缓存键保留独立文件，不自动清理其他实验缓存。
这项缓存主要减少启动与恢复等待，不缓存每轮的 JSON 解压和观察适配。
