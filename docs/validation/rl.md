# 全角色 A0 强化学习

> 历史验证记录：下述旧模型、配置和命令已退役。当前入口见 [Scene／Trace](scene-trace.md)。

> 历史记录（2026-10-18 退役）：PPO／GAE 更新、训练编排、专属 CLI、配置及报告入口已移除，强化学习算法待重新选择。下文保留历史实现和验证证据，相关训练命令不再可用。游戏采样、自动推进和独立评估组件仍保留；本地实验数据和检查点未删除。

## 当前交付与验证边界

已实现从模仿模型接续的 PPO + GAE 训练入口、共享观察编码器的价值头、并发游戏采样、
完整更新检查点和分角色独立评估。现有模仿训练与模型 schema 保持不变。

2026-10-05：用户明确现有 d64/d256 产物仅用于测试，本次不将它们作为初始策略。
尚未选定正式模仿模型，因此没有执行正式的 10 轮验收与 100 轮学习实验，也没有胜率提升结论。

自动化验证覆盖完整入口（采样、参数更新、评估、保存、恢复、异常停止）、动作联合概率、
跨并行轨迹的 GAE、跨幕奖励及角色汇总。真实引擎验证了五角色并发开局和合批策略动作提交；
该检查使用专门生成的小型测试模型，不是用户的模仿模型，也不代表自主整局能力已验证。

## 使用

通用入口是 `configs/rl/local.yaml`，默认读取 `configs/train/muon.yaml` 新训练的
`.local/training/imitation-baseline/model`，输出 `.local/rl/ppo-baseline/`。
旧本机配置和产物已归档至 `.local/archive/2026-10-06-before-baseline/`，不用于新基线。
以下历史验证段落中的旧路径仅记录当时来源。

新实验将通用配置复制到 `.local/experiments/`，修改模型路径和 output 为新的空目录。
中断后使用同一配置和输出目录，显式追加 `--resume`；延长训练时增加 rounds 累计目标。
引擎指纹或动作约束改变时需新建实验，不能续接旧检查点。
macOS 可在命令前加 `caffeinate -i` 防止空闲休眠。

准备可用的模仿模型后，从项目根执行：

```sh
uv run --project . python -u -m autospire.cli.train --stage ppo \
  --config configs/rl/local.yaml
```

模型入口接受导出的模型目录、包含 policy_config 的模仿训练检查点，或模仿实验目录。
实验目录会优先使用导出模型，否则选取最新完整检查点。加载时固定副本为 initial.pt，
后续模仿训练继续产生的新检查点不会替换该对照。缺失权重和不兼容词表/schema 明确失败。
默认模型需要先完成新的模仿训练；不会从旧归档中自动选择模型。

首次运行要求输出目录为空。配置默认进行 10 轮，每轮 1,024 个完整游戏动作，8 个引擎，CPU、
4 个 PyTorch 线程，PPO minibatch 64，启用编译、休息点防循环和水晶球可见信息托管。
初始策略和第 10 轮各评估 25 局（每角色 5 局），只用于观察趋势；统计判断最低要求仍为
每角色 20 局。另建实验并覆盖 `--eval-games-per-character 20` 才达到该样本要求。
这些是可复现的起始设置，不是已针对正式模型测出的最优配置。
目录中的 resolved-config.json 是最终配置，manifest.json 固定来源、初始模型哈希、
实际引擎 DLL 哈希、评估种子、统计方法及进度定义。

10 轮验收通过后，沿用相同配置和输出目录，再增加 100 轮：

```sh
uv run --project . python -u -m autospire.cli.train --stage ppo \
  --config configs/rl/local.yaml --resume --rounds 110
```

rounds 是目标累计轮次，因此 10 → 110 是追加 100 轮。继续使用第 10 轮的权重和优化器；
初始策略仍是强化学习开始前的模仿策略。除了轮次预算、日志、编译与诊断设置，恢复要求配置一致，
且引擎 DLL 与冻结初始策略未被更改。更改模型、设备、并发或采样量应使用新实验目录。

训练脚本在存在本地 .NET 9 运行时时使用它；其他安装方式可设置 AUTOSPIRE_DOTNET。
引擎需按 [本地引擎说明](../engine.md) 构建。配置中的 device 可为 cpu、mps 或 cuda，
不可用时明确报错。本次强化学习验证使用 CPU；未验证 MPS/CUDA 的完整强化学习训练。

## 并发与吞吐

自动推进政策版本固定为 `automatic_policy_version: 1`，训练与回放共用合法条件。
完整合法集合中唯一的事件 PROCEED、地图节点和空奖励页离开由原生执行，不生成新的策略 Transition。
实际完整动作预算和吞吐包含这些命令；`policy_transitions` 单列外部策略决策，
`automatic_actions` 单列原生自动动作，`controller_actions` 单列水晶球托管动作，`action_tokens` 单列 token。
合批或自动链越过轮次预算时记录 `rollout_overshoot`，不能通过减少动作计数宣称提速。

自动步骤的楼层和终局奖励归到所属外部 Transition；开局自动推进的奖励暂存到下一决策，
纯自动终局保留在局结果中。PPO 的 gamma 与 GAE 的 lambda 按外部策略决策时距计算；
自动动作不增加折扣步，跨局、跨并行轨迹和轮次尾部的 bootstrap 边界保持隔离。
新政策版本始终进入恢复签名，旧实验检查点明确拒绝续接；既有数据和模型保留，模型结构无需迁移。
健康终局进程复用通过 `reuse_engine: true` 启用，默认关闭，详细门禁见[引擎说明](../engine.md)。

每个环境使用独立引擎进程，线程池并发处理引擎 I/O。当前一批环境都返回决策后，将观察
一起编码，再合批执行自回归动作解码；模型推理不在多个 Python 线程中各跑一份。
这是同步并发采样，较慢环境会影响该批延迟，尚未实现异步队列采样。

num_envs 可配置，CLI 对应 --num-envs；每轮动作量对应 --rollout-size，必须不小于并发数。
训练数据按环境轨迹展开，每条轨迹尾部单独 bootstrap，不能将不同环境的 GAE 串联。
跨轮次继续的游戏在更新后使用新模型重新编码。

用实际模仿模型校准时，可在独立目录中用 --rounds 1 --eval-every 0 --no-trackio 做短测量，
分别比较 --num-envs 1、2、4、8。采样量至少覆盖各并发设置，并保持相同量以便比较。
查看 sampling_seconds、engine_seconds、inference_seconds 和 update_seconds；
engine_seconds 包括批量等待与新进程开局，不是所有引擎 CPU 时间之和。两种设备也应分别测量。
关闭评估的测量实验不能声称达成学习目标，正式实验必须使用包含独立评估的固定配置。

本次只完成并发正确性验证；正式模型吞吐、最优并发数和峰值内存等待实际模型测量。

## 算法与动作语义

2026-10-05 兼容性复核：当前模型的语义数值编码、SwiGLU、关系注意力偏置与独立符号头
保持 encode/score/PolicyMemory 接口，因此 PPO/GAE 公式及完整动作概率定义无需调整。
已验证新符号头、关系偏置和 SwiGLU 参数收到梯度，采样概率与重算一致。
这些模型变化更新了 tensor schema，旧结构的模仿产物和 PPO 检查点不能直接接续；
需采用当前结构训练的模型，或另行明确迁移。编译由 PPO 配置控制，模仿训练的
compile 配置不会随权重自动启用；预检查并行化属于离线示范数据入口，也无需照搬到在线采样。

ActorCritic 包装已有 PolicyModel，价值头读取非 padding 实体表示的均值，再经过小型 MLP。
输出层初始化为零，已有策略参数不变。PPO 时共享编码器、动作头与价值头共同更新。
初始策略保存在独立只读对照产物中。

每个完整游戏动作的 log probability 为所有解码 token 的条件 log probability 之和。
多选动作保留选择顺序。采样和概率重算使用同样的评估模式，禁用网络随机层造成的概率漂移；
评估模式不禁用训练反向传播。普通采样边界使用后续价值，真实终局不估计未来回报。

实现复用 PyTorch Categorical、自动微分、AdamW 与梯度裁剪；PPO clipped objective 和 GAE
在专用模块内计算。SB3 的固定动作空间与标准分布不能直接表达本项目的动态实体指针及变长
自回归动作；接入需要定制分布、策略接口和采样记录。本版保留现有动作协议，使用显式更新循环，
没有引入算法库依赖。依据：[PPO](https://arxiv.org/abs/1707.06347)、
[GAE](https://arxiv.org/abs/1506.02438)、[SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)。

默认学习率 3e-5、gamma 0.999、GAE lambda 0.95、PPO clip 0.2、4 个优化 epoch、
minibatch 16、梯度范数上限 0.5、target KL 0.02。近似 KL 超过 1.5 倍阈值时停止该轮剩余优化。
这些是待校准初值，不构成收敛保证。conditional_entropy 是记录前缀上的条件熵之和，
并非精确联合动作熵；默认熵系数为 0。

每次首次向前推进楼层奖励 0.005，单局累计封顶 0.2；通关额外奖励 1，死亡无额外惩罚。
同一幕内累加首次增加的楼层数，跨幕从新幕楼层重新累计，停留/重复动作不重复获奖。
评估的 floors 表示从标准开局累计推进的楼层数，另外保留最终 act/floor。
辅助奖励可能改变策略偏好，不能以奖励上涨替代真实游戏表现。

## 评估与监控

启用评估时，首先运行冻结初始策略的基线，随后按 eval_every 及目标最后一轮评估候选策略。
默认每角色 20 局，两份策略使用相同角色/种子和贪心动作选择；训练使用独立种子命名空间及随机采样。
评估同样使用并发引擎和合批推理。关闭评估时 result.json 的 goal_achieved 始终为 false。

baseline.json 与 evaluation-*.json 保留逐局结果及错误；comparison-*.json 报告各角色和角色等权
平均的通关率/累计推进。使用固定随机种子的分角色配对 bootstrap，2000 次重采样；
两项指标、五角色和总体共 12 个区间使用 Bonferroni 校正。它是有限样本下的近似区间，
没有检测到退步不等于证明两策略等效，也不替代更多种子的后续验证。

每角色不足 eval_minimum_games（默认 20）时报告 insufficient_evidence。
发现任一角色某项指标区间完全低于零时报告 character_regression；无此退步且总体至少一项
指标区间完全高于零时报告 improved，否则为 no_demonstrated_improvement。
仅进度提升不代表通关率提升。评估引擎异常会停止实验并保留部分结果，不静默删除错误局。
达到 max_episode_actions 的评估局记录为 truncated=true，保留实际推进楼层，按预算内未通关计入
通关率分母，不伪装成正常死亡，也不停止训练。若初始或候选策略存在截断局，比较结果为
incomplete_episodes，truncated_games 分别记录双方数量，不能判定目标达成。
历史结果缺少 truncated 字段时按 false 读取。训练采样中的单局上限仍作为异常处理。
挂跑快速检查可在新实验的 YAML 中设置 eval_games_per_character: 1（全角色共 5 局）；
基线和候选策略共用这组配对种子。基线仅首次计算，后续复用缓存；每角色 1 局不足以判断稳定提升。

metrics.json 记录轮次、累计完整动作、累计优化步、完成局数、耗时及 PPO 指标。
PPO 默认启用本地 Trackio 并自动启动看板，示例配置与内部默认值一致；自定义 YAML
省略 trackio/dashboard 时也会开启。与 bootstrap 复用同一个 LocalMonitor，使用独立的强化学习项目。
本功能不会上传到远程服务。

在 configs/rl/local.yaml 中配置：

```yaml
trackio: true
dashboard: true
```

CLI 支持 --trackio / --no-trackio、--dashboard / --no-dashboard。
--no-dashboard 只关闭自动启动看板，仍记录数据；--no-trackio 关闭 Trackio 接入，
终端进度、JSON 指标和状态快照仍可用。
运行时访问 http://127.0.0.1:7860；已有 Trackio 服务会被复用。训练结束后也可运行
`TRACKIO_DIR="$PWD/.local/training/trackio" uv run --project . trackio show --project autospire-rl --host 127.0.0.1` 查看历史，默认数据位于 .local/training/trackio/。

看板在监控初始化后、基线评估前启动。新启动的服务随训练结束关闭，复用的服务不会被关闭。
这与 bootstrap 一致：自动启动本地服务并显示地址，不自动打开浏览器。

看板以累计训练轮次为横轴。强化学习单独记录到 **autospire-rl** 项目，
访问 http://127.0.0.1:7860/?project=autospire-rl。模仿训练及旧版历史仍在 autospire，
不会删除或迁移旧曲线。运行中的进程需正常中断后用同一 YAML 加 --resume 启动才会生效；
新项目从此次启动的轮次开始记录，不补写旧历史。已有看板服务无需重启，切换项目即可。

看板先展示概览，再提供学习效果、分角色比较与运行诊断：

| 分组 | 指标 | 用途 |
| --- | --- | --- |
| overview | floors_initial / floors_current | 全角色等权平均推进楼层，初始与当前策略 |
| overview | win_rate_initial / win_rate_current | 全角色等权通关率，初始与当前策略 |
| overview | approximate_kl | 每轮策略变化 |
| overview | explained_variance | 采样价值对 GAE 回报的解释程度；回报方差近零时不记录 |
| overview | actions_per_second | 采样吞吐 |
| evaluation | macro 与各角色的 floors / win_rate | 初始值、当前值、差值和配对区间；games 是该角色评估局数 |
| evaluation | truncated_games / baseline、candidate | 初始与当前策略各自的预算截断局数 |
| sampling | all 与各角色的 floors / win_rate / games | 当前训练轮次内完成局的平均推进楼层、胜率、局数；无完成局不记录零胜率 |
| initial_policy | all 与各角色的 floors / win_rate / games | 初始策略独立评估统计 |
| learning | policy_loss / value_loss / conditional_entropy / value_error_rmse | 优化目标、条件熵和价值预测误差 |
| runtime | sampling_seconds / update_seconds / complete_actions / completed_games | 本轮耗时及累计训练进度 |
| diagnostics | update_completion_percent | 实际更新小批次数 / 计划小批次数 × 100%，显示提前停止损失了多少更新预算 |
| diagnostics | stopping_kl_ratio | 触发停止的小批次 KL / 停止阈值；大于 1 表示越过阈值，未触发停止为 0 |
| diagnostics | value_error_relative | 更新前价值 RMSE / GAE 回报标准差；回报方差近零时不记录 |

初始/当前使用相邻命名的独立指标；首次基线结束后显示 initial，候选评估完成后显示 current。
Trackio 自动生成图表。终端采用共享的 Rich 进度与指标表：阶段进度、训练轮次、当前引擎
角色/幕/楼层、本轮完成局表现、独立评估表现、采样吞吐与最近完整检查点。
当前游戏位置只代表活动游戏，阶段切换时清除；采样完成局与独立评估结果分别显示。
`progress.json` 在阶段切换及检查点保存时更新，采样/评估期间最多约每秒写入一次；
它保留更新时间、轻量游戏位置及最近学习指标，不保留完整状态轨迹，也不证明进程仍存活。
完整 PPO、耗时、完成局和固定探针保存在 metrics.json，分角色结果和置信区间保存在
baseline.json、evaluation-*.json、comparison-*.json。每角色 5 局仍仅用于观察趋势。

无需翻曲线即可读取中文诊断报告：

```sh
uv run --project . python -m autospire.cli.train --stage ppo --status --output /path/to/ppo-run
```

只读 JSON，不启动训练或引擎。报告解释训练进度、最近完整配对效果、较新未完成评估里的
已确认升级取消循环，以及最近 10 轮实际/计划更新、停止 KL 与阈值、价值误差尺度。
缺失的历史计数明确标为未记录，不当作零。没有完整轨迹时也不能推断奖励跳过率。
旧的 Trackio 指标保留历史，新运行选择对应 run 查看当前三项诊断。

2026-10-06 的 40 轮记录：最近 10 轮均触发早停，只执行 550/2560 次计划更新（21.5%）；
已接受批次平均 KL 约 0.0048，而停止批次为 0.0319～0.0656，阈值 0.03。
因此不能用平均 KL 较小断言更新幅度小，也不能仅靠恒为 1 的早停标记判断严重程度。
价值 RMSE/回报标准差均值约 0.586，是拟合诊断，不是通关能力指标。

## 休息点防循环

YAML 可配置 `rest_site_guard: true`。仅针对休息点 SMITH：允许首次进入与取消，返回
相同可见游戏状态后屏蔽再次进入，仍保留其他动作。血量、牌组、楼层或选项效果变化后恢复；
revision 和临时实体引用变化不视作游戏进展。卡牌奖励跳过、其他取消、正常升级不受影响。
若没有任何替代动作则明确报错，不生成空动作空间，也不偷偷解除保护。

训练采样、初始基线和候选评估使用相同设置；Transition 保存过滤后的动作空间供 PPO
概率重算。结果中的 smith_cancellations 统计升级取消，smith_reentry_blocks 统计在该屏蔽
生效时成功执行替代动作的次数，不是模型原本想再次升级的次数。

默认关闭以兼容旧实验。开启会改变实验动作约束，不能在原目录直接 --resume。
历史本机配置为 `.local/experiments/long-d128-guarded.yaml`（不随仓库提供，运行以下示例前需重建），从旧实验冻结的
模仿初始策略重新开始，开启揭格托管，并在新目录重算基线；每角色 1 局，共 5 局，仅做快速检查：

```sh
caffeinate -i uv run --project . python -u -m autospire.cli.rl --config .local/experiments/long-d128-guarded.yaml
```

真实验证：第 40 轮模型原先卡住的四个角色/种子均成功越过升级取消点，屏蔽生效分别
5、4、5、7 次；Regent、Ironclad、Necrobinder 在 188、188、267 个动作后正常结束。
Defect 当时进入后续 CrystalSphere 事件后触发独立的 Godot.Vector2I.One 缺失接口异常。
该历史证据保留在 .local/diagnostics/rl-rest-guard-validation.json，不是策略学习提升的证明。
后续完整接入及兼容验证见下节。

## CrystalSphere 托管

guarded YAML 使用 `crystal_controller: visible-v1`，直接加载旧实验的 initial.pt，
无需扩词或提高 max_entities。默认 `disabled` 保持旧配置行为；控制器版本写入实验签名，
训练、初始基线和候选评估共用，切换版本必须新建实验，不能直接续接旧目录。

模型决定付款分支与后续奖励领取，程序只托管 3 或 6 次揭格。每次从合法动作中按顺序比较：
接触已知诅咒最少、待揭格与已揭正向奖励邻接最多、新揭格最多，最后按坐标和工具固定破平。
Small 可绕开已知诅咒，Big 用于更广探索；不读取隐藏奖励，不消耗训练随机数。
这是固定启发式，尚无证据证明其奖励收益最优。

网格在观察编码前自动处理，因此旧模型不会收到约 1780 个网格实体。PPO 将付款动作与其
后续揭格视作一次模型决策，不学习托管点击概率；训练轮次仍按模型动作数收集。
单局动作预算、提交/接收计数和引擎耗时包含托管点击。次数不递减或用完仍未退出会明确报错，
保留部分诊断，避免静默跳过事件。原生引擎继续处理诅咒、奖励及事件完成。
评估在揭格中途耗尽单局动作预算时记录 truncated 并继续其他局；训练采样仍停止并保存失败诊断。

看板只增加 `overview/crystal_games`：**本轮结束局中发生过托管的局数**，不是累计次数。
本地 completed_games、评估及失败记录包含 crystal_sessions、crystal_actions 和 crystal_runs。
每次小游戏只保存至多 6 次选择的坐标、工具、理由、预计/实际新增揭格数；末步棋盘消失时
实际新增数为 null，不冒充观测值。native_result 记录进入棋盘后至奖励结束的可见库存净变化
（金币、生命、牌组、遗物、药水），不把奖励列表当作已领取收益；付款已发生，不包含在此差值中。
grid_complete 与 complete 分别表示揭格完成和奖励流程完成。

本机旧 d128 initial.pt（max_entities=1024）已实际验证两个付款分支：分别托管 3/6 次后，
模型收到 84/88 个实体的奖励观察并成功选择 take_reward，无需迁移。尚未运行新实验的长期训练。

### 可选：直接由模型选格

引擎已接入模型选择格子的原生小游戏流程，静态目录 data/catalog-24724944.json
新增 2 个选择类别、1 个选择上下文和 15 个可见属性类别。旧词表仍严格校验，不能直接忽略未知值。
显式扩词的历史配置为 `.local/experiments/migrate-crystal-sphere.yaml`（不随仓库提供，运行示例前需按当前模型准备）：

```sh
uv run --project . python scripts/maintenance/migrate_policy.py --config .local/experiments/migrate-crystal-sphere.yaml
```

本机对应产物已生成于 .local/training/pretrained/crystal-sphere-d128，无需重复执行；脚本拒绝覆盖非空目录。
迁移源为旧实验 initial.pt，原权重不变。输出目录中的 migration.json 记录来源文件哈希、
新旧词表指纹、增加类别、资源上限及初始化种子。旧类别、共享语义身份和双方向关系嵌入
均按名称搬迁，处理排序导致的索引移动；旧观察的模型输出保持一致。新增类别按 seed=42
初始化，需要后续训练，不声称已经学会小游戏。

旧模型 max_entities=1024 不足以编码约 1780 个实体的初始棋盘；此迁移显式提高为 4096，
不改张量布局、网络宽度或已有权重。棋盘较大会增加模型计算量，尚未测定长训练吞吐。
迁移工具不迁移 PPO 优化器或价值头；新引擎和动作约束应使用新实验目录重算初始基线。
该迁移产物保留供显式选择模型揭格时使用；guarded YAML 不依赖它，首次启动不加 --resume。

本次适配的 PPO、日志及共享监控相关测试 30 项通过，1 项 MPS 测试因设备不可用跳过；
mypy、ruff 通过。验证未启动正式训练，也未改变初始策略选择。

## 编译与诊断

```yaml
compile: false
compile_backend: inductor
diagnostics: true
probe_every: 10
probe_samples: 16
```

使用 --compile 开启编译，--no-compile 关闭；--compile-backend 可选 inductor 或 aot_eager。
复用 bootstrap 的 compile_backbones，只原地编译 encoder/decoder 的张量计算。
采样、PPO 概率重算和独立评估都使用相应模型的编译骨干，动作协议及引擎 I/O 保持 Python 路径。
编译为 lazy，首个无梯度前向和训练前向/反向均可能有编译成本，动态形状也可能引发重编译。
失败会报错，不静默回退；修复环境或使用 --no-compile 后可从完整检查点恢复。
原地编译保持权重键名，支持编译训练后切回 eager 续训；这不绕过模型 schema 校验。

2026-10-05 本机 CPU 小测量：随机测试模型 d16、encoder/decoder 各一层、2 heads、batch=2、
2 个线程，在固定两条动作上做概率/价值前向和反向。PyTorch 2.14.1 的 Inductor 首次耗时
31.16 秒；预热后 10 次均值为 12.03 ms，eager 为 11.66 ms，约 0.97 倍，接近持平。
编译结果和梯度与 eager 在测试容差内一致。这不是正式模型、GPU 或含引擎的端到端吞吐，
不能据此断言较大模型是否加速；因此 compile 默认保持可选，实际模型需分别测冷启动与稳态。

每轮轻量诊断默认随 PPO 指标记录，不增加模型前向：未归一化 advantage 均值/标准差、
GAE 回报均值/标准差、采样时的价值均值、更新前价值 RMSE 与 explained variance。
explained variance 使用采样价值对比当前批次 GAE 回报，不是独立真实回报上的泛化指标。
当回报方差近零时仅记录 explained_variance_defined=0，不输出无定义的数值。
stopping_kl 单独记录触发早停的 minibatch KL，避免未执行更新时平均 KL 显示零造成误读。

diagnostics 控制额外固定样本探针；probe_every=0 或 --no-diagnostics 可关闭，
--probe-every 和 --probe-samples 可覆盖频率与数量。首次采样从该批次中用独立 RNG
选取最多 16 个观察，在更新前保存到 diagnostic-samples.json，并记录 anchor_round。
以后每 10 轮以及目标最后一轮使用同一组观察，恢复后继续复用；调小 probe_samples 会使用子集，
调大不会自动补充首批之外的观察。这是首次采样分布的诊断，不声称覆盖全部角色或阶段。

metrics.json 的 probe/ 字段包含固定观察上的价值均值、标准差、相对锚点的 RMS 变化，
以及复用 bootstrap 探针得到的最后一层不同身份卡牌表示差异、范数和趋同比例。
价值变化本身不等于改善；需结合每轮 critic 指标与独立评估理解。探针只检查每个观察中的
首对不同身份卡牌，不穷举所有实体对，也不自动改变学习率或中断训练。

探针强制 eager、无梯度，恢复模型模式及 Python/CPU/设备随机状态，不触发诊断 hook 的编译。
耗时单列为 probe/seconds，排除在采样与 PPO 更新耗时之外；结果也进入 metrics.json。
开启/关闭探针的 CPU 对照训练权重逐元素相同。相关测试 37 项通过，1 项 MPS 检查跳过；
包含 aot_eager 编译 PPO 更新、无前缀变化的检查点及 eager 恢复，mypy/ruff 通过。

## 中断与故障

2026-10-06：long-d128-01 在第 9 轮采样遭遇 Burst + Survivor 嵌套弃牌的引擎错误，
第 8 轮检查点完整保留（8192 个动作、571 次优化更新、56 局），未完成采样没有进入更新。
修复及真实引擎回归测试见 [引擎说明](../engine.md)。重建改变引擎指纹，不能直接恢复旧实验。
旧实验目录保留。此前记录的 `long-d128-02.yaml` 在当前工作区不存在，不再提供失效入口。
重新开始时复制 `configs/rl/local.yaml` 到 `.local/experiments/`，显式指定模仿模型和新的输出目录，
重新计算初始基线；首次启动不加 `--resume`。本机历史配置与已完成的迁移配置也存放于
`.local/experiments/`，其中输出目录可能已有产物，不能直接当作新实验模板运行。

checkpoint.pt 始终对应完整更新边界，开始采样前也保存第 0 轮快照。
采样/评估期间 Ctrl+C 回到最近完整检查点；更新期间首次 Ctrl+C 等待当前优化周期完成并保存，
再次 Ctrl+C 立即终止，不能把部分更新保存为完整轮次。

恢复会丢弃活动游戏和未完成采样，重新开局；累计已保存更新与游戏结果保留，不把丢弃游戏计作死亡。
sampling-cursor.json 在采样前预留种子编号，故障后可能出现编号空档，以避免重复使用已尝试的训练种子。

未知字段、未知冻结词表类别、引擎错误或训练采样单局动作数达到安全上限都停止实验。
failure.json 保存阶段、错误、最近完整轮次、丢弃/尝试动作计数及各引擎复现信息；
仅保留有动作数上限的命令序列与最后一次观察，不连续转储每步完整状态。
更新失败不会覆盖原检查点；若更新已保存但评估中断，恢复会补做该轮评估。

## 验证命令

```sh
uv run --project . pytest -q tests/training/rl/test_rl_policy.py tests/training/rl/test_rollout.py tests/training/rl/test_ppo.py \
  tests/training/rl/test_rl_training.py tests/training/rl/test_rl_diagnostics.py tests/policy/test_policy.py \
  tests/training/imitation/test_bootstrap.py tests/monitoring/test_monitoring.py
AUTOSPIRE_ENGINE="$PWD/vendor/sts2-cli" \
AUTOSPIRE_DOTNET="$PWD/.local/runtime/dotnet/dotnet" \
uv run --project . pytest -q tests/training/rl/test_rl_engine_integration.py
uv run --project . mypy
uv run --project . ruff check src tests scripts
```

真实引擎测试是少量开局/动作集成验证；正式模型上的完整局、10＋100 轮与效果验收仍待执行。
