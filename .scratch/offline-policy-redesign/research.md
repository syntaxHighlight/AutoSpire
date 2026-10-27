# 固定混合质量数据下的策略／价值重设计调研

日期：2026-10-27。性质：只读数据与代码审计、论文核实、解析小实验；不是新模型的质量验收。实施设计见 [spec.md](spec.md)。

> 后续决策更新（2026-10-27）：用户选择直接采用结构化离散 Flow，并以全量合格数据训练 IQL，不运行多路线对照。当前执行范围以 [spec.md](spec.md) 为准；下文保留初次调研时的推荐与证据，候选重排、无读档优先及实验阶梯不再是实施要求。后续规格的新增工程默认值不属于下文论文已验证的结论。

## 初次调研结论（路线已由后续规格取代）

优先采用「完整动作条件行为模型 + 独立 IQL critic + 有限候选策略提取」作为可检验的新方案。保留 Scene／Trace 与动态合法动作语法，改变多选条件化与价值训练契约。比较同一个 critic 的两种提取：BC 候选重排与 IQL 优势加权，避免把价值估计和生成模型同时更换后无法归因。

这不是声称 IQL 或 2026 年论文已经解决本项目。现有证据首先要求解决标签身份、结果语义、恢复分支和度量口径；Flow Matching 不是这些问题的直接修复。原始结果标签应保留并分类，但不能无条件贴到重建场景上。

## 1. 数据证据

数据路径：`.local/data/replay-traces-merged-20261026/preprocessing.sqlite3`。本轮子代理以只读 SQLite 和原始 journal 审计，未启动引擎、训练或下载新数据。

预处理状态：4551 succeeded、6 failed、33 excluded、177 unpublished。下列统计仅对应 4551 succeeded，不外推其他状态。

训练／验证为4324／227条；预处理共1,616,879步，压缩BLOB约7.46GB、解压正文约59.81GB（十进制）。本轮只读元数据和原始journal，未将约60GB数组全量解码。全部成功条目的导出证明是 `replay_status=completed / verification_status=not_run`，不能称为已通过第二次独立复播（`training/preprocessing/worker.py:83`）。

### 1.1 状态名称不是价值标签

| 构建结束状态 × source.win | 数量 |
| --- | ---: |
| death × 0 | 2132 |
| victory × 1 | 591 |
| prefix × 0 | 647 |
| prefix × 1 | 381 |
| recording_exit × 0 | 800 |

**不能据此声称只有 2723 条真实终局。** prefix 中也有 10 条原生死亡和 1 条原生胜利；实际 `status.native_result` 为：死亡 2142、胜利 592、未知 1817，真实终局合计 **2734**。这一数量与历史训练的 value_count 2599 + 验证 135 一致。

复现查询：

```sql
SELECT json_extract(provenance,'$.status.end'),
       json_extract(provenance,'$.status.native_result'),
       json_extract(row,'$.source.win'), count(*)
FROM trajectories WHERE state='succeeded' GROUP BY 1,2,3;
```

有 1 条 source.win=1 但 native_result=death，已足以反驳「来源相同所以结果能直接转移」。

### 1.2 原始标签有用，但必须区分证据层

4551/4551 原始 journal 的 SHA256 与 prepared source 匹配，header 角色／难度／seed 也全部匹配；末行均为 `t=end,capture_status=complete`。这证明文件绑定，不证明重建游戏状态与来源一致，也不证明 `complete` 是游戏终局。

- 800 条 recording_exit 中，原始尾部有 61 条 death/is_game_over=true/hp=0，739 条 left_run/is_game_over=false/hp>0。
- 647 条 prefix × source.win=0 中，535 条原始 death，112 条 left_run。仍需结合 death cause 和结局事件解释，不能仅看 hp=0。
- source.win=1 中有 13 条原始尾部出现 death，但均是最终 Boss 胜利 → THE_ARCHITECT → PROCEED → RUN_MANAGER 清理。这是胜利结局变体线索，不能粗暴改为失败；原生终局仍独立判定。
- 原始 index 总计 11900 条：win=0/abandoned=0 为6263，win=0/abandoned=1 为2963，win=1/abandoned=0 为2674。该总体不是本次4551训练集。

当前回放有意只要求动作所需身份／参数与可执行性；来源 HP、金币、整副牌组、来源胜利不作执行门槛，且允许不同候选形成不同可执行路径。见 [回放验收契约](../../docs/validation/replay-ir-execution.md) 第8–10、48行。训练终局来自原生最后 game_over 观察，见 `src/training/data/dataset.py:170`。

原始 journal 不是完整 Scene 快照：抽查存在 header 初始牌组／遗物／药水、deck 快照、HP／金币／房间／战斗／意图／出牌等事件，但缺少通用的逐决策完整观察。可重建显式缺失的原始公开宏观状态，不能声称能直接生成当前完整 Scene。`rng_state`、实际 draw_order 等隐藏／未来字段不得直接作为策略输入。

### 1.3 读档与恢复选择偏差

4551 包全部存在，IR restore 共6072次。source reload 判定使用 journal resume／重复 header；IR restore 另行统计。

| 原生结果 | 无源reload／无IR restore | 无源reload／有IR restore | 有源reload／无IR restore | 两者都有 |
| --- | ---: | ---: | ---: | ---: |
| death | 1139 | 111 | 3 | 889 |
| victory | 155 | 93 | 0 | 344 |
| unknown | 881 | 125 | 206 | 605 |

有 source reload 的轨迹2047条，有 IR restore 的2167条。无 source reload 有2504条，其中真实终局1498（死1250／胜248），未知1006；同时无 IR restore 有2175条，其中真实终局1294（死1139／胜155）。

`search_attempts>0` 有2508条，其中真实终局1568（死1091／胜477）。构建搜索和玩家读档不是同一原因，不能一概称为挑选胜利；但只看最终保留分支，可能引入来源或重建选择偏差。

反例：玩家看到坏抽牌后读档，改选动作；保留路径的转移都真实，动作却用了模型看不到的未来信息。IQL、AWR 或源胜负分类都不能凭最终分支自动恢复自然环境的条件分布。`src/training/data/replay.py:130` 与 `docs/reference/replay.md` 描述了废弃分支裁剪。

## 2. 历史训练与动作架构证据

真实长训产物 `.local/training/scene-trace-20m-v15-merged` 是 **v15**；当前代码／ADR为 **v16**，新生产输出目录尚无完整训练。不能将v15结果归因于未完整训练的v16。

- v15 实际参数11,039,669；Scene192、4摘要、Trace768、动作／价值内部192，Scene有效8层、Trace有效4层；目录中的20m不是参数实测值。
- 4 epoch、967更新；实际 run-config 中 AWR 开启，预热1 epoch、渐入1 epoch、温度1、权重0.2–5。当前YAML关闭是本轮对话之前的配置改动，不改变历史运行。
- 最终验证动作CE约0.76877，teacher-forced choice约82.34%，完整动作约71.11%；后者仍基于示范前缀，不是自由生成的完整动作准确率。
- 同轮验证分场景完整动作准确率：商店45.12%、卡牌选择51.41%、卡牌奖励60.15%、战斗69.46%、奖励屏幕90.92%。差异真实存在，但需控制候选数、频次与动作长度再判断原因。
- 最终已记录自主评估各难度50局：A0为1胜／46死／3超时，A5为1胜／49死，A10为0胜／50死。不能从高示范准确率推导自主游戏质量，也不能从小样本证明AWR导致失败。
- 上述为后续独立多难度评估；训练本轮最后A0为0胜／47死／3超时。两种suite／执行路径不同，不当作严格配对提升。
- 末次更新28.67秒，只是单步记录。旧资源记录是M4 Pro／24GiB；本轮未重新确认硬件或测新方案峰值。旧footprint含缓存等，不能当存活张量内存。

正式v15训练约15.24小时；967步耗时中位数50.30秒，有效动作吞吐中位数118.75/秒。采样footprint最大31.45GiB、RSS最大8.15GiB、MPS driver最大7.76GiB，不能相加或当硬峰值上界。

不能据此说价值模型完全无用：v15的134条完整held-out自然频率诊断中，V/Q平均MSE为0.23723，优于常数基线0.33795、公开进度分组基线0.32160；但未证明候选动作排序有效。来源为 `.local/diagnostics/value-merged-20261027/decision-summary.json`。操作95.67%／源对象45.38%／目标63.31%的更细角色数字来自v12第31步的10条训练轨迹，不能挪作当前v15验证结果；当前缺少同口径完整验证集角色分解。

来源：该目录 `run-config.json`、`resolved-config.json`、`parameters.json`、`training-status.json`，以及 `.local/training/trackio/autospire.db`。当前融合小模型冒烟见 [融合验证](../../docs/validation/fused-decision-trace.md)：4条训练／4条验证、12更新，验证价值仍略差于常数基线；不是生产模型质量证据。

动作结构核查：

1. 普通动作已有操作／源／目标角色与前缀条件化，未发现漏掉源对象条件的明确缺陷（`complete_action.py:97,118,344`，`test_complete_actions.py:55`）。
2. 多选对象和finish只打分一次，后续只变合法集合；这是契约和测试规定的限制，不是实现bug（`scene_trace.py:1105,1458`，`inference_decode.py:159`，`test_complete_action_distribution.py:28`）。不能表达已选牌改变剩余牌的互补／互斥价值。
3. 损失是完整动作所有选择NLL之和，再按有效完整动作归约。长动作包含更多监督项；改成每token平均会改变训练目标，不能当无害修正。
4. 候选数、动作长度、强制选择、类别频次、teacher forcing都能造成准确率差异。旧Scene坍缩已有修复，不能仅凭旧诊断断言当前仍坍缩。
5. 当前builder丢掉最后非终局after，streaming路径在删除废弃分支后没有执行相邻after/before一致性检查；其他validated路径才检查。因此不能仅修改loss就把当前数组升级为TD数据（`dataset.py:141,153,170`，`replay.py:138,204`）。

## 3. 文献比较：方法／实验／适用边界

以下只引用一手论文、会议页面或作者代码。结果属于各自任务，非AutoSpire效果预测。

| 工作 | 核实的证据 | 本项目取舍 |
| --- | --- | --- |
| [IQL，ICLR2022](https://arxiv.org/abs/2110.06169)、[官方critic](https://github.com/ikostrikov/implicit_q_learning/blob/master/critic.py) | 对Q平均随机未来，再对数据动作的Q做expectile；不查询未见动作来构造训练目标 | 保留成熟价值学习基线。不是对单次幸运return做上expectile；需真实转移，不能填补不存在的next observation |
| [IDQL，2023](https://arxiv.org/abs/2304.10573)、[代码](https://github.com/philippe-eecs/IDQL) | 行为生成分布与IQL critic分离，再提取策略 | 借用分离原则；已有离散自回归策略，无须照搬连续扩散生成器 |
| [A2PO，NeurIPS2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/333a7697dbb67f09249337f81c27d749-Abstract-Conference.html)、[方法](https://arxiv.org/html/2403.07262v4)、[代码](https://github.com/Plankson/A2PO_gym) | 优势条件CVAE区分混合行为。Halfcheetah random-expert报告90.3±1.6；固定训练条件消融5.8±1.1 | 与混合质量问题相关，但上游是连续动作；`use_discrete`不是支持离散动作。优势条件自回归头属于待验证适配，不列首版 |
| [BPR，AAAI2025](https://ojs.aaai.org/index.php/AAAI/article/view/34267)、[方法](https://arxiv.org/html/2503.00930v1) | 同状态动作的相对log概率、Q和行为密度差回归。Antmaze-large-play 70.3±8.3；行为Q版本仅10.4±2.9 | 提取目标不能弥补差critic。已有BC联合概率可省去EBM，但这是新适配；只能同状态比较，不能跨局胜负配对 |
| [Decoupling Policy Extraction，2026-08预印本](https://arxiv.org/html/2608.20909v1) | 连续FM-BC＋IQL排序在OGBench报告47.89→68.49%。但每任务选最佳N，BC和critic各训练1e6步，coupled基线共1e6步；部分任务N增大反而退步 | 支持独立测试提取策略，不足以证明全面优越。我们固定K和总预算、最终种子不调参 |
| [SPIN，ICLR2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/90fecf45eff4afdce8b7cf2b67d7aa6e-Abstract-Conference.html)、[方法](https://arxiv.org/html/2601.04441v1) | 先学习动作结构，再冻结表示训练控制头；实验是离散化DM Control，假设固定笛卡尔积动作 | 支持把结构学习与控制拆开；对象指针和变长有序多选不是固定维度组合，不能直接套其结构或速度倍数 |
| [BraVE，NeurIPS2025](https://papers.neurips.cc/paper_files/paper/2025/file/677f55fb1c676ba02f8e38ccbe893a71-Paper-Conference.pdf) | 树形遍历保留联合动作Q，避免全枚举；固定子动作顺序是限制 | 支持完整动作联合评分与有限搜索；本项目采用现有语法树和BC候选，不额外引入静态动作树 |
| [离散Flow Matching，2026](https://arxiv.org/html/2602.06138v3) | Q加权CTMC生成；离散化MuJoCo、多目标和多智能体实验，作者标注NeurIPS2026接收 | 不自动解决Q偏差或原始标签错配。多轮生成、动态合法路径和对象引用需新设计；暂缓 |
| [DRIFT，2026预印本](https://arxiv.org/html/2605.12379v2) | 离散flow离线到在线；Jericho报告含额外100K在线步，非纯离线结果；候选覆盖和路径正则均重要 | 候选覆盖值得借鉴。用户不提供更好数据，主方案不依赖该在线预算 |
| [Stop Regressing，ICML2024](https://proceedings.mlr.press/v235/farebrother24a.html) | 分类式价值损失在Atari／Wordle等测试；有奖励噪声和随机转移消融 | HL-Gauss可作critic优化消融，但不等于获得校准不确定性，不能修复错误标签；首版先保留标准IQL MSE以隔离变量 |
| [DoC，ICLR2023](https://arxiv.org/abs/2210.13435)、[Can't Count on Luck，NeurIPS2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fe90657b12193c7b52a3418bdc351807-Abstract.html) | 分别在随机环境检验未来／回报条件策略，后者包含2048及随机对手Connect Four | 用于设计随机性压力测试；并非直接证明AWR必败，不把复杂未来潜变量加入首版 |

## 4. 解析压力测试：不是每个噪声说法都成立

本轮执行了无训练、无游戏采样的精确期望计算。一个状态、两个等概率行为动作：安全动作恒得0.5；冒险动作20%得2、80%得0，均值0.4；精确V=0.45。温度1、权重clip[0.2,5]，与历史AWR范围一致。

| 提取方法 | 冒险动作概率 | 策略期望回报 |
| --- | ---: | ---: |
| 原行为 | 0.500000 | 0.450000 |
| 单次return−V的MC-AWR，按无限数据期望计算 | 0.580108 | 0.441989 |
| 平均Q−V加权 | 0.475021 | 0.452498 |

这证明在混合数值回报上，精确基线和当前裁剪范围也不普遍消除指数权重的幸运偏好；不证明实际训练已经出现同一效应。

**反例边界：**若目标只有二值胜负z，同一状态下基线固定，期望权重为 `p*w(1−V)+(1−p)*w(−V)`，对胜率p单调。因此不能把上述现象不加区别地推广到所有二值结果加权；有限样本、模型误差、玩家混杂和读档选择仍存在。

复现只需Python标准库：`w(x)=min(5,max(.2,exp(x)))`，安全权重`w(.05)`，冒险权重`.2*w(1.55)+.8*w(-.45)`；归一化得到表中概率。本轮用项目解释器执行并断言两种策略回报分别低于／高于0.45。首次uv默认缓存受沙箱限制，改用`uv --cache-dir /tmp/autospire-research-uv run --project . --no-sync python`成功；没有修改项目环境。

## 5. 独立审查后纳入的限制

- 原生真转移也可能受读档／构建选择偏差影响；无reload子集不称为已证明无偏。
- IQL expectile V、示范MC V、源胜负概率不能混成同一输出。首版不加同头MC联合约束。
- γ=1截断链无终局锚定时，低TD残差不代表绝对价值可识别；完整／截断组单独报告。
- 冻结BC表示是廉价起点，不保证含有价值所需信息；允许后续独立critic表示适配，但禁止一开始同时扫所有结构。
- K定义为总候选数，含一条greedy；K=1必须严格退化为BC。更多候选也可能放大Q外推误差。
- 最小双Q或双Q分歧不是统计置信界。离线CE、TD误差、MC相关性都不能证明动作排序正确。
- 最终质量必须使用原生游戏配对评估；此评估不回流训练，主线不依赖新增专家数据或在线采集训练数据。

最终文档经独立审查，无阻塞项。另已收紧：全量／无reload比较使用相同有效转移和优化器更新预算；target Q包含可训练动作编码器；现有227条只作dev，新的最终测试指原生游戏种子，不把历史验证集改名为新test。
