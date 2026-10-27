# 03 — 离散 Flow 模型与完整动作会话

## What to build

依据 [规格](../spec.md)。负责 Flow 动作表示、论文方法核实、条件概率路径／采样、终点损失、合法完整动作解码与 PolicySession 集成；保持共享Scene/Trace接口与旧模型路径回归。范围 src/policy（除新IQL模块）、必要模型配置字段与对应测试；不改训练编排。使用源论文主方法，明确动态语法适配。新增模型选择模式可暂用 SceneTraceConfig 字段，默认旧模式，生产配置最终由集成处理。

实施必须遵守 implement-spec 与 tdd 技能；用户已确认 PolicySession 完整动作链路与转移／Q/V 数值契约测试边界，无需再次询问。只运行有界测试／冒烟，正式训练由用户启动。

## Blocked by

None

## Status

ready-for-agent

## 验收标准

- [x] 通过公开会话生成合法动作，保持因果／事务／随机流；动态对象、普通／多选／水晶动作；训练和采样共享Flow契约，路径内PAD监督；可训练完整动作Q编码的接口与集成方明确。
- [x] 定向验证通过，记录结果及完成日期。

## Comments

2026-10-27：从总任务 01 拆分；状态不代表依赖解除或已经完成。

2026-10-27 实现接口（`action_mode='flow'`，默认保留旧模式）：

- `SceneTracePolicy.decision_features(memory) -> DecisionFeatures`：单次因果 Trace 前向；`hidden[B,T,D]`、`states[N,D]`、`locations[(trajectory,timestep)]`、`scenes[N]` 与输入 memory 同批复用。N 包含所有非终局决策，包括强制完整动作与没有后继的末动作；当前动作只在下一位置的历史融合中出现。
- `flow_supervision(features, *, action_weights: Tensor | None = None, generator: torch.Generator | None = None) -> FlowSupervision`：`per_action_loss[N]` 先按场景确定的全部路径槽求平均，短动作结束后的 PAD 同样监督；`loss_sum` 是停止梯度的逐动作权重乘 CE 后求和，`unweighted_loss_sum` 不加权，`action_count=N`，`slot_count` 为总路径槽容量。分母用动作数，不用真实动作长度或权重和；外部资格 mask 应先由集成层决定，未具 TD 资格的动作权重明确传 1。
- `encode_current_actions(features) -> Tensor[N,D]`：独立可训练 `q_action_encoder` 自带操作、对象与水晶 tool/x/y 表示及完整动作编码；读取当前完整动作，包括最后动作；不读取 Flow 或历史 action_encoder 参数。双 Q 直接将其与同批 `features.states` 组合。EMA 应覆盖共享 Scene/Trace、历史操作/对象投影、历史动作编码、融合、起始动作、晶球场景路径和 q_action_encoder，排除 Flow 头。
- `flow_endpoint_logits(features, noisy_actions, times)` 提供场景域上的数学契约入口；`FlowLayout.from_scene(...).tokens(action)` 产生完整槽表示。中间槽可跨角色不一致，只有最终合法语法束搜索结果提交引擎。
- `PolicySession.flow_fallback_count` 统计保留历史内已提交的确定性合法完成，受事务、crop 与 reset 管理。Flow 的 `sample` 第二返回值为终点槽对数分数，不是完整动作边缘 log_prob；旧 `score`、`log_prob`、`supervise` 接口在 Flow 模式显式拒绝，行为训练使用新接口。原生评估丢弃该第二返回值，不产生 NLL 指标。

论文核实：源论文 [Eq.3/4、4.2/4.3、Eq.7](https://arxiv.org/html/2602.06138v3) 使用线性混合路径、非终点到终点的 `1/(1-t)` 跳变率、按坐标分解的联合 CTMC；原训练是加权 rate L2，原采样为须满足 `h*lambda<=1` 的 Euler。此实现按规格采用 endpoint CE：分类对数损失是条件终点后验的严格适当评分，最优后验的条件期望给出同一边缘生成率；有限容量下不声称等于 rate L2 的优化过程或继承完整 QDFM 保证。每步使用冻结后验的 reset 生成器矩阵指数 `exp(-dt/(1-t))*delta_current + (1-exp(-dt/(1-t)))*posterior`，最后一步直接用终点后验完成约束解码；16 步、束宽 8、动态角色域、终点约束投影和 IQL 权重均为项目适配。act 与 sample 均按会话 CPU RNG 采样初始均匀噪声和中间 CTMC，greedy 仅指最后对终点槽分数的合法束投影，整体生成仍随机；sample 在最终槽分数加独立 Gumbel 后束搜索，是近似约束终点采样。均不宣称精确 CTMC 或精确联合动作概率。

checkpoint 使用独立 `scene-trace-flow-v1` 与 `FLOW_CONTRACT`，保留预处理 schema 指纹及旧 v16 模式。新增 flow_layers/flow_steps/flow_beam_width/flow_schedule 随模型保存；query_head 编译入口指向 Flow 张量前向，action_encoder 同时编译历史与 Q 动作编码。训练随机流由调用方显式 generator 管理并纳入阶段 checkpoint；会话使用既有独立 CPU generator。

2026-10-27 完成：新 Flow CPU 契约／会话测试 8 项通过；与旧 PolicySession、批量会话、完整动作、历史、水晶、推理解码及 SceneTrace 组合回归 70 passed、1 skipped（11 项 MPS 过滤）。新增两项最大 11×11 晶球的 MPS BF16 SDPA/GDN2 训练反向与会话测试因当前进程 MPS 不可见跳过，交集成阶段运行；未运行正式训练或原生游戏质量验收。定向 mypy 4 源文件与 ruff、diff-check 通过。额外全 src mypy 有 12 个未改文件中的 113 个既有错误（replay/source、replay/ingestion、game/diagnostics），不扩大任务修改。CPU AOT 验证训练损失／梯度和会话采样与 eager 一致；12 次小模型更新验证 endpoint CE 可下降。保存加载后的混合多选／水晶会话保持固定种子序列和批量重排一致；随机源中断验证事务恢复。正式阶段 checkpoint、全路径 EMA、真实 native 执行及资源测量由后续集成验收。

2026-10-27 集成补验：主工作区真实 MPS BF16 有界训练反向与 PolicySession 测试，SDPA/GDN2 两项均通过（2 passed，8 deselected，7.89 秒）。仅 fixture 小模型，未运行正式训练或游戏质量评估。
