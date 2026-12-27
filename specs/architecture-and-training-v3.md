# AutoSpire V3 精悍高吞吐架构、特征与独立蒸馏规格

## 问题陈述

截至 V2 实验 `g4-l8-d384-64x4-4096-20261226`（`R7632`，全 6 角色 A9，留出贪心胜率 `26%–49%`，均值 `~36%–39%`），对照实时数据与 `arXiv:2611.31076`（AlphaDefect，STS2 全 6 角色 A10 贪心 `62%–77%`）定位出五个结构与训练瓶颈：

1. **吞吐受限于单模型过重**：V2 `L8·D384` 活跃参数达 `29.1M`（总参 `73.3M`），在 G4 上吞吐约 `10k dec/s`（6 角色合计 `7632` 轮仅 ~`0.84B` 决策、单角色仅 ~`0.14B`，远低于 A10 高胜率所需的 `1B+` 决策量）。
2. **场景与输出头缺乏解耦**：76% 战斗步与 24% 局外步共用同一个角色 FFN、同一个 `ActionHead` 与同一个 `Critic Readout`，战斗算术梯度持续挤压局外构筑、选路与经济决策容量。
3. **缺少引擎确定性后果特征**：模型需从原始牌面、Buff 与怪物意图心算精确伤害/破甲/斩杀/结束回合承伤（`arXiv:2611.31076` 消融显示去掉引擎预计算后果胜率下降 ~`8.3pp`）。
4. **A10 双 Boss 奖励盲区与非平稳偏差**：现有 3 头 Critic 未区分 A10 三幕第一 Boss 与最终通关；`efficiency_penalty = 0.03` 未进入 `state_value` 造成 Critic 系统偏差并惩罚多牌循环流；`adaptive_value_weights` 随滑动胜率持续漂移。
5. **超参数过多且后期缺乏自适应收敛**：恒定学习率（`0.00075`）与固定高目标熵（`0.42/0.35`）在后期平台期制造明显贪心评估抖动；固定 GAE $\lambda = 0.985$ 无法同时适配不同角色/进阶的真实单幕与长战步数尺度。

## 解决方案

构建 **AutoSpire V3**，覆盖模型、特征、奖励/信用、自适应优化与独立蒸馏五层：

1. **精悍高吞吐 V3 模型（`L8 · D256 · H4`）**：
   - 共享主干 `width=256, heads=4 (head_dim=64)`，8 层 Actor Transformer + 3 层共享主干特权 Critic Transformer（总参 ~`36M`、活跃参 ~`12.5M`，较 V2 缩小 `2.3×`）。
   - 全层 FFN 采用三路加性 MoE：`Shared(256) + Character(384 × 6) + Scene(256 × 4)`（活跃宽 `896`），4 场景由引擎确定性路由：`combat`、`card_select`、`map`、`meta`。
   - **4 套同构 `ActionHead`**（与 4 场景一一对应，各含独立 `CrossActionAttention` + 评分层）与 **双域 `Critic Value Readout`**（`combat` / `between_combat`，各输出 `6 角色 × 4 条件 Boss 头`）。
   - 保留 `SuccessorHead` 代码供无教师冷启复用，但 `sceneLayers` 的 `| I` 变为可选，V3 默认关闭（零开销）。
2. **公开引擎后果特征与特权精简**：
   - Rust `spire-sim` 确定性输出 `scene_kind`（4 类）、`PLAY_CARD` 候选精确后果（伤/破甲/击杀/AOE/格挡/回费/抽牌/自伤回血）、`END_TURN` 承伤/致死预览与局外牌库/路径摘要；实机 Bridge 缺失字段按 `Absent` 退化。
   - 特权 Critic 裁剪 `hidden_map` 为本幕剩余可达节点，补充抽牌堆下回合必抽标记与问号房具体事件 ID，并透出 A10 双 Boss 4 元终局结果。
3. **4 头 A10 平稳奖励与严格因果步数自适应 GAE**：
   - Critic 与回报统一升级为 **4 条件头 `(q1, q2, q3, q4)`**（A0–A9 自动掩码 `q4`；A10 区分第一与第二三幕 Boss），移除 `efficiency_penalty` 与非平稳 `adaptive_value_weights`，改用平稳里程碑权重并支持 `pureVictory: true` 收口模式。
   - 按 `(character, ascension)` 滚动统计单幕非战斗步数与单场战斗步数 EMA，严格因果（上一轮冻结）自适应计算 $\lambda_{\text{critic}}(c, a)$ 与 $\lambda_{\text{combat}}(c, a)$。
4. **双环自适应学习率、动态熵地板与 `task-033` 专家优化器修复**：
   - 内环按 `approx_kl` EMA 维持稳态步长；外环按留出评估平台（`patience=5`，课程晋升自动重置）逐级降温 `lr_cap` 与 `desiredKl`。
   - `AdaptiveEntropyState` 联动外环 `lr_cap` 从高探索地板（`0.40/0.35`）平滑滑向低噪精调地板（`0.22/0.20`），放松 `alpha_min`。
   - 合并落地 [task-033.md](../issues/task-033.md)，按 `(branch, expert_group, expert_name)` 精确保存与校验角色/场景双专家的优化器活跃状态与局部步数；精简日常 YAML 配置至 ~7 个核心算法旋钮。
5. **独立蒸馏实验（`autospire distill`）与无损 RL 接力（`--init-from`）**：
   - 通过独立实验加载冻结的 V2 教师（如 `R8192` 的 `model.pt` + 嵌入式词表），利用词表映射适配器在同一批 Rust 帧上免二次模拟为 V3 学生打软标签（阶段 1 教师引导采集 → 阶段 2 学生 DAgger），联合拟合 Forward-KL 与 Critic 软 BCE，产出标准可复用 `autospire-checkpoint-v5`（含继承的课程进度）。
   - 后续任意 RL 实验通过 `autospire train --init-from <distilled>` 直接载入权重与课程，以全新 RL 优化器从第 0 轮全速起跑。

## 调用场景

1. **US-1（高吞吐 V3 模型推理与训练）**：作为训练者，我希望运行 `configs/models/scene-l8-d256-v3.yaml` 时，模型按 6 角色 + 4 场景确定性路由 FFN、按 4 场景路由 `ActionHead`、按战斗/局外路由 4 头 `Critic Readout`，并能在无 `| I` 时跳过后继头，同时继续能以只读配置加载既有 V2 `L8·D384` 检查点作为蒸馏教师。
2. **US-2（公开后果特征与特权裁剪）**：作为策略/Critic 训练者，我希望 Rust 原生帧在每步提供确定性 `scene_kind`、候选动作精确后果、`END_TURN` 承伤预览、局外摘要与本幕裁剪 `hidden_map`，且不泄露隐藏信息、实机 Bridge 缺字段时平滑退化。
3. **US-3（A10 4 头平稳奖励与自适应 GAE）**：作为训练者，我希望 A10 双 Boss 获得清晰阶梯信号、`V(s)` 与 `Y` 严格无偏同构，且不同角色/进阶自动匹配各自步数尺度的 $\lambda_{\text{critic}}$ 与 $\lambda_{\text{combat}}$。
4. **US-4（自适应 LR/熵与精简超参）**：作为实验者，我希望日常 YAML 只写 ~7 个核心旋钮，学习率自动稳住 KL 并在评估平台期自动降温、熵地板同步收敛，且多专家优化器检查点在稀疏激活下安全保存恢复（关闭 `task-033`）。
5. **US-5（独立蒸馏与 RL 接力）**：作为实验者，我希望执行 `autospire distill` 将 V2 `R8192` 蒸馏成可复用的 V3 检查点，再用 `autospire train --init-from` 启动纯净 RL 实验并在仪表盘完整观测两段曲线。

## 实现决策

- **兼容边界（按 `AGENTS.md` 与蒸馏需求）**：
  - V3 现行 RL 检查点契约允许破坏旧优化器格式（落 `task-033` 按 `(branch, group, name)` 保存专家活跃状态，不保留旧 `optimizer.pt` 兼容分支）；
  - **显式保留 V2 `model.pt` + `checkpoint.json` 只读教师加载能力**：通过干净的配置字段默认值（`sceneExperts=None`, `sceneActionHeads=False`, `critic.actBossHeads=3`, `critic.domainReadouts=False`, `sceneLayers` 可含 `| I`）实现，不引入脆弱的旧版本探测分支。
- **4 场景确定性枚举**：`0=combat`（含战内选牌）、`1=card_select`（局外奖励抓牌/删牌/升级/变换/水晶球选牌）、`2=map`、`3=meta`（商店/篝火/事件/非选牌奖励确认）。
- **跨词表教师适配**：`distill` 在初始化时构建 `V3 vocab -> Teacher vocab` 的只读索引映射表（新增 V3 后果角色/符号在教师侧自动忽略），无需在模拟器中重复执行两遍。
- **ADR 更新**：新建 `docs/adr/0004-v3-scene-moe-and-distillation.md` 记录 V3 架构、4 头奖励、步数自适应 GAE 与独立蒸馏决策，并在 `docs/adr/0003-rloo-combat-gae-and-privileged-critic.md` 标注演进引用。

## 测试与验收

验证入口：
- Rust 原生构建与测试：`python3 vendor/spire-sim/tools/build_campaign.py --offline && python3 vendor/spire-sim/tools/build_campaign.py --test --offline`
- 静态检查：`uv run ruff check src tests && uv run ty check src`
- Python 单元测试与集成测试：`PYTHONPATH=. uv run pytest -q tests/autospire tests/kernels`
- 仪表盘 Worker/UI 测试：`bash deploy/dashboard-worker/sync-ui.sh && node --test deploy/dashboard-worker/test/*.test.mjs`

整体验收条件：
- [x] (`task-043`) Rust 原生帧与 Python 打包链路稳定产出 4 类 `scene_kind`、候选 `PLAY_CARD` 精确后果、`END_TURN` 承伤预览、局外摘要、本幕裁剪 `hidden_map`、问号房事件 ID、下回合抽牌标记与 A10 4 元 Boss 终局，且 Rust 与 Python 单元测试全通过、不泄露隐藏状态。
- [x] (`task-044`) `configs/models/scene-l8-d256-v3.yaml` 构建出 `L8·D256·H4`（活跃参 ~12.5M / 总参 ~36M）、三路加性 MoE、4 套 `ActionHead`、无 `SuccessorHead`、3 层同构 Critic + 双域 4 头 Readout，前反向与静态分桶/CUDA Graph 路径测试通过，且 V2 `L8·D384` 模型配置与权重加载无回归。
- [x] (`task-045`) 4 条件头 A10 奖励与 `state_value` 严格同构（零 `efficiency_penalty`）、支持 `pureVictory` 模式，按 `(character, ascension)` 因果步数自适应计算 $\lambda_{\text{critic}}$ 与 $\lambda_{\text{combat}}$ 且支持显式覆盖。
- [x] (`task-046`, 关闭 `task-033`) 双环自适应 LR（KL 内环 + 评估平台外环，课程晋升重置）、联动动态熵地板、按 `(branch, group, name)` 精确校验的专家优化器状态与精简配置全部通过单元测试与跨轮检查点恢复测试。
- [x] (`task-047`) `autospire distill` 能以 V2 `L8·D384` 检查点为冻结教师对 V3 `L8·D256` 学生完成教师引导 + DAgger 蒸馏（跨词表/跨特征免二次模拟），保存标准检查点；`autospire train --init-from` 能载入该蒸馏检查点权重与课程并以全新优化器执行正常 RL 回合。
- [ ] (`task-048`) 仪表盘配置、指标提取、文档与 ADR 同步完成；端到端集成测试（V2 教师 → `distill` → `--init-from` V3 RL + 跨轮恢复）与独立空白上下文 `reviewer` 审查通过。

## 范围之外

- 本次不修改或中断正在 G4 上运行的 V2 实验（`g4-l8-d384-64x4-4096-20261226`），不自动执行 Cloudflare Worker 外网部署。
- 本次不实现推理期树搜索（MCTS / PIMC），保留纯 1-step 策略与现有 `autospire play` 接口。

## 补充说明

- 实施就绪状态：**已确认就绪**（用户已确认架构、特征、奖励、自适应机制、独立蒸馏与 `/to-spec` + `/implement` 授权）。
- 任务拆分：`issues/task-043.md` – `issues/task-048.md`（并整合关闭 `issues/task-033.md`），依赖无环。
