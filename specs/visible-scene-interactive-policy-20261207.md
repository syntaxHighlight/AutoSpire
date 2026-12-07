# 按场景可见域、上下文交互读出与薄后继头的策略/价值架构重构

已完成 · 2026-12-07（全量 834 测 + 5 角色实机 `--debug-validation` + GPU 探针 + 独立审查通过；见 [ADR-0011](../docs/adr/0011-visible-scene-interactive-policy.md)）

## 问题陈述

基于 2026-12-07 对 26M 五角色基线模型（`rloo-all-characters-23M-16x4` 跑至第 1,267 轮、检查点 `round-1266`）的训练日志分析与 GPU 探针诊断（5 角色 × 4 局、5,596 步），模型在 `round-1024`（留出均层 22.73）至 `round-1248`（均层 22.62）出现明显平台期，根因来自五处架构级瓶颈与数值失配：

1. **后端 3-query × 预主干 `entity_keys` 加性读出瓶颈**：[recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 丢弃 12 层主干输出的全部上下文实体表征，只抽出 3 个全局 `scene_query`（`q[0]` 给操作、`q[1]` 给 `source`、`q[2]` 共用于其余全部角色）与未过主干的 `entity_keys` 做纯加性点积。实测 3 个 query 跨帧余弦高达 `0.9239`，随机互换不同战斗帧的整个 12 层主干输出后 **98.26%** 的战斗 Top-1 动作不变；策略在非战斗选牌/商店/篝火中对 `pile.deck` 打乱翻转率为 **0.00%**，在战斗中对 `pile.draw`/`discard`、整个 `player` 行与 `combat` 行消融翻转率均 **≤ 0.34%**；且 `(卡牌, 目标)` 除 `target_preview` 伤害数外无条件交互。
2. **一刀切场景压缩引入低秩塌缩与额外 2 层 Transformer 开销**：实测原始每步 ~211 行中，80%+ 是当前场景无需关注的 60 个 `map_nodes` 与 ~100 行纯卡牌属性叶子（`parameters`、`upgrade_previews`），真正的游戏实体本身很精简（战斗去除地图与冗余永久 `deck` 后仅 ~29 个独立实体；可达地图仅 ~20 个节点；`deck` 仅 ~11 个分组）。现行 2 层 `compression_stacks` 不仅白跑 40–80 行的压缩前向与 EMA，还导致 2-token 牌堆槽位共线塌缩（`slot0 ↔ slot1` 余弦 `0.73–0.97`，有效秩 `4.0–6.5`），且非战斗下未折叠商店/奖励 `offer` 的叶子属性，反而使商店膨胀到 80 token。
3. **Critic 关系盲区与 8–10× 冗余计算**：[critic.py](../src/autospire/mlx_model/critic.py) 直接消费未过 `scene_encoder` 的原始 `raw` 行且完全不接收 `decision.relations`，战斗中无法分辨 `power`/`intent`/`parameter` 属于玩家还是哪个敌人；同时把 150–210 个原始行塞进 2 层 Transformer、把地图粗暴无拓扑均值池化，导致携带特权信息的 Critic 解释方差 1,267 轮后仍停在 `0.275`。
4. **差分（后继）预测存在范数天花板失配与 Moonlight Muon 40° 方向偏转**：[scene_encoder.py](../src/autospire/mlx_model/scene_encoder.py) 的 `_relate` 无缩放累加 `tanh` 导致非战斗 `player` 随遗物增多 `TargRMS` 飙升至 `2.51+`，而 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 的后继预测复用 `scene.final_norm`（RMSNorm 上限 `max(|γ|) = 1.68`），造成 **75.0%** 的差分 MSE 是物理不可达的范数误差，且 `difference_loss` 与层数正相关从未收敛；同时与策略共享最后 4 层 `I-L` 在 Moonlight Muon 下将 `I-L` 策略更新方向偏转约 **40°**（`cos(NS(p+d), NS(p)) = 0.767`）。
5. **基础数值与归一化细节缺陷**：`HistoryMinGRU` 为适配 log-space 扫描输出严格为正且未归一化，在 `historyWidth == width` 时 `readout = None` 直接拼入主干；`EntityRecipeEncoder` 默认 `embeddingNormalization: none`；`_fold`/`_relate` 使用线性无界 `position * relation_position`。

## 解决方案

废弃旧实验、旧检查点与场景压缩分支（不保留旧契约兼容或拒绝逻辑），将策略、Critic 与后继预测重构为统一、无压缩的 **v8 架构**（架构身份 `recipe-swiglu-rmsnorm-mingru-visible-scene-v8`）：

1. **按场景划分可见域 + 全场景统一叶子折叠（[model-017](../issues/model-017.md)）**：彻底移除 2 层压缩 Transformer、牌堆/地图摘要查询、`CompressionWork` 与 `target_piles`。全场景统一将纯叶子属性（`parameter`、`upgrade_preview`、`enchantment`、`affliction`、`card_effects`、战斗敌人 `intent` 及其他非操作数低信息量附属行）折叠进所属对象；按场景类型裁剪无关区块（战斗隐藏 `map_nodes` 与冗余永久 `deck`，地图选路保留全部可达 `map_nodes`，其余非战斗按可配置的 `noncombatMapDepth` 默认 `2` 跳保留短距离可达 `map_nodes` 与完整 `deck`），使全场景无压缩控制在约 **22–38 token**。
2. **归一化嵌入与双向归属绑定（[model-018](../issues/model-018.md)）**：默认开启实体嵌入 `RMSNorm`；重写 `SceneEncoder`，用有界位置编码、度归一化（`1 / sqrt(deg)`）折叠与双向边消息传递，以及同场景宿主局部槽位标记（`owner_tag`）绑定独立的 `power`/`orb`/`relic`/`potion` 与宿主归属；在地图选路时沿 `map_child` 执行多跳（2–3 跳）度归一化图消息传递，保留精确拓扑。
3. **主干输出上下文交互动作/多选头 + 归一化历史读出（[model-019](../issues/model-019.md)）**：移除 3-query 预主干加性点积头，在主干保留 1 个全局摘要槽 `scene_summary` 并将全部实体上下文输出 `H` 直连动作头。根动作按操作与各带角色 `H[operand]`（兼容 `target_preview`）聚合后与 `H[0]` 经 2 层非线性 MLP 出 logit；柯里化多选前缀改用 `H[candidate]`、专用 `min/max/count` 标量投影与上下文已选项 `H[picks]` 打分。`HistoryEncoder` 无论宽窄统一增加 `RMSNorm + Linear` 读出投影。
4. **独立 1 层薄后继预测头 + `H` 边界非对称 PCGrad 与相对范数截断（[model-020](../issues/model-020.md)）**：遵循 JEPA/BYOL 薄预测头原则，默认调度 `sceneLayers: "[A-L] | M"`（12 层共享场景理解主干 + 1 层独立薄后继块 `M`），配独立 `successor_norm` 与线性输出投影，彻底解耦 `scene.final_norm` 与策略末层，同时保留任意采样动作条件化与 rollout 能力；监督行自动过滤为当前场景可见行，对 EMA 目标逐行 `RMSNorm` 计算归一化 MSE。在主干出口 `H` 处使用 MLX 原生 `mx.vjp` 两阶段反传执行**非对称 PCGrad（剔除与策略对立的分量）+ 相对梯度范数上限截断**（`differenceGradCap: 0.2`，设为 `0` 时完全跳过后继前向与 EMA），独立头 `M` 自身满强度训练，并记录对齐余弦/冲突率/范数比指标。
5. **Critic 复用共享可见场景视图与关系编码（[model-021](../issues/model-021.md)）**：Critic 直接消费同一套可见域裁剪、叶子折叠与关系绑定后的 ~30–40 个场景 token（替代 150–210 个无关系原始行），在 `scene_encoder` 出口对 Critic 分支截断梯度以避免与策略在前端编码器上竞争，保持全部特权输入语义（其中指向被裁剪远端节点的 `unknown_rooms` 仅对被引用的 `?` 节点按需查表锚定），同时提升 Critic 速度与价值估计质量。
6. **批规划、默认配置、实机验收与 ADR 同步（[model-022](../issues/model-022.md)）**：清理批规划与内存估算中的压缩残留项，校准新架构内存估算与默认配置，完成全量回归、Metal 核检查、实机 `--debug-validation` 行为审计与 GPU 探针复核，并新增 ADR 替代 [ADR-0008](../docs/adr/0008-recipe-action-and-successor-passes.md) 中已废止的压缩与 3-query 读出条款。

## 调用场景

| 编号 | 调用场景 | 关联验收 |
| --- | --- | --- |
| S1 | 战斗、地图选路、奖励、选牌/事件与商店等不同场景构建 `SceneLayout` / `SceneEncoding` 时，按可见域规则裁剪无关区块并全场景统一折叠纯叶子属性，动作操作数与多选候选均保留为可见实体（`target_preview` 走动作分支）。 | A1 |
| S2 | 编码含多敌人 buff/意图、遗物/药水/充能球及可达地图图的场景时，`SceneEncoder` 输出范数不随度数发散，独立附属 token 携带明确宿主归属绑定，可达地图节点携带多跳下游拓扑，且不再包含任何压缩 Transformer 计算。 | A2 |
| S3 | 策略在战斗出牌（含 `(卡牌, 敌人, target_preview)` 交互）、非战斗选牌/商店、以及有序/无序/可取消/空提交的柯里化多选前缀上评分与采样时，直接消费 12 层主干输出 `H` 与归一化历史读出，且不存在绕过主干的 `entity_keys` 静态捷径。 | A3 |
| S4 | 训练执行动作条件化后继预测时，1 层独立薄预测头在任意采样动作上预测可见实体的归一化 EMA 后继目标；`H` 边界非对称 PCGrad 与相对范数上限截断防止负迁移且不污染 `scene.final_norm`；`differenceGradCap: 0` 时完全跳过后继与 EMA 开销。 | A4 |
| S5 | 特权 Critic 在战斗与非战斗步上执行价值估计与信用分配时，读取经过关系绑定的共享可见场景 token 与全部特权输入，不再接收 150–210 个无关系原始行。 | A5 |
| S6 | 维护者使用新默认配置执行批规划、端到端实机训练与 GPU 诊断探针时，行为审计通过、24 GiB Mac 内存水位安全、主干消融敏感度显著高于旧 3-query 架构，且非战斗 `player` 范数失配消失。 | A6 |

## 实现决策

- **架构身份与兼容策略**：将 [config.py](../src/autospire/config.py) 的 `RECIPE_MODEL_ARCHITECTURE` 升级为 `recipe-swiglu-rmsnorm-mingru-visible-scene-v8`。遵循仓库开发期主线契约与用户明确授权，**直接移除 `SceneCompressionConfig` / `compression` 字段、压缩模块与 `target_piles`，不保留旧检查点或旧配置兼容与专门拒绝分支**。
- **按场景可见域规则**（详见 [model-017](../issues/model-017.md)）：
  - **全场景统一折叠纯叶子属性**：`parameter`、`upgrade_preview`、`unupgraded_preview`、`transform_preview`、`enchantment`、`enchantment_preview`、`affliction`、`card_effects`、`intent`（以及 `held_card`/`hover_card` 等非操作数低信息量附属行）一律按度归一化折叠入其所属卡牌/敌人/实体，并从主干 token 中移除；战斗 `target_damage`/`preview_target`/`target_highlight` 保持仅用于动作分支。
  - **保留为独立主干 token 的游戏实体**：`context`、`player`、`boss`、`combat`、`hand`、`enemies`、`relics`、`potions`、`powers`、`orbs`、`rewards`/`offer`/`choices`/`prompt`/`alternatives` 及当前场景可见的牌堆与地图节点。
  - **场景裁剪**：
    - 战斗（含 `combat` 区块，无论是否嵌套 `combat_choice`）：隐藏 `map_nodes` 与永久 `deck`（保留 `hand`、`draw`、`discard`、`exhaust`；若极端卡牌效果的合法动作引用了某被裁剪行，按 `operands` 兜底保留该行）。
    - 地图选路（存在地图去向动作，即 `operands ∩ map_nodes` 非空）：保留从当前位置沿 `map_child` 可达的全部 `map_nodes`（若 `origin is None` 则从底层入度为 0 的起始节点出发），保留完整 `deck`。
    - 其他非战斗场景（奖励、选牌、商店、篝火、事件等）：保留完整 `deck`，并按 `ModelConfig.noncombatMapDepth`（可选整数 `≥ 0`，默认 `2`；`0` 表示完全隐藏）仅保留沿 `map_child` 距离 `≤ noncombatMapDepth` 跳的短距离可达 `map_nodes`（`origin is None` 时取底层入度为 0 节点起对应深度，不倾倒全图 60 个节点）。
- **归一化与归属绑定机制**（详见 [model-018](../issues/model-018.md)）：
  - 默认配置开启 `embeddingNormalization: rmsnorm`。
  - 位置调制改用有界编码 `pos / (1 + pos)`，彻底消除 `position * relation_position` 随序号线性发散。
  - `_fold` 与 `_relate` 聚合均按接收端入度做 `1 / sqrt(deg)` 归一；保留的实体间边（如 `owner ↔ power/orb/relic/potion`）执行双向归一化消息传递，并为同场景内每个拥有子实体的宿主分配局部 `owner_tag`（如正弦/查表槽位嵌入）同时加到宿主及其直接附属实体上，使任意自注意力头都能零歧义识别归属。
  - 地图选路场景下，在可见 `map_child` 边上执行 2–3 轮度归一化图消息传递（含从高深度往低深度的反向聚合），在进 12 层主干前将下游路径信息汇聚到各候选目的地节点。
- **上下文交互动作与多选头**（详见 [model-019](../issues/model-019.md)）：
  - 主干前部仅保留 **1 个**可学习全局摘要槽 `scene_summary`（取代 3 个 `scene_query`），确保即使无 `context` 区块的单测帧也有稳定全局向量 `H[0]`。
  - 根动作评分：对每个合法动作，将 `e_op` 与所有操作数 `phi_role(ctx(operand))` 聚合（可见实体取主干 `final_norm` 后的 `H[pos]`；动作专属 `target_preview` 取编码后的预览行向量并经角色投影），与全局 `H[0]` 拼接或融合后经 2 层 SwiGLU/GELU MLP 输出标量 logit。
  - 柯里化多选前缀：基于 `H[0]`、父动作向量、专用 `choice_min/max/count` 标量线性投影以及已选 `H[picks]`（有序时加位置编码）构造前缀上下文，与每个合法候选 `H[candidate]`（或 `submit`/`cancel` 控制向量）经同一类轻量交互 MLP 输出 logit。
  - `HistoryEncoder` 输出始终经 `RMSNorm + Linear` 投影到主干宽度（取消 `width == output_width` 时跳过投影的分支）。
- **独立 1 层薄后继预测头与 `H` 边界非对称 PCGrad 梯度平衡**（详见 [model-020](../issues/model-020.md)）：
  - 默认配置改为 `sceneLayers: "[A-L] | M"`（12 层主干 + 1 层独立薄块 `M`，`M` 不在 `A-L` 中），并新增独立 `successor_norm` 与 `successor_out: Linear(width, width)`，绝不复用策略的 `scene.final_norm`。
  - 监督输入拼在 `A-L` 残差输出之上（追加实际动作操作、带角色操作数与选中标记），仅监督在当前场景可见的原生连续/移除行（过滤 `row_position(row) >= 0`），移去 `target_piles`。
  - 目标由 EMA 编码器（`entities + scene_encoder`，无压缩 Transformer）生成后逐行做 `RMSNorm`（`removed` 符号同样单位 RMS 规范化），损失为预测与归一化目标之间的均方误差。
  - **主干出口 `H` 边界的非对称 PCGrad + 相对梯度范数上限截断**：使用 MLX 原生 `mx.vjp` 将 12 层主干反传与薄头反传在 `H` 处解耦——先分别计算动作头与 1 层薄后继头关于 `H` 的精确梯度 `g_pol` 与 `g_diff`（独立头 `M` 自身按原始 `L_diff` 满强度更新），若 `⟨g_diff, g_pol⟩ < 0` 则仅投影 `g_diff` 剔除对立分量，再按 `min(1, α * ||g_pol|| / (||g_diff^⊥|| + ε))` 截断上限（配置项 `differenceGradCap`，默认 `0.2`；当微批无策略信号 `||g_pol|| == 0` 时仅训练独立头 `M`、不向主干回传），最后将合成梯度 `g_H` 送入 12 层主干做唯一一次 `trunk_vjp`。当 `differenceGradCap == 0`（或 `differenceWeight == 0`）时完全跳过后继前向与 EMA。每轮记录 `diff_grad_cos`、`diff_grad_conflict_frac`、`diff_grad_raw_ratio` 与 `diff_grad_eff_ratio`。
- **Critic 共享可见场景编码**（详见 [model-021](../issues/model-021.md)）：
  - Critic 不再吃 150–210 行原始 `raw` 实体，而是共享与 Actor 同源的可见域布局、叶子折叠与关系绑定表征，并在 `scene_encoder` 出口对 Critic 分支做 `stop_gradient`（Critic 通过自身的独立投影、2 层 Transformer 与历史读出学习，避免与策略在 `scene_encoder` 上竞争）。
  - 特权 `unknown_rooms` 若引用了被短距离/战斗视野裁剪的远端地图节点，仅对被引用的 `?` 房间行按需查表锚定，不重新展开全图 60 个节点；`enemy_moves` 直接锚定可见 `enemies` 行。
- **ADR 同步**：在 [model-022](../issues/model-022.md) 落地后，新增 `docs/adr/0011-visible-scene-interactive-policy.md` 记录本次架构决策，并更新 [ADR-0008](../docs/adr/0008-recipe-action-and-successor-passes.md) 标明压缩与 3-query 读出条款已被替代。

## 测试与验收

验证入口沿用 [项目配置](../.gnosis/project.json) 的 `uv run --project . --locked python -m pytest -q tests/autospire`、[Metal 内核测试](../tests/kernels/)、`autospire train --debug-validation` 实机行为审计，以及基于新架构检查点的 GPU 探针核验：

- [ ] **A1 场景可见域与统一叶子折叠（S1）**：`test_scene_layout.py`、`test_config.py` 与 `test_recipe_choice_evidence.py` 全部通过；实机抽样验证战斗步不含 `map_nodes` 与永久 `deck`、商店/奖励 `offer` 叶子全折叠、地图选路仅含可达节点、非战斗仅含短距离 `≤ noncombatMapDepth` 跳地图节点，且所有合法操作数/候选均可定位（无压缩配置与 `target_piles` 残留）。[model-017](../issues/model-017.md)
- [ ] **A2 归一化关系编码与归属绑定（S2）**：`test_scene_encoder.py`、`test_recipe_embedding.py` 与 `test_segmented_embedding.py` 全部通过；单测验证 1 vs 20 个附属边下实体输出 RMS 保持稳定不发散、交换两个敌人的同名 `power` 归属边会产生可区分的编码输出、可达地图 2–3 跳图消息传递能区分不同下游分支，且所有压缩代码已删除。[model-018](../issues/model-018.md)
- [ ] **A3 上下文交互动作头与历史读出归一化（S3）**：`test_recipe_policy.py`、`test_actions.py`、`test_mlx_history_mingru.py` 与 `test_native_recipe_session.py` 全部通过；验证改变仅位于主干的非操作数实体（如 `player`、`combat`、`draw`）可直接改变动作与多选前缀分布；验证同一步内不同 `(source, target)` 组合支持非线性非加性评分（非单调秩分解）；验证 `HistoryEncoder` 输出经 `RMSNorm + Linear` 后无严格正偏置且在线/训练逐位对齐。[model-019](../issues/model-019.md)
- [ ] **A4 薄独立后继头与 `H` 边界非对称 PCGrad 梯度平衡（S4）**：`test_recipe_policy.py` 与 `test_rloo.py` 全部通过；验证 `sceneLayers: "[A-L] | M"` 下 `difference_loss` 对策略末层 `L` 与 `scene.final_norm` 权重梯度严格为零；验证 `H` 边界非对称 PCGrad 严格保证 `⟨g_diff_balanced, g_pol⟩ ≥ 0` 且 `||g_diff_balanced|| ≤ differenceGradCap * ||g_pol||`（无策略信号微批不向主干回传而独立头 `M` 正常更新）；验证可见行过滤与归一化 EMA 目标消除非战斗 `player` 范数失配；验证 `differenceGradCap: 0`（或 `differenceWeight: 0`）完全跳过后继与 EMA 计算。[model-020](../issues/model-020.md)
- [ ] **A5 Critic 共享可见场景视图（S5）**：`test_recipe_critic.py`、`test_critic_credit.py` 与 `test_critic_replay.py` 全部通过；验证 Critic 交换两个敌人的 `power` 归属边后价值输出发生变化（修复关系盲区）、战斗步 Critic 输入 token 数降至与 Actor 同量级（~30–45 + 特权槽），在 `scene_encoder` 出口截断梯度，且包含远端 `unknown_rooms` 锚定时不越界、语义完整。[model-021](../issues/model-021.md)
- [ ] **A6 集成回归、实机行为审计、性能水位与文档同步（S6）**：全量 `tests/autospire` 与 `tests/kernels` 通过；新配置跑通实机 `--debug-validation` 行为审计（在线与训练重算 logP 误差在容差 `0.005` 内）；24 GiB Mac 上实测 64 局更新吞吐、批规划内存估算与进程峰值内存留有安全余量；完成短期试训 GPU 诊断复核（主干消融敏感度、Moonlight Muon 末层保真度与分区 MSE 占比），并同步配置、README/引擎文档与新 ADR。[model-022](../issues/model-022.md)

## 范围之外

- 旧 `v7` 检查点、旧 `.local/runs/train/rloo-all-characters-23M-16x4` 数据迁移或兼容性拒绝分支（明确废弃）。
- 修改 C# 原生游戏引擎观察协议或重编原生 DLL。
- 引入新的自注意力 Metal 内核（如在 FlashAttention 内直接写图注意力偏置）——本次优先用前置多跳度归一化图消息传递 + 宿主局部槽位标记，保持现有 Metal 打包注意力核零改动。
- 调整 RLOO 课程晋级规则或 Moonlight Muon 优化器算法本身。

## 补充说明

本规格与配套 6 张工单（[model-017](../issues/model-017.md)–[model-022](../issues/model-022.md)）已获用户全部确认并授权直接发布与实施，所有默认值均已定稿：

1. `noncombatMapDepth` 为 `ModelConfig` 可选整数（`≥ 0`，默认 `2`）。
2. 战斗敌人 `intent` 与其他非操作数低信息量叶子属性一并按度归一化折入所属实体（实施中若发现其他同特征低信息附属行可一并归入折叠）。
3. 后继辅助目标采用 1 层独立薄块 `M` + 主干出口 `H` 边界的非对称 PCGrad 与相对梯度范数上限截断（默认 `differenceGradCap: 0.2`），Critic 侧在 `scene_encoder` 出口截断梯度。
