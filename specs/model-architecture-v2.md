# 模型架构 v2 规格（冷池条件化、Critic 特权展开与后继头退火短路）

状态：已发布（Ready for Implementation）

## 问题陈述

基于 `g4-l16-d384-48x4-4096-20261223` 历史数据与源码审查，现行模型架构存在四个明确瓶颈：
1. **战斗冷池静态无条件压缩**：`SceneEncoder._pool_cold_piles` 的 `cold_pool_queries` 与当前手牌/敌人意图无关，无法按当前局面动态检索抽/弃牌堆。
2. **非选路战外视野过窄**：`noncombatMapDepth = 2` 限制了商店/营火/选牌/事件时的路线前瞻视野。
3. **4 层 Critic 特权输入过度挤压且缺少隐藏地图节点**：`pack_critic_batch` 与 `CriticHead` 将每类特权记录 mean-pool 为 1 个 token，且 `room_hidden_batch` 仅传 `?` 房而未传剩余隐藏 `map_node`；同时 Critic 读出头仍使用 51 桶 HL-Gauss + 辅助头。
4. **`difference_head` 后期成为正交噪声并拖慢 `sys/update_s`**：R1–64 冷启动有正收益，R512+ 变为高维正交白噪声，且当前无法在退火归零后彻底短路 Q 层与 EMA 编码器计算。

## 解决方案

在保持 `L16-D384` + 后 8 层 MoE + 变长打包 Attention + `ActionHead` + `logitSoftcap = 15.0` 不变的前提下：
1. 为战斗冷池增加基于热区实体均值汇聚的零初始化条件投影 `cold_pool_ctx`，保持固定 4 槽/堆与 CUDA Graph 静态桶形状不变；将 `noncombatMapDepth` 默认值与配置提升至 `5`。
2. 取消 4 层 Critic 特权记录的 1-token mean-pool，逐项展开为独立 token，并将剩余隐藏 `map_node` 经独立 batch 送入 4 层 Critic（不膨胀 16 层主干）；将 `CriticHead.readout` 精简为 3 个条件分幕 Boss logits `[N, 3]`，移除 HL-Gauss 与旧辅助头。
3. 为 `difference_head` 增加冷启动 + 线性退火调度（R0–512 保持 `1.0`，R512–1536 线性退火至 `0.0`），归零后彻底短路 teacher 编码、Q 层前向/反向、PCGrad 与 EMA 更新。

## 调用场景

1. **在线采样（Actor / CUDA Graph）**：`SceneEncoder` 在静态桶模式下以固定形状计算热区均值并条件化冷池 Query，初始化时与无条件冷池严格等价。
2. **训练前向与反向（Learner）**：4 层 Critic 接收展开后的特权 token 与隐藏地图节点，输出 `[N, 3]` 条件分幕 Boss logits；当 `effective_difference_weight == 0.0` 时，完全跳过后继头与 EMA 教师计算。

## 实现决策

- **冷池条件化 Query（`task-010`）**：
  - `CompiledGraph` 记录可见热区行 `hot_rows: Vec<i32>`；`pack_dynamic_scene` 与 `pack_static_scene_into` 为含冷池的决策分配紧凑编号 `c_dec in 0..num_cold_decs`（静态桶 sink 为 `cold_group_cap`，`dec_slots = cold_group_cap + 1`），输出 `cold_dec_ids`、`hot_dec_ids` 与 `hot_weights`（热区行 `1/hot_count`，其余 `0.0`）。
  - `SceneEncoder` 新增零初始化 `self.cold_pool_ctx = FrozenLinear(width, width, bias=False)` 并纳入 `self.projections`；`q_in = base_q + select_rows(policy_linear(cold_pool_ctx, hot_summary), cold_dec_ids)[:, None, :]`，同时用于 `cold_pool_q` 与 `cold_pool_norm` 残差。
  - `DEFAULT_NONCOMBAT_MAP_DEPTH = 5`，`configs/models/scene-l16-d384-a100.yaml` 设为 `noncombatMapDepth: 5`。
- **4 层 Critic 特权展开 + 隐藏地图节点 + 3 头读出（`task-011`）**：
  - 新增 `CriticTokenKind.HIDDEN_MAP_NODE = 5`。`plan_critic_anchors_native` 扫描全部决策的 `map_nodes` 区块，将未进入 16 层主干且不在 `unknown_rooms` 中的隐藏地图节点作为 `hidden_map_nodes` 返回。
  - `pack_critic_batch` 与 `CriticHead._readout_context` 移除 `owners/counts/index_add_` mean-pool，每条特权记录与每个隐藏地图节点各占 1 个独立 slot；更新 `CriticInputs.planning.extra_tokens` 为 `2 + sum(counts)`。
  - `CriticHead.readout = nn.Linear(output_width, 3)`（权重 `* 0.01`，偏置 `0`）；删除 `hl_gauss_*`、`CriticConfig.bins`、`CriticConfig.hl_gauss_sigma_ratio`、`aux_sink`、`victory_sink`。
- **`difference_head` 退火与短路（`task-012`）**：
  - 在 `successor.py` 提供 `effective_difference_weight(round_index, base_weight, anneal_start, anneal_end)`；归零时 `options.difference_enabled == False`，跳过 `auxiliary` 轨迹、teacher 目标、`SuccessorHead`、`_PCGradSplit`、EMA 更新，且 `_validate_and_publish` 不对已退役的 `successor_head.*`/`removed` 补零梯度。

## 测试与验收

验证入口：`build_campaign.py --test`、`ruff check`、`ty check`、`pytest -q tests/autospire/test_scene_encoder.py tests/autospire/test_recipe_actor.py tests/autospire/test_recipe_critic.py tests/autospire/test_successor_anneal.py tests/autospire/test_model_preview.py tests/autospire/test_bf16_projections.py`。

- [ ] **MA-1**：`cold_pool_ctx` 零初始化时与原无条件冷池输出逐元素一致；非零权重下 `pack_dynamic_scene`、`pack_static_scene_into` 与 Python 回退三路径输出等价且梯度正常回传至 `cold_pool_ctx.weight`。
- [ ] **MA-2**：`DEFAULT_NONCOMBAT_MAP_DEPTH == 5` 且 `scene-l16-d384-a100.yaml` 已同步。
- [ ] **MA-3**：4 层 Critic 对 `draw_order`、遭遇、敌招、`unknown_rooms` 与 `HIDDEN_MAP_NODE` 均按逐条独立 token 编码，`CriticHead` 输出形状为 `[N, 3]`，所有 HL-Gauss 死代码已移除。
- [ ] **MA-4**：`effective_difference_weight` 在冷启动区间保持原值、退火区间线性递减、终点后归零，归零时完全跳过 Q 层与 EMA 教师计算。

## 范围之外

- 不改动 `L16-D384` 主干层数/宽度、后 8 层 MoE 结构、`ActionHead` 或 `logitSoftcap`。

## 补充说明

实施就绪；对应工单：`issues/task-010.md`、`issues/task-011.md`、`issues/task-012.md`。
