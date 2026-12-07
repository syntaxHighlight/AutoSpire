---
id: model-019
title: 替换为基于主干输出的非线性交互动作/多选头并归一化历史读出
status: done
category: enhancement
triage: ready-for-agent
depends_on: [model-018]
parent: null
---

已发布 · 已授权实施 · 2026-12-07

改造 [recipe_policy.py](../src/autospire/mlx_model/recipe_policy.py) 与 [history.py](../src/autospire/mlx_model/history.py)，彻底移除导致 12 层主干被绕过、跨帧余弦达 `0.9239` 的 3-query 预主干加性点积头，改为直接消费主干上下文实体表征 `H` 的 2 层非线性交互打分头，并修复 `HistoryMinGRU` 严格正值隐状态直接拼入主干的分布失配。[规格 A3](../specs/visible-scene-interactive-policy-20261207.md#测试与验收)

### 交付范围与约束

- 主干全局槽精简：将 `scene_query` 从 `(3, width)` 缩为 `(1, width)` 的单一全局摘要槽 `scene_summary`（位于每帧位置 0，供无 `context` 区块的单测与动作全局融合使用），`_entity_offset` 调整为 `1 + history.slots`。
- 根动作非线性交互打分头：
  - 主干全部可见实体输出均经过 `self.scene.final_norm` 得到上下文实体矩阵 `H`。
  - 对每个合法根动作，将操作嵌入 `e_op` 与全部操作数的带角色投影聚合（可见实体操作数取 `H[scene.row_position(row)]`，动作专属 `target_preview` 取编码后的预览行向量并经角色投影，标量/类别/位置保持对应投影），与全局摘要 `H[0]` 融合后通过 2 层 SwiGLU/GELU MLP 输出标量 logit。
  - 在线推理与训练批评分共用同一向量化打包实现，保持冻结权重缓存与低同步开销。
- 柯里化多选前缀头重写（`_choice_context` / `_prefix_log_probs`）：
  - 候选直接读取上下文 `H[candidate]`（不再读取预主干 `entity_keys`）；
  - 为 `choice.minimum`、`choice.maximum` 与 `len(picks)` 提供专用标量投影，不再复用无关的 `position_weight` / `scalar_weight`；
  - 将 `H[0]`、父动作向量、约束标量投影与已选项 `H[picks]`（有序时叠加位置编码）融合为前缀上下文，与合法候选 `H[candidate]` 及 `submit`/`cancel` 控制向量经非线性交互头出 logit。
- 历史读出归一化：修改 [history.py](../src/autospire/mlx_model/history.py)，使 `HistoryEncoder` 在 `width == output_width` 时同样保留 `RMSNorm + Linear` 读出投影（在线 `CausalCache.latest` 与训练 `read_packed` 路径严格一致）。

### 验收条件

- [x] `test_recipe_policy.py`、`test_actions.py`、`test_mlx_history_mingru.py` 与 `test_native_recipe_session.py` 更新并通过，覆盖根动作、有序/无序/可取消/空提交多选前缀及在线/训练 logP 一致性。
- [x] 单测验证：保持操作数不变、仅改变主干内非操作数实体或扰动主干输出时，根动作与多选前缀分布产生明确变化；2 层 SwiGLU 交互头具备跨 `(source, target)` 非加性打分能力；实机帧反转主干实体输出翻转率达 `62.5%`（v7 为 `1.74%`）。
- [x] 单测验证：`HistoryEncoder` 在 `historyWidth == width` 时无条件经过 `RMSNorm + Linear` 投影，在线递推与训练全前缀扫描输出与 VJP 一致。
