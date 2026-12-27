---
id: task-043
title: 补齐 Rust 公开动作后果特征、4类场景路由与特权裁剪
status: todo
category: enhancement
triage: ready-for-agent
depends_on: []
parent: architecture-and-training-v3
---

# 补齐 Rust 公开动作后果特征、4类场景路由与特权裁剪

关联规格：[architecture-and-training-v3.md](../specs/architecture-and-training-v3.md)（US-2）。

## 目标与上下文

V2 仅提供卡牌动态数值，未在 Rust 引擎中预计算候选动作的确定性立即后果，也未透出 4 分类场景 ID 或 A10 双 Boss 4 元结果；同时特权 `hidden_map` 注入全图未公开节点开销偏高。本工单在 Rust 原生层与 Python 帧/配方解析层补齐全部确定性特征与特权字段，保持零隐藏信息泄露与实机 Bridge 缺省退化安全。

## 修改范围

- `vendor/spire-sim/spire_native/src/training/`（`frame.rs`, `rows.rs`, `schema.rs`, `session.rs`, `rollout.rs`）
- `vendor/spire-sim/spire_native/src/sim/campaign/critic.rs`、`vendor/spire-sim/spire_native/src/py_ext.rs`
- `src/autospire/engine/native_frame.py`、`src/autospire/representation/recipe_steps.py`、`src/autospire/representation/packing.py`、`src/autospire/critic_inputs.py`、`src/autospire/training/online_outcomes.py`（仅 outcome 4 元字段透传接口）
- 对应 Rust 单测与 Python 单测（`tests/autospire/test_native_frame.py`, `tests/autospire/test_native_critic_contract.py` 等）

## 验收条件

- [ ] 每步决策帧透出确定性 4 分类 `scene_kind`（`0=combat` 含战内选牌、`1=card_select` 局外选牌/抓牌/删升/水晶球、`2=map`、`3=meta` 商店/篝火/事件/非选牌确认），并在 Python `PreparedRecipeDecision` / `RecipeStep` 可读取；缺失时按 `in_combat` 安全推断（供实机 Bridge 兼容）。
- [ ] 对 `PLAY_CARD` 候选通过 `ActionRoutes` 标量操作数注入公开确定性后果预览：`actual_damage_to_target`、`actual_hp_loss_to_target`、`kills_target`、`total_aoe_hp_loss`、`kills_count`、`gained_block`、`net_energy_delta`、`cards_drawn`、`player_hp_delta`（基于当前公开状态只读计算，不触发隐藏随机流）。
- [ ] 对 `END_TURN` 候选注入公开承伤预览：`incoming_total_damage`、`incoming_unblocked_hp_loss`、`hp_after_end_turn`、`lethal_if_end_turn`。
- [ ] 非战斗帧注入局外宏观摘要数值：牌库总张数、攻/技/能/诅咒状态张数、牌库均费，以及距当前幕 Boss 剩余层数与前方可达精英/篝火/商店数。
- [ ] 特权 Critic：`hidden_map` 裁剪为当前幕剩余可达未公开节点；抽牌序行增加是否下回合必抽标记；问号房事件预览保留真实房间类型并附带事件定义 ID（如有）；Rust rollout 终局透出 4 元 Boss 通关状态 `(cleared_act1, cleared_act2, cleared_act3_first_boss, victory)`。
- [ ] 新增覆盖精确伤害/斩杀/结束回合致死、4 类场景分类、本幕裁剪 `hidden_map` 与非泄露断言的 Rust + Python 回归测试并全部通过。

## 验证入口

- `python3 vendor/spire-sim/tools/build_campaign.py --offline && python3 vendor/spire-sim/tools/build_campaign.py --test --offline`
- `PYTHONPATH=. uv run pytest -q tests/autospire/test_native_frame.py tests/autospire/test_native_critic_contract.py tests/autospire/test_native_scene.py tests/autospire/test_native_routes.py`
