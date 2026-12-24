---
id: task-001
title: 修复 Rust 模拟器本地补丁、选牌/预览准确性与 v115 机制表
status: todo
depends_on: []
category: bug
spec: specs/v1-post-review-remediation.md
---

## 目标

修复 `vendor/spire-sim/campaign/patches/`、`vendor/spire-sim/spire_native/src/sim/` 与 `data/static/v115-mechanisms.json` 中已确认的模拟器崩溃、错版规则、预览偏差与机制缺失（对应 `SC-3b`, `SC-4`, `SC-5`, `SC-6`, `SC-7`, `SC-8`, `SC-16`）。

## 独占文件边界

- `vendor/spire-sim/campaign/patches/**`
- `vendor/spire-sim/spire_native/src/sim/**`
- `data/static/v115-mechanisms.json`

## 验收条件

- [ ] `crystal_sphere.rs.patch` 保留 `card_rarity` 消除 `offer_rewards` panic，并在 `InteractiveSphere::click` 透传 reroll。
- [ ] `uncommon.rs.patch` 在 `V0_114_0+` 保留 `Pantograph` `relic_counters`（`Active` 状态）并在 `pantograph_before_combat` 记录 flash。
- [ ] `misc.rs.patch` 修复 `anguish_damage` v0.115.0 升级伤害；`action_inputs.rs` 移除 `(live.base / 7) * 8` 绕过、传 `live.dealer` 给 `modify_hp_lost` 并修复 `Mimic` 格挡预览。
- [ ] `fool.rs.patch` 修复 `Florescence` 单牌变化生成 v0.115.0 `TheShot`；`Splash` 单人攻击池纳入愚者并移除 `Scare`；`cards.rs.patch` 抽牌堆变换同步更新 `public_draw.ordered`。
- [ ] `selection.rs` 支持 `DualWield` (`CloneChosenCardNextTurn`)；`memory_public.rs` 修正 `act1_variant` (`act_index == 1`)；`actors_public.rs` 测试路径补齐 `ENNUI`；`public_cards.rs` 暴露 `ShowOff`/`Dowsing` `VarKey::Generic`；`public_items.rs::offered()` 附加遗物 `stats`。
- [ ] `data/static/v115-mechanisms.json` 补齐 `QUIVER`/`RECALL`/`THE_SMITH`/`DISLIKE_YOU`/`KI_VERSE`/`forge`、更新元数据至 `v0.115.0`、省略 `Calculated*` 静态 `0/0` `parameter`。

## 验证入口

- `python3 vendor/spire-sim/tools/build_campaign.py --test`
