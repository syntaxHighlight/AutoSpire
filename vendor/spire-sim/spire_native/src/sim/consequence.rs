//! Deterministic read-only combat consequence calculators for `PLAY_CARD` and `END_TURN`.
//!
//! Strictly zero-RNG: predicts exact damage/block/energy/draw/self-HP deltas for V8
//! ActionHead dense scalar features, returning `None` for any uncertain outcome.

use crate::sim::public_cards::TypedCombatCard;
use crate::sim::MAX_HAND_SIZE;
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlayCardConsequence {
    pub actual_damage_to_target: i32,
    pub actual_hp_loss_to_target: i32,
    pub kills_target: i32,
    pub total_aoe_hp_loss: i32,
    pub kills_count: i32,
    pub gained_block: i32,
    pub net_energy_delta: Option<i32>,
    pub cards_drawn: Option<i32>,
    pub player_hp_delta: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndTurnConsequence {
    pub incoming_total_damage: i32,
    pub incoming_unblocked_hp_loss: Option<i32>,
    pub hp_after_end_turn: Option<i32>,
    pub lethal_if_end_turn: Option<i32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CandidateConsequence {
    #[default]
    None,
    PlayCard(PlayCardConsequence),
    EndTurn(EndTurnConsequence),
}

fn card_stat_i32(card_id_str: &str, upgraded: bool, stat: &str) -> Option<i32> {
    let forms = crate::sim::catalogs().cards.get(card_id_str)?;
    let form = forms.get(usize::from(upgraded)).or_else(|| forms.first())?;
    form.face
        .get("stats")
        .and_then(Value::as_object)
        .and_then(|s| s.get(stat))
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
}

fn card_has_block_stat(card_id_str: &str, upgraded: bool) -> bool {
    let Some(forms) = crate::sim::catalogs().cards.get(card_id_str) else {
        return false;
    };
    let Some(form) = forms.get(usize::from(upgraded)).or_else(|| forms.first()) else {
        return false;
    };
    form.face
        .get("stats")
        .and_then(Value::as_object)
        .is_some_and(|s| s.contains_key("Block") || s.contains_key("CalculatedBlock"))
}

fn eval_enemy_hit(enemy: &sts2_core::Creature, dmg_per_hit: i32, hits: i32) -> (i32, i32, bool) {
    let total_dmg = dmg_per_hit.max(0).saturating_mul(hits.max(0));
    let unblocked = (total_dmg - enemy.block.max(0)).max(0);
    let hp_loss = if enemy.is_beaten_sentinel() {
        unblocked
    } else {
        unblocked.min(enemy.current_hp.max(0))
    };
    let kills =
        !enemy.is_beaten_sentinel() && enemy.current_hp > 0 && unblocked >= enemy.current_hp;
    (total_dmg, hp_loss, kills)
}

fn public_wuppy_hp(combat: &sts2_core::CombatState) -> i32 {
    combat
        .creatures
        .iter()
        .find(|c| {
            c.species == Some(sts2_core::MonsterKind::Wuppy)
                && c.current_hp > 0
                && c.powers.iter().any(|u| {
                    combat
                        .powers
                        .get_by_id(u.0)
                        .is_some_and(|p| p.kind == sts2_core::PowerKind::WuppysLoyalty)
                })
        })
        .map_or(0, |c| c.current_hp.max(0))
}

fn public_osty_die_for_you_hp(combat: &sts2_core::CombatState) -> i32 {
    let Some(pet_uid) = combat.player.pet_uid else {
        return 0;
    };
    let Some(osty) = combat.creatures.iter().find(|c| c.id == pet_uid.0) else {
        return 0;
    };
    if osty.current_hp <= 0 {
        return 0;
    }
    let has_die_for_you = osty.powers.iter().any(|u| {
        combat
            .powers
            .get_by_id(u.0)
            .is_some_and(|p| p.kind == sts2_core::PowerKind::DieForYou)
    });
    if has_die_for_you {
        osty.current_hp.max(0)
    } else {
        0
    }
}

fn preview_player_hp_loss_from_enemy_hit(
    combat: &sts2_core::CombatState,
    dealer: sts2_core::CreatureUid,
    damage: i32,
    rem_wuppy_hp: &mut i32,
    rem_block: &mut i32,
    rem_osty_hp: &mut i32,
    rem_buffer: &mut i32,
) -> i32 {
    use sts2_core::hooks::{CreatureRef, HpLostCtx, ValueProps};

    let props = ValueProps::MOVE;
    let dmg = damage.max(0);
    // 1. Wuppy pre-block redirect (CreatureCmd.cs:313-324).
    let wuppy_loss = dmg.min(*rem_wuppy_hp);
    *rem_wuppy_hp -= wuppy_loss;
    let after_wuppy = dmg - wuppy_loss;

    // 2. Player block absorption.
    let absorbed = after_wuppy.min(*rem_block);
    *rem_block -= absorbed;
    let unblocked = after_wuppy - absorbed;
    if unblocked <= 0 {
        return 0;
    }

    // 3. Pre-Osty power modifiers (Intangible / Slippery / HardToKill).
    let hp_ctx = HpLostCtx {
        target: CreatureRef::Player,
        dealer: CreatureRef::Enemy(dealer),
        props,
    };
    let mut hp_loss = sts2_core::hooks::modify_hp_lost_pre_osty(combat, unblocked, &hp_ctx).max(0);

    // 4. Osty DieForYou redirect (direct HP loss to living Osty; overkill returns to player).
    if hp_loss > 0 && *rem_osty_hp > 0 {
        let osty_loss = hp_loss.min(*rem_osty_hp);
        *rem_osty_hp -= osty_loss;
        hp_loss -= osty_loss;
    }

    // 5. AfterOsty relic reducers (e.g. TungstenRod -1).
    if hp_loss > 0 {
        if let Some(player_uid) = combat.player.creature_uid {
            let relic_ctx = sts2_core::relic_effects::ModifyHpLostCtx {
                target: player_uid,
                dealer: Some(dealer),
                props,
            };
            hp_loss =
                sts2_core::relic_effects::dispatch_modify_hp_lost(combat, &relic_ctx, hp_loss)
                    .max(0);
        }
    }

    // 6. Buffer absorbs remaining positive player HP loss.
    if hp_loss > 0 && *rem_buffer > 0 {
        *rem_buffer -= 1;
        hp_loss = 0;
    }

    hp_loss
}

fn preview_player_self_hp_loss(
    combat: &sts2_core::CombatState,
    card_id: sts2_core::cards::CardId,
    raw_loss: i32,
) -> i32 {
    use sts2_core::hooks::{CreatureRef, HpLostCtx, ValueProps};

    if raw_loss <= 0 {
        return 0;
    }
    let props = ValueProps(ValueProps::UNBLOCKABLE.0 | ValueProps::UNPOWERED.0);
    let hp_ctx = HpLostCtx {
        target: CreatureRef::Player,
        dealer: CreatureRef::Player,
        props,
    };
    let mut hp_loss = sts2_core::hooks::modify_hp_lost_pre_osty(combat, raw_loss, &hp_ctx).max(0);
    if hp_loss > 0 {
        if let Some(player_uid) = combat.player.creature_uid {
            let relic_ctx = sts2_core::relic_effects::ModifyHpLostCtx {
                target: player_uid,
                dealer: Some(player_uid),
                props,
            };
            hp_loss =
                sts2_core::relic_effects::dispatch_modify_hp_lost(combat, &relic_ctx, hp_loss)
                    .max(0);
        }
    }
    let buffer_applies = combat.game_version < sts2_core::GameVersion::V0_113_0
        || card_id != sts2_core::cards::CardId::BrightestFlame;
    if hp_loss > 0
        && buffer_applies
        && combat.player_power_amount(sts2_core::PowerKind::Buffer) > 0
    {
        hp_loss = 0;
    }
    hp_loss.min(combat.player.current_hp.max(0))
}

fn end_turn_outcome_is_uncertain(
    combat: &sts2_core::CombatState,
    attackers: &[(sts2_core::CreatureUid, i32, i32)],
) -> bool {
    use sts2_core::{orbs::Orb, PowerKind, RelicKind};

    // Hand cards with end-of-turn effects (Burn, Beckon, Regret, etc.) mutate HP/block/state.
    if combat.player.hand.iter().any(|&uid| {
        sts2_core::card_by_uid(&combat.cards, uid)
            .is_some_and(|c| sts2_core::combat_loop::has_turn_end_in_hand_effect(c.card_id))
    }) {
        return true;
    }

    // Regen or BeatingRemnant per-turn cap interact across end-of-turn / multi-hit boundaries.
    if combat.player_power_amount(PowerKind::Regen) > 0
        || combat.relics.owns(RelicKind::BeatingRemnant)
    {
        return true;
    }

    if attackers.is_empty() {
        return false;
    }

    // Reflective powers can kill an attacker mid-sequence before remaining hits resolve.
    if combat.player_power_amount(PowerKind::Thorns) > 0
        || combat.player_power_amount(PowerKind::FlameBarrier) > 0
    {
        return true;
    }

    // Lightning/Dark/Glass orb passives fire at end of player turn before enemies attack.
    // Lightning chooses a random target; only mark uncertain if passive damage could down an enemy.
    // GoldPlatedCables fires the front (slot 0) orb passive an extra time.
    let focus = combat.player_power_amount(PowerKind::Focus);
    let cables = combat.relics.owns(RelicKind::GoldPlatedCables);
    let mut max_end_turn_orb_dmg = 0i32;
    let mut has_glass = false;
    for (idx, orb) in combat.player.orbs.slots.iter().enumerate() {
        let triggers = if cables && idx == 0 { 2 } else { 1 };
        match orb {
            Orb::Lightning => {
                max_end_turn_orb_dmg = max_end_turn_orb_dmg
                    .saturating_add((3 + focus).max(0).saturating_mul(triggers));
            }
            Orb::Glass { .. } => {
                has_glass = true;
            }
            _ => {}
        }
    }
    if has_glass {
        return true;
    }

    for &(uid, _, _) in attackers {
        let Some(enemy) = combat.creatures.iter().find(|e| e.id == uid.0) else {
            continue;
        };
        let enemy_has_dot = enemy.powers.iter().any(|pu| {
            combat.powers.get_by_id(pu.0).is_some_and(|p| {
                p.amount > 0 && matches!(p.kind, PowerKind::Poison | PowerKind::Doom)
            })
        });
        if enemy_has_dot {
            return true;
        }
        if max_end_turn_orb_dmg > 0
            && max_end_turn_orb_dmg >= enemy.current_hp.saturating_add(enemy.block.max(0))
        {
            return true;
        }
    }

    false
}

pub(crate) fn compute_end_turn_consequence(combat: &sts2_core::CombatState) -> EndTurnConsequence {
    use sts2_core::{orbs::Orb, PowerKind, RelicKind};

    let mut incoming_total_damage = 0i32;
    let mut attackers: Vec<(sts2_core::CreatureUid, i32, i32)> = Vec::new();
    for uid in combat.active_enemy_uids() {
        let Some(enemy) = combat.creatures.iter().find(|e| e.id == uid.0) else {
            continue;
        };
        if enemy.current_hp <= 0 {
            continue;
        }
        let Some((per_hit, hits)) = sts2_core::combat_loop::effective_intent_of(combat, enemy)
        else {
            continue;
        };
        let dmg = per_hit.max(0);
        let hit_count = i32::from(hits);
        incoming_total_damage =
            incoming_total_damage.saturating_add(dmg.saturating_mul(hit_count));
        if dmg > 0 && hit_count > 0 {
            attackers.push((uid, dmg, hit_count));
        }
    }

    if end_turn_outcome_is_uncertain(combat, &attackers) {
        return EndTurnConsequence {
            incoming_total_damage,
            incoming_unblocked_hp_loss: None,
            hp_after_end_turn: None,
            lethal_if_end_turn: None,
        };
    }

    let initial_block_zero = combat.player.block == 0;
    let mut rem_block = combat.player.block.max(0);
    // Deterministic end-of-player-turn block gains before enemy attacks.
    // Orichalcum / FakeOrichalcum arm on the turn-end-start block==0 snapshot BEFORE other grants.
    let focus = combat.player_power_amount(PowerKind::Focus);
    let cables = combat.relics.owns(RelicKind::GoldPlatedCables);
    let frost_passive = (2 + focus).max(0);
    for (idx, orb) in combat.player.orbs.slots.iter().enumerate() {
        if matches!(orb, Orb::Frost) {
            let triggers = if cables && idx == 0 { 2 } else { 1 };
            rem_block = rem_block.saturating_add(frost_passive.saturating_mul(triggers));
        }
    }
    let metallicize = combat.player_power_amount(PowerKind::Metallicize).max(0);
    let plating = combat.player_power_amount(PowerKind::Plating).max(0);
    rem_block = rem_block.saturating_add(metallicize).saturating_add(plating);
    if initial_block_zero {
        if combat.relics.owns(RelicKind::Orichalcum) {
            rem_block = rem_block.saturating_add(6);
        }
        if combat.relics.owns(RelicKind::FakeOrichalcum) {
            rem_block = rem_block.saturating_add(3);
        }
    }

    let mut rem_wuppy_hp = public_wuppy_hp(combat);
    let mut rem_osty_hp = public_osty_die_for_you_hp(combat);
    let mut rem_buffer = combat.player_power_amount(PowerKind::Buffer).max(0);
    let mut incoming_unblocked_hp_loss = 0i32;

    for &(uid, dmg, hit_count) in &attackers {
        for _ in 0..hit_count {
            let loss = preview_player_hp_loss_from_enemy_hit(
                combat,
                uid,
                dmg,
                &mut rem_wuppy_hp,
                &mut rem_block,
                &mut rem_osty_hp,
                &mut rem_buffer,
            );
            incoming_unblocked_hp_loss = incoming_unblocked_hp_loss.saturating_add(loss);
        }
    }

    let player_hp = combat.player.current_hp.max(0);
    let hp_after_end_turn = (player_hp - incoming_unblocked_hp_loss).max(0);
    let lethal_if_end_turn = i32::from(player_hp == 0 || incoming_unblocked_hp_loss >= player_hp);
    EndTurnConsequence {
        incoming_total_damage,
        incoming_unblocked_hp_loss: Some(incoming_unblocked_hp_loss),
        hp_after_end_turn: Some(hp_after_end_turn),
        lethal_if_end_turn: Some(lethal_if_end_turn),
    }
}

fn public_draw_is_blocked(combat: &sts2_core::CombatState) -> bool {
    combat.player_power_amount(sts2_core::PowerKind::NoDraw) > 0
        || (combat.side == sts2_core::Side::Player
            && combat.relics.owns(sts2_core::RelicKind::Fiddle))
}

fn public_draw_has_uncertain_riders(combat: &sts2_core::CombatState, requested: i32) -> bool {
    use sts2_core::PowerKind;

    if requested <= 0 {
        return false;
    }
    if combat.player_power_amount(PowerKind::Hellraiser) > 0
        || combat.player_power_amount(PowerKind::Pagestorm) > 0
        || combat.player_power_amount(PowerKind::Iteration) > 0
        || combat.player_power_amount(PowerKind::Speedster) > 0
        || (combat.game_version >= sts2_core::GameVersion::V0_111_0
            && combat.powers.present_kinds().contains(PowerKind::Cacophony))
    {
        return true;
    }
    let needs_reshuffle =
        (requested as usize) > combat.player.draw.len() && !combat.player.discard.is_empty();
    needs_reshuffle && combat.player_power_amount(PowerKind::Stratagem) > 0
}

// ============================================================================
// PlayCardConsequence sub-calculators: Damage / Block / Energy / Draw / HP
// ============================================================================

/// 1. Deterministic attack damage, HP loss, and kills (strictly read-only, zero RNG).
#[allow(clippy::too_many_arguments)]
fn compute_card_damage_consequence(
    combat: &sts2_core::CombatState,
    card: &sts2_core::Card,
    pile_card: &TypedCombatCard,
    target_idx: Option<usize>,
    target_type: sts2_core::cards::TargetType,
    enemy_refs: &[String],
    active_enemies: &[Option<&sts2_core::Creature>],
    out: &mut PlayCardConsequence,
) {
    use sts2_core::cards::{CardType, TargetType};
    use sts2_core::hooks::{CreatureRef, ValueProps};

    let previews = pile_card.previews.as_ref().and_then(Value::as_array);
    let preview_for_ref = |r: &str| -> Option<(i32, i32)> {
        let items = previews?;
        for p in items {
            let matches_ref = p
                .get("target_refs")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.len() == 1 && arr[0].as_str() == Some(r));
            if matches_ref {
                let dmg = p.get("damage").and_then(Value::as_i64)? as i32;
                let hits = p.get("hits").and_then(Value::as_i64)? as i32;
                return Some((dmg, hits));
            }
        }
        None
    };

    if let Some(t_idx) = target_idx {
        if let (Some(eref), Some(Some(enemy))) = (enemy_refs.get(t_idx), active_enemies.get(t_idx))
        {
            let dmg_hits = preview_for_ref(eref).or_else(|| {
                if card.card_type == CardType::Attack && card.base_damage > 0 {
                    let dmg = sts2_core::damage::compute_modified_damage(
                        combat,
                        CreatureRef::Player,
                        sts2_core::CreatureUid(enemy.id),
                        card.base_damage,
                        ValueProps::MOVE,
                        Some(card.card_id),
                    );
                    Some((dmg, 1))
                } else {
                    None
                }
            });
            if let Some((dmg, hits)) = dmg_hits {
                let (total_dmg, hp_loss, kills) = eval_enemy_hit(enemy, dmg, hits);
                out.actual_damage_to_target = total_dmg;
                out.actual_hp_loss_to_target = hp_loss;
                out.kills_target = i32::from(kills);
                out.total_aoe_hp_loss = hp_loss;
                out.kills_count = i32::from(kills);
            }
        }
    } else if target_type == TargetType::AllEnemies {
        let mut aoe_hp_loss = 0i32;
        let mut kills_cnt = 0i32;
        for (eref, enemy_opt) in enemy_refs.iter().zip(active_enemies.iter()) {
            let Some(enemy) = enemy_opt else {
                continue;
            };
            if enemy.current_hp <= 0 || !combat.is_hittable_enemy(sts2_core::CreatureUid(enemy.id))
            {
                continue;
            }
            let dmg_hits = preview_for_ref(eref).or_else(|| {
                if card.card_type == CardType::Attack && card.base_damage > 0 {
                    let dmg = sts2_core::damage::compute_modified_damage(
                        combat,
                        CreatureRef::Player,
                        sts2_core::CreatureUid(enemy.id),
                        card.base_damage,
                        ValueProps::MOVE,
                        Some(card.card_id),
                    );
                    Some((dmg, 1))
                } else {
                    None
                }
            });
            if let Some((dmg, hits)) = dmg_hits {
                let (_, hp_loss, kills) = eval_enemy_hit(enemy, dmg, hits);
                aoe_hp_loss = aoe_hp_loss.saturating_add(hp_loss);
                kills_cnt += i32::from(kills);
            }
        }
        out.total_aoe_hp_loss = aoe_hp_loss;
        out.kills_count = kills_cnt;
    } else if target_type == TargetType::Random {
        // Strictly deterministic only when exactly 1 hittable living enemy exists.
        let mut live_targets: Vec<(&str, &sts2_core::Creature)> = Vec::new();
        for (eref, enemy_opt) in enemy_refs.iter().zip(active_enemies.iter()) {
            if let Some(enemy) = enemy_opt {
                if enemy.current_hp > 0
                    && combat.is_hittable_enemy(sts2_core::CreatureUid(enemy.id))
                {
                    live_targets.push((eref.as_str(), enemy));
                }
            }
        }
        if live_targets.len() == 1 {
            let (eref, enemy) = live_targets[0];
            if let Some((dmg, hits)) = preview_for_ref(eref) {
                let (total_dmg, hp_loss, kills) = eval_enemy_hit(enemy, dmg, hits);
                out.actual_damage_to_target = total_dmg;
                out.actual_hp_loss_to_target = hp_loss;
                out.kills_target = i32::from(kills);
                out.total_aoe_hp_loss = hp_loss;
                out.kills_count = i32::from(kills);
            }
        }
    }
}

/// 2. Deterministic block gain (Dexterity / Frail / NoBlock already applied in live.displayed_block).
fn compute_card_block_consequence(
    combat: &sts2_core::CombatState,
    card: &sts2_core::Card,
    pile_card: &TypedCombatCard,
    cid_str: &str,
) -> i32 {
    use sts2_core::cards::{CardId, CardType};
    use sts2_core::PowerKind;

    let has_block = card_has_block_stat(cid_str, card.upgraded)
        || (card.card_id == CardId::SovereignBlade
            && combat.player_power_amount(PowerKind::Parry) > 0);
    let ov = pile_card
        .live
        .overlay(cid_str, "hand", has_block, card.card_type == CardType::Skill);
    ov.displayed_block.unwrap_or(0).max(0) + ov.enchantment_block.unwrap_or(0).max(0)
}

/// 3. Deterministic net energy delta (`gained_energy - spent_energy`), respecting `NoEnergyGain`
///    and combat-ending no-op gain semantics from `CombatState::gain_energy`.
fn compute_card_energy_consequence(
    combat: &sts2_core::CombatState,
    card: &sts2_core::Card,
    pile_card: &TypedCombatCard,
    cid_str: &str,
    kills_target: i32,
    ends_combat: bool,
) -> Option<i32> {
    use sts2_core::cards::CardId;
    use sts2_core::PowerKind;

    let spent = if card.is_x_cost() {
        combat.player.energy.max(0)
    } else {
        pile_card.live.cost.max(0)
    };
    let energy_gain_blocked =
        ends_combat || combat.player_power_amount(PowerKind::NoEnergyGain) > 0;
    let raw_gained_energy = match card.card_id {
        CardId::Adrenaline
        | CardId::Alignment
        | CardId::BelieveInYou
        | CardId::BigBang
        | CardId::Bloodletting
        | CardId::BorrowedTime
        | CardId::BrightestFlame
        | CardId::Constellation
        | CardId::EncoreCard
        | CardId::EnergySurge
        | CardId::Fuel
        | CardId::Joy
        | CardId::Luminesce
        | CardId::Neurosurge
        | CardId::Offering
        | CardId::Production
        | CardId::Supercritical
        | CardId::TheEmperor
        | CardId::TheSun
        | CardId::Turbo
        | CardId::Wisp => card_stat_i32(cid_str, card.upgraded, "Energy").unwrap_or(0),
        CardId::DoubleEnergy => (combat.player.energy - spent).max(0),
        CardId::Sunder if kills_target == 1 => {
            card_stat_i32(cid_str, card.upgraded, "Energy").unwrap_or(0)
        }
        CardId::Restlessness if combat.player.hand.len() == 1 => {
            card_stat_i32(cid_str, card.upgraded, "Energy").unwrap_or(0)
        }
        CardId::ForgottenRitual if combat.combat_log.cards_exhausted_this_turn > 0 => {
            card_stat_i32(cid_str, card.upgraded, "Energy").unwrap_or(0)
        }
        _ => 0,
    };
    let gained_energy = if energy_gain_blocked {
        0
    } else {
        raw_gained_energy.max(0)
    };
    Some(gained_energy - spent)
}

/// 4. Deterministic cards drawn: combines card request with `NoDraw`/`Fiddle`, combat ending,
///    draw+discard availability, `MAX_HAND_SIZE` capacity, and mid-draw uncertainty checks.
fn compute_card_draw_consequence(
    combat: &sts2_core::CombatState,
    card: &sts2_core::Card,
    cid_str: &str,
    ends_combat: bool,
) -> Option<i32> {
    use sts2_core::cards::{CardId, CardType};

    let upgraded = card.upgraded;
    let hand_after_play = combat.player.hand.len().saturating_sub(1);
    let draw_discard = combat.player.draw.len() + combat.player.discard.len();
    let default_room = MAX_HAND_SIZE.saturating_sub(hand_after_play);

    let (requested_draw, available_cards, hand_room): (Option<i32>, usize, usize) =
        match card.card_id {
            // BurningPact opens a hand-exhaust choice before drawing when another card is in hand.
            CardId::BurningPact => {
                if hand_after_play > 0 {
                    (None, 0, 0)
                } else {
                    (
                        Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                        draw_discard,
                        MAX_HAND_SIZE,
                    )
                }
            }
            CardId::CalculatedGamble => (
                Some(hand_after_play as i32),
                draw_discard + hand_after_play,
                MAX_HAND_SIZE,
            ),
            CardId::Reboot => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                draw_discard + hand_after_play,
                MAX_HAND_SIZE,
            ),
            CardId::Acrobatics
            | CardId::Adrenaline
            | CardId::Backflip
            | CardId::BattleTrance
            | CardId::BigBang
            | CardId::BrightestFlame
            | CardId::Constellation
            | CardId::Coolheaded
            | CardId::DecisionsDecisions
            | CardId::DeepStretch
            | CardId::DrumOfBattleCard
            | CardId::EncoreCard
            | CardId::Fetch
            | CardId::Finesse
            | CardId::FlashOfSteel
            | CardId::Glimmer
            | CardId::Glow
            | CardId::HuddleUp
            | CardId::Joy
            | CardId::MasterOfStrategy
            | CardId::MinionStrike
            | CardId::Modded
            | CardId::Neurosurge
            | CardId::Offering
            | CardId::Overclock
            | CardId::Parse
            | CardId::PhotonCut
            | CardId::PommelStrike
            | CardId::Prepared
            | CardId::Prophesize
            | CardId::RocketPunch
            | CardId::Rummage
            | CardId::Scourge
            | CardId::Scrape
            | CardId::ShrugItOff
            | CardId::Skim
            | CardId::Slimed
            | CardId::Soul
            | CardId::SpoilsOfBattle
            | CardId::SweepingBeam
            | CardId::TheHermit
            | CardId::TheHighPriestess
            | CardId::TheSun
            | CardId::ThinkingAhead
            | CardId::WahChoKi
            | CardId::WheelOfFortune => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                draw_discard,
                default_room,
            ),
            CardId::TrickShot if sts2_core::fool::available_arrow_count(combat) > 0 => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                draw_discard,
                default_room,
            ),
            CardId::DaggerThrow | CardId::EscapePlan => (Some(1), draw_discard, default_room),
            CardId::Ftl => {
                let played = combat
                    .combat_log
                    .public_counts
                    .started
                    .iter()
                    .sum::<u32>() as i32;
                let max_plays = card_stat_i32(cid_str, upgraded, "PlayMax").unwrap_or(3);
                let req = if played < max_plays {
                    card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(1)
                } else {
                    0
                };
                (Some(req), draw_discard, default_room)
            }
            CardId::Impatience => {
                let has_attack = combat.player.hand.iter().any(|&h_uid| {
                    sts2_core::card_by_uid(&combat.cards, h_uid)
                        .is_some_and(|c| c.card_type == CardType::Attack)
                });
                let req = if !has_attack {
                    card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)
                } else {
                    0
                };
                (Some(req), draw_discard, default_room)
            }
            CardId::Restlessness if combat.player.hand.len() == 1 => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                draw_discard,
                default_room,
            ),
            CardId::Optimism if combat.combat_log.cards_exhausted_this_turn > 0 => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                draw_discard,
                default_room,
            ),
            CardId::Scrawl => (Some(default_room as i32), draw_discard, default_room),
            CardId::Expertise => {
                let target_size = card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0);
                (
                    Some((target_size - hand_after_play as i32).max(0)),
                    draw_discard,
                    default_room,
                )
            }
            CardId::CompileDriver => {
                let mut mask = 0u8;
                for orb in &combat.player.orbs.slots {
                    match orb {
                        sts2_core::orbs::Orb::Empty => {}
                        sts2_core::orbs::Orb::Lightning => mask |= 1,
                        sts2_core::orbs::Orb::Frost => mask |= 2,
                        sts2_core::orbs::Orb::Dark { .. } => mask |= 4,
                        sts2_core::orbs::Orb::Plasma => mask |= 8,
                        sts2_core::orbs::Orb::Glass { .. } => mask |= 16,
                    }
                }
                (Some(mask.count_ones() as i32), draw_discard, default_room)
            }
            _ => (Some(0), 0, 0),
        };

    match requested_draw {
        None => None,
        Some(0) => Some(0),
        Some(_) if ends_combat || public_draw_is_blocked(combat) => Some(0),
        Some(req) => {
            let clamped = req
                .max(0)
                .min(available_cards as i32)
                .min(hand_room as i32);
            if clamped == 0 {
                Some(0)
            } else if public_draw_has_uncertain_riders(combat, clamped) {
                None
            } else {
                Some(clamped)
            }
        }
    }
}

/// 5. Deterministic player HP delta (known self-damage or heal).
fn compute_card_hp_delta_consequence(
    combat: &sts2_core::CombatState,
    card: &sts2_core::Card,
    cid_str: &str,
    kills_target: i32,
) -> i32 {
    use sts2_core::cards::CardId;

    let raw_self_loss = match card.card_id {
        CardId::Bloodletting
        | CardId::BloodWall
        | CardId::Brand
        | CardId::Breakthrough
        | CardId::DemonicShield
        | CardId::Hemokinesis
        | CardId::Offering
        | CardId::TheHangedMan => card_stat_i32(cid_str, card.upgraded, "HpLoss").unwrap_or(0),
        _ => 0,
    };
    let self_loss = preview_player_self_hp_loss(combat, card.card_id, raw_self_loss);
    let self_heal = match card.card_id {
        CardId::NotYet => {
            let heal = card_stat_i32(cid_str, card.upgraded, "Heal").unwrap_or(0);
            heal.min((combat.player.max_hp - combat.player.current_hp).max(0))
        }
        CardId::Feed if kills_target == 1 => {
            card_stat_i32(cid_str, card.upgraded, "MaxHp").unwrap_or(0)
        }
        _ => 0,
    };
    self_heal - self_loss
}

pub(crate) fn compute_play_card_consequence(
    combat: &sts2_core::CombatState,
    hand_idx: usize,
    target_idx: Option<usize>,
    pile_card: &TypedCombatCard,
    target_type: sts2_core::cards::TargetType,
    enemy_refs: &[String],
    active_enemies: &[Option<&sts2_core::Creature>],
) -> PlayCardConsequence {
    let mut out = PlayCardConsequence::default();
    let Some(&uid) = combat.player.hand.get(hand_idx) else {
        return out;
    };
    let Some(card) = sts2_core::card_by_uid(&combat.cards, uid) else {
        return out;
    };
    let cid_str = pile_card.instance.id.as_str();

    let living_enemy_count = active_enemies
        .iter()
        .filter(|e| e.is_some_and(|c| c.current_hp > 0 && !c.is_beaten_sentinel()))
        .count() as i32;

    compute_card_damage_consequence(
        combat,
        card,
        pile_card,
        target_idx,
        target_type,
        enemy_refs,
        active_enemies,
        &mut out,
    );
    let ends_combat = living_enemy_count > 0 && out.kills_count >= living_enemy_count;
    out.gained_block = compute_card_block_consequence(combat, card, pile_card, cid_str);
    out.net_energy_delta = compute_card_energy_consequence(
        combat,
        card,
        pile_card,
        cid_str,
        out.kills_target,
        ends_combat,
    );
    out.cards_drawn = compute_card_draw_consequence(combat, card, cid_str, ends_combat);
    out.player_hp_delta =
        compute_card_hp_delta_consequence(combat, card, cid_str, out.kills_target);
    out
}
