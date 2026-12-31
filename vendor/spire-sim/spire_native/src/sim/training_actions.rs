use crate::sim::phase_entities::offered_face;
use crate::sim::public_cards::{
    selection_sort_key, DeckSnapshot, TypedCombatPiles,
};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

#[derive(Default)]
pub struct ActionIndex {
    pub hand: HashMap<usize, Value>,
    pub enemies: HashMap<usize, String>,
    pub potion_target: HashMap<i64, String>,
    pub groups: HashMap<(i64, i64), String>,
    pub map_points: HashMap<(i64, i64), String>,
    pub selection_by_option: HashMap<usize, String>,
    pub selection_by_deck: HashMap<usize, String>,
    pub selection_bank: Option<Vec<String>>,
    pub selection_cancelable: Option<bool>,
}

impl ActionIndex {
    #[cfg(test)]
    pub fn from_projection(
        frame: &Value,
        inputs: &Value,
        deck_snapshot: Option<&DeckSnapshot>,
        combat_snapshot: Option<&TypedCombatPiles>,
    ) -> Result<Self, String> {
        let mut index = Self::default();
        let combat = frame.get("combat").filter(|v| !v.is_null());
        let deck_len = frame
            .get("deck")
            .and_then(|v| v.as_array())
            .map_or(0, Vec::len);

        if let Some(hand) = inputs.get("hand").and_then(|v| v.as_array()) {
            for row in hand {
                if let Some(pos) = row["position"].as_u64() {
                    index.hand.insert(pos as usize, row.clone());
                }
            }
        }
        if let Some(er) = inputs.get("enemy_refs").and_then(|v| v.as_array()) {
            for (i, r) in er.iter().enumerate() {
                if let Some(s) = r.as_str() {
                    index.enemies.insert(i, s.to_owned());
                }
            }
        }
        if let Some(pt) = inputs.get("potion_targets").and_then(|v| v.as_array()) {
            for item in pt {
                if let (Some(slot), Some(tt)) =
                    (item["slot"].as_i64(), item["target_type"].as_str())
                {
                    index.potion_target.insert(slot, tt.to_owned());
                }
            }
        }
        if let Some(c) = combat {
            if let Some(enemies) = c.get("enemies").and_then(|v| v.as_array()) {
                for (pos, enemy) in enemies.iter().enumerate() {
                    if let Some(r) = enemy.get("ref").and_then(|v| v.as_str()) {
                        index.enemies.insert(pos, r.to_owned());
                    }
                }
            }
            if let Some(pt) = c.get("potion_targets").and_then(|v| v.as_array()) {
                for item in pt {
                    if let (Some(slot), Some(tt)) =
                        (item["slot"].as_i64(), item["target_type"].as_str())
                    {
                        index.potion_target.insert(slot, tt.to_owned());
                    }
                }
            }
        }

        index.bind_remaining(
            frame,
            inputs.get("selection"),
            deck_len,
            deck_snapshot,
            combat_snapshot,
        )?;
        Ok(index)
    }

    fn bind_remaining(
        &mut self,
        frame: &Value,
        selection: Option<&Value>,
        deck_len: usize,
        deck_snapshot: Option<&DeckSnapshot>,
        combat_snapshot: Option<&TypedCombatPiles>,
    ) -> Result<(), String> {
        let index = self;
        if let Some(sel) = selection.filter(|v| !v.is_null()) {
            if let (Some(options), Some(cs)) = (
                sel.get("instances").and_then(|v| v.as_array()),
                combat_snapshot,
            ) {
                let mut entries: Vec<(String, usize, Option<String>)> = Vec::new();
                let mut ok = true;
                for (i, option) in options.iter().enumerate() {
                    let uid = option["uid"].as_u64().unwrap_or(0);
                    let r = cs.uid_refs.get(&uid).cloned();
                    let sk = if let Some(ref rf) = r {
                        let card = cs
                            .cards
                            .iter()
                            .find(|c| c.reference == *rf)
                            .ok_or("Missing pile card for selection")?;
                        selection_sort_key(&card.to_json_map()?)
                    } else {
                        if option["source"].as_str() != Some("None") {
                            ok = false;
                            break;
                        }
                        let cid = option["id"].as_str().unwrap_or("");
                        let upg = option["upgraded"].as_bool().unwrap_or(false);
                        if options.iter().any(|o| {
                            o["id"].as_str() == Some(cid)
                                && o["upgraded"].as_bool().unwrap_or(false) != upg
                        }) {
                            let full = offered_face(option, "selection", String::new())?;
                            selection_sort_key(&full)
                        } else {
                            let mut synthetic = Map::new();
                            synthetic.insert("content_id".into(), json!(cid));
                            synthetic.insert("upgraded".into(), json!(upg));
                            selection_sort_key(&synthetic)
                        }
                    };
                    entries.push((sk, i, r));
                }
                if ok {
                    entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    let mut next_ref = deck_len + cs.uid_refs.len();
                    let mut bank = Vec::with_capacity(entries.len());
                    for (_, i, r_opt) in entries {
                        let rf = match r_opt {
                            Some(s) => s,
                            None => {
                                let s = format!("card:{next_ref}");
                                next_ref += 1;
                                s
                            }
                        };
                        index.selection_by_option.insert(i, rf.clone());
                        bank.push(rf);
                    }
                    index.selection_bank = Some(bank);
                    index.selection_cancelable = sel["cancelable"].as_bool();
                }
            } else if let (Some(ordinals), Some(ds)) = (
                sel.get("deck_options").and_then(|v| v.as_array()),
                deck_snapshot,
            ) {
                let faces: HashMap<&str, &Map<String, Value>> = ds
                    .entities
                    .iter()
                    .filter_map(|e| {
                        let m = e.as_object()?;
                        let r = m.get("ref")?.as_str()?;
                        Some((r, m))
                    })
                    .collect();
                let mut chosen: Vec<(usize, String)> = Vec::with_capacity(ordinals.len());
                for (opt_idx, v) in ordinals.iter().enumerate() {
                    let ord = v.as_u64().ok_or("Invalid deck ordinal")? as usize;
                    let rf = ds
                        .deck_refs
                        .get(ord)
                        .ok_or("Deck ordinal out of range")?
                        .clone();
                    index.selection_by_option.insert(opt_idx, rf.clone());
                    index.selection_by_deck.insert(ord, rf.clone());
                    chosen.push((opt_idx, rf));
                }
                let mut bank_pairs: Vec<(String, usize, String)> = chosen
                    .into_iter()
                    .map(|(opt_idx, rf)| {
                        let sk = selection_sort_key(faces[rf.as_str()]);
                        (sk, opt_idx, rf)
                    })
                    .collect();
                // Python sort is stable on sort_key
                bank_pairs.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                index.selection_bank = Some(bank_pairs.into_iter().map(|(_, _, r)| r).collect());
                index.selection_cancelable = sel["cancelable"].as_bool();
            } else if let Some(offered) = sel.get("new_cards").and_then(|v| v.as_array()) {
                let mut keys: HashMap<&str, &Value> = HashMap::new();
                let mut fast_ok = true;
                for pair in offered {
                    let Some(arr) = pair.as_array() else {
                        fast_ok = false;
                        break;
                    };
                    let face = &arr[1];
                    let cid = face["id"].as_str().unwrap_or("");
                    if let Some(&existing) = keys.get(cid) {
                        if existing != face {
                            fast_ok = false;
                            break;
                        }
                    } else {
                        keys.insert(cid, face);
                    }
                }
                let mut ordered: Vec<(String, usize, usize)> = Vec::with_capacity(offered.len());
                for (pos, pair) in offered.iter().enumerate() {
                    let arr = pair.as_array().ok_or("Invalid new_cards entry")?;
                    let idx = arr[0].as_u64().ok_or("Invalid new_cards index")? as usize;
                    let sk = if fast_ok {
                        arr[1]["id"].as_str().unwrap_or("").to_owned()
                    } else {
                        let full = offered_face(&arr[1], "selection", String::new())?;
                        selection_sort_key(&full)
                    };
                    ordered.push((sk, pos, idx));
                }
                ordered.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                let mut bank = Vec::with_capacity(ordered.len());
                for (n, (_, _, i)) in ordered.into_iter().enumerate() {
                    let rf = format!("card:{}", deck_len + n);
                    index.selection_by_option.insert(i, rf.clone());
                    bank.push(rf);
                }
                index.selection_bank = Some(bank);
                index.selection_cancelable = sel["cancelable"].as_bool();
            }
        }

        if frame["phase"].as_str() == Some("rewards") && frame["combat"].is_null() {
            let mut next_card = deck_len;
            if let Some(legal) = frame.get("legal").and_then(|v| v.as_array()) {
                for a in legal {
                    if let Some(obj) = a.as_object() {
                        if let (Some(r), Some(c)) = (
                            obj.get("reward").and_then(|v| v.as_i64()),
                            obj.get("card").and_then(|v| v.as_i64()),
                        ) {
                            index.groups.insert((r, c), format!("card:{next_card}"));
                            next_card += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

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

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub verb: String,
    pub slot: String,
    pub source: Option<String>,
    pub target: Option<String>,
    pub previews: Option<Vec<Value>>,
    pub hits: Option<Value>,
    pub consequence: CandidateConsequence,
}

fn candidate(
    verb: &str,
    slot: String,
    source: Option<String>,
    target: Option<String>,
) -> Candidate {
    Candidate {
        verb: verb.into(),
        slot,
        source,
        target,
        previews: None,
        hits: None,
        consequence: CandidateConsequence::None,
    }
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
    let kills = !enemy.is_beaten_sentinel() && enemy.current_hp > 0 && unblocked >= enemy.current_hp;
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
            hp_loss = sts2_core::relic_effects::dispatch_modify_hp_lost(combat, &relic_ctx, hp_loss)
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

const MAX_HAND_SIZE: usize = 10;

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
            hp_loss = sts2_core::relic_effects::dispatch_modify_hp_lost(combat, &relic_ctx, hp_loss)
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
                max_end_turn_orb_dmg =
                    max_end_turn_orb_dmg.saturating_add((3 + focus).max(0).saturating_mul(triggers));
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
        let Some((per_hit, hits)) = sts2_core::combat_loop::effective_intent_of(combat, enemy) else {
            continue;
        };
        let dmg = per_hit.max(0);
        let hit_count = i32::from(hits);
        incoming_total_damage = incoming_total_damage.saturating_add(dmg.saturating_mul(hit_count));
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

fn public_draw_has_uncertain_riders(
    combat: &sts2_core::CombatState,
    requested: i32,
) -> bool {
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
    let needs_reshuffle = (requested as usize) > combat.player.draw.len()
        && !combat.player.discard.is_empty();
    needs_reshuffle && combat.player_power_amount(PowerKind::Stratagem) > 0
}

fn compute_play_card_consequence(
    combat: &sts2_core::CombatState,
    hand_idx: usize,
    target_idx: Option<usize>,
    pile_card: &crate::sim::public_cards::TypedCombatCard,
    target_type: sts2_core::cards::TargetType,
    enemy_refs: &[String],
    active_enemies: &[Option<&sts2_core::Creature>],
) -> PlayCardConsequence {
    use sts2_core::cards::{CardId, CardType, TargetType};
    use sts2_core::hooks::{CreatureRef, ValueProps};
    use sts2_core::PowerKind;

    let mut out = PlayCardConsequence::default();
    let Some(&uid) = combat.player.hand.get(hand_idx) else {
        return out;
    };
    let Some(card) = sts2_core::card_by_uid(&combat.cards, uid) else {
        return out;
    };
    let cid_str = pile_card.instance.id.as_str();
    let upgraded = card.upgraded;

    // 1. Deterministic attack damage, HP loss, and kills (strictly read-only, zero RNG).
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

    let living_enemy_count = active_enemies
        .iter()
        .filter(|e| e.is_some_and(|c| c.current_hp > 0 && !c.is_beaten_sentinel()))
        .count() as i32;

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

    let ends_combat = living_enemy_count > 0 && out.kills_count >= living_enemy_count;

    // 2. Deterministic block gain (Dexterity / Frail / NoBlock already applied in live.displayed_block).
    let has_block = card_has_block_stat(cid_str, upgraded)
        || (card.card_id == CardId::SovereignBlade && combat.player_power_amount(PowerKind::Parry) > 0);
    let ov = pile_card
        .live
        .overlay(cid_str, "hand", has_block, card.card_type == CardType::Skill);
    out.gained_block = ov.displayed_block.unwrap_or(0).max(0)
        + ov.enchantment_block.unwrap_or(0).max(0);

    // 3. Deterministic net energy delta (gained_energy - spent_energy), respecting NoEnergyGain
    //    and combat-ending no-op gain semantics from `CombatState::gain_energy`.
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
        | CardId::Wisp => card_stat_i32(cid_str, upgraded, "Energy").unwrap_or(0),
        CardId::DoubleEnergy => (combat.player.energy - spent).max(0),
        CardId::Sunder if out.kills_target == 1 => {
            card_stat_i32(cid_str, upgraded, "Energy").unwrap_or(0)
        }
        CardId::Restlessness if combat.player.hand.len() == 1 => {
            card_stat_i32(cid_str, upgraded, "Energy").unwrap_or(0)
        }
        CardId::ForgottenRitual if combat.combat_log.cards_exhausted_this_turn > 0 => {
            card_stat_i32(cid_str, upgraded, "Energy").unwrap_or(0)
        }
        _ => 0,
    };
    let gained_energy = if energy_gain_blocked {
        0
    } else {
        raw_gained_energy.max(0)
    };
    out.net_energy_delta = Some(gained_energy - spent);

    // 4. Deterministic cards drawn: combine card request with NoDraw/Fiddle, combat ending,
    //    draw+discard availability, hand-size capacity, and mid-draw uncertainty checks.
    let hand_after_play = combat.player.hand.len().saturating_sub(1);
    let (requested_draw, available_cards, hand_room): (Option<i32>, usize, usize) =
        match card.card_id {
            // BurningPact opens a hand-exhaust choice before drawing when another card is in hand.
            CardId::BurningPact => {
                if hand_after_play > 0 {
                    (None, 0, 0)
                } else {
                    (
                        Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                        combat.player.draw.len() + combat.player.discard.len(),
                        MAX_HAND_SIZE,
                    )
                }
            }
            CardId::CalculatedGamble => (
                Some(hand_after_play as i32),
                combat.player.draw.len() + combat.player.discard.len() + hand_after_play,
                MAX_HAND_SIZE,
            ),
            CardId::Reboot => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                combat.player.draw.len() + combat.player.discard.len() + hand_after_play,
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
                combat.player.draw.len() + combat.player.discard.len(),
                MAX_HAND_SIZE.saturating_sub(hand_after_play),
            ),
            CardId::TrickShot if sts2_core::fool::available_arrow_count(combat) > 0 => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                combat.player.draw.len() + combat.player.discard.len(),
                MAX_HAND_SIZE.saturating_sub(hand_after_play),
            ),
            CardId::DaggerThrow | CardId::EscapePlan => (
                Some(1),
                combat.player.draw.len() + combat.player.discard.len(),
                MAX_HAND_SIZE.saturating_sub(hand_after_play),
            ),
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
                (
                    Some(req),
                    combat.player.draw.len() + combat.player.discard.len(),
                    MAX_HAND_SIZE.saturating_sub(hand_after_play),
                )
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
                (
                    Some(req),
                    combat.player.draw.len() + combat.player.discard.len(),
                    MAX_HAND_SIZE.saturating_sub(hand_after_play),
                )
            }
            CardId::Restlessness if combat.player.hand.len() == 1 => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                combat.player.draw.len() + combat.player.discard.len(),
                MAX_HAND_SIZE.saturating_sub(hand_after_play),
            ),
            CardId::Optimism if combat.combat_log.cards_exhausted_this_turn > 0 => (
                Some(card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0)),
                combat.player.draw.len() + combat.player.discard.len(),
                MAX_HAND_SIZE.saturating_sub(hand_after_play),
            ),
            CardId::Scrawl => (
                Some(MAX_HAND_SIZE.saturating_sub(hand_after_play) as i32),
                combat.player.draw.len() + combat.player.discard.len(),
                MAX_HAND_SIZE.saturating_sub(hand_after_play),
            ),
            CardId::Expertise => {
                let target_size = card_stat_i32(cid_str, upgraded, "Cards").unwrap_or(0);
                (
                    Some((target_size - hand_after_play as i32).max(0)),
                    combat.player.draw.len() + combat.player.discard.len(),
                    MAX_HAND_SIZE.saturating_sub(hand_after_play),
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
                (
                    Some(mask.count_ones() as i32),
                    combat.player.draw.len() + combat.player.discard.len(),
                    MAX_HAND_SIZE.saturating_sub(hand_after_play),
                )
            }
            _ => (Some(0), 0, 0),
        };

    out.cards_drawn = match requested_draw {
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
    };

    // 5. Deterministic player HP delta (known self-damage or heal).
    let raw_self_loss = match card.card_id {
        CardId::Bloodletting
        | CardId::BloodWall
        | CardId::Brand
        | CardId::Breakthrough
        | CardId::DemonicShield
        | CardId::Hemokinesis
        | CardId::Offering
        | CardId::TheHangedMan => card_stat_i32(cid_str, upgraded, "HpLoss").unwrap_or(0),
        _ => 0,
    };
    let self_loss = preview_player_self_hp_loss(combat, card.card_id, raw_self_loss);
    let self_heal = match card.card_id {
        CardId::NotYet => {
            let heal = card_stat_i32(cid_str, upgraded, "Heal").unwrap_or(0);
            heal.min((combat.player.max_hp - combat.player.current_hp).max(0))
        }
        CardId::Feed if out.kills_target == 1 => {
            card_stat_i32(cid_str, upgraded, "MaxHp").unwrap_or(0)
        }
        _ => 0,
    };
    out.player_hp_delta = self_heal - self_loss;

    out
}

fn play(
    source: String,
    target: Option<String>,
    attack: bool,
    random: bool,
    previews: Option<&[Value]>,
) -> Result<Candidate, String> {
    let slot = format!("play:{source}:{}", target.as_deref().unwrap_or("none"));
    let mut row = candidate("PLAY_CARD", slot, Some(source), target);
    if attack {
        let original = previews.ok_or_else(|| {
            format!(
                "Missing live attack preview for {}",
                row.source.as_deref().unwrap()
            )
        })?;
        let mut selected = Vec::new();
        for preview in original {
            if let Some(tgt) = &row.target {
                if !preview["target_refs"]
                    .as_array()
                    .is_some_and(|a| a.len() == 1 && a[0] == *tgt)
                {
                    continue;
                }
            }
            let mut p = preview.clone();
            if random {
                if let Some(hits) = p
                    .as_object_mut()
                    .unwrap()
                    .remove("hits")
                    .filter(|v| !v.is_null())
                {
                    row.hits = Some(hits);
                }
            }
            selected.push(p);
        }
        row.previews = Some(selected);
    }
    Ok(row)
}

fn from_action(
    action: &Value,
    position: usize,
    frame: &Value,
    index: &ActionIndex,
    deck_len: usize,
) -> Result<Candidate, String> {
    let phase = frame["phase"].as_str().unwrap_or("");
    if action.as_str() == Some("sacrifice_card_reward") {
        let rf = "reward:alternative:SACRIFICE".to_owned();
        return Ok(candidate(
            "CHOOSE_REWARD_ALTERNATIVE",
            rf.clone(),
            Some(rf),
            None,
        ));
    }
    if action.as_str() == Some("take_relic") {
        let rf = "reward:relic".to_owned();
        return Ok(candidate("TAKE_REWARD", format!("take:{rf}"), Some(rf), None));
    }
    if phase == "card_reward" {
        if let Some(obj) = action.as_object() {
            if let Some(rc) = obj.get("reward_card") {
                if let Some(i) = rc.as_u64() {
                    let rf = format!("card:{}", deck_len + i as usize);
                    return Ok(candidate(
                        "TAKE_CARD_REWARD",
                        format!("take:{rf}"),
                        Some(rf),
                        None,
                    ));
                }
                let rf = "reward:alternative:Skip".to_owned();
                return Ok(candidate(
                    "CHOOSE_REWARD_ALTERNATIVE",
                    rf.clone(),
                    Some(rf),
                    None,
                ));
            }
        }
    }
    if let Some(s) = action.as_str() {
        if s == "buy_removal" {
            let rf = format!("shop:{position}");
            return Ok(candidate("BUY_ITEM", format!("buy:{rf}"), Some(rf), None));
        }
        let (verb, slot) = match s {
            "end_turn" => ("END_TURN", "end_turn"),
            "confirm" => ("FINISH_SELECTION", "stop"),
            "cancel" => ("CANCEL", "cancel"),
            "collect_treasure" => ("OPEN_CHEST", "open"),
            "leave_rewards" => ("LEAVE_REWARDS", "leave_rewards"),
            "leave_room" | "leave_shop" | "skip_relic" => ("LEAVE_ROOM", "leave"),
            _ => return Err(format!("Unmapped control {s:?}")),
        };
        return Ok(candidate(verb, slot.to_owned(), None, None));
    }
    let obj = action
        .as_object()
        .ok_or_else(|| format!("Unexpected action shape {action}"))?;
    if let Some(play_pos) = obj.get("play").and_then(|v| v.as_u64()) {
        let card = index
            .hand
            .get(&(play_pos as usize))
            .ok_or_else(|| format!("Missing hand card for {play_pos}"))?;
        let target = if let Some(t) = obj.get("target").and_then(|v| v.as_u64()) {
            Some(
                index
                    .enemies
                    .get(&(t as usize))
                    .ok_or_else(|| format!("Missing enemy ref for {t}"))?
                    .clone(),
            )
        } else {
            None
        };
        let source = card["ref"].as_str().ok_or("Missing card ref")?.to_owned();
        let attack = card["card_type"]
            .as_str()
            .ok_or_else(|| format!("Missing card type for {source}"))?
            == "Attack";
        let random = attack
            && card["target_type"]
                .as_str()
                .ok_or_else(|| format!("Missing target type for {source}"))?
                == "RandomEnemy";
        return play(
            source,
            target,
            attack,
            random,
            card["public_previews"].as_array().map(Vec::as_slice),
        );
    }
    if let Some(b) = obj.get("bundle").and_then(|v| v.as_i64()) {
        let rf = format!("bundle:{b}");
        return Ok(candidate("SELECT_BUNDLE", rf.clone(), Some(rf), None));
    }
    if let Some(col) = obj.get("move").and_then(|v| v.as_i64()) {
        let target_row = obj
            .get("row")
            .and_then(|v| v.as_i64())
            .unwrap_or_else(|| frame["floor"].as_i64().unwrap_or(0));
        let rf = index
            .map_points
            .get(&(col, target_row))
            .cloned()
            .unwrap_or_else(|| format!("map:{col}:{target_row}"));
        return Ok(candidate(
            "MOVE_TO_NODE",
            format!("move:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("event") {
        let rf = format!("option:{position}");
        return Ok(candidate(
            "CHOOSE_EVENT_OPTION",
            format!("event:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("rest") {
        let rf = format!("rest:{position}");
        return Ok(candidate("CHOOSE_REST_OPTION", rf.clone(), Some(rf), None));
    }
    if let Some(slot) = obj.get("discard_potion").and_then(|v| v.as_i64()) {
        let rf = format!("potion:{slot}");
        return Ok(candidate(
            "DISCARD_POTION",
            format!("discard:{rf}"),
            Some(rf),
            None,
        ));
    }
    if let Some(swap) = obj.get("swap_potion") {
        if swap.is_null() {
            return Ok(candidate("LEAVE_REWARDS", "leave_rewards".into(), None, None));
        }
        if let Some(slot) = swap.as_i64() {
            let rf = format!("potion:{slot}");
            return Ok(candidate(
                "DISCARD_POTION",
                format!("discard:{rf}"),
                Some(rf),
                None,
            ));
        }
    }
    if let Some(slot) = obj.get("use_potion").and_then(|v| v.as_i64()) {
        let rf = format!("potion:{slot}");
        let mut target = None;
        if let Some(t) = obj.get("target").and_then(|v| v.as_u64()) {
            target = Some(
                index
                    .enemies
                    .get(&(t as usize))
                    .ok_or_else(|| format!("Missing potion target enemy ref for {t}"))?
                    .clone(),
            );
        } else if phase == "combat" {
            let mode = index
                .potion_target
                .get(&slot)
                .ok_or_else(|| format!("Missing potion target mode for {slot}"))?;
            if matches!(mode.as_str(), "Self" | "SelfOnly") {
                target = Some("player".to_owned());
            } else if !matches!(
                mode.as_str(),
                "AnyEnemy" | "AllEnemies" | "None" | "RandomEnemy"
            ) {
                return Err(format!("Unsupported combat potion target mode {mode:?}"));
            }
        }
        let dslot = format!("use:{rf}:{}", target.as_deref().unwrap_or("none"));
        return Ok(candidate("USE_POTION", dslot, Some(rf), target));
    }
    if let Some(group) = obj.get("reward").and_then(|v| v.as_i64()) {
        let mut rf = format!("reward:{group}");
        if let Some(alt) = obj.get("alternative").and_then(|v| v.as_str()) {
            rf.push_str(":alternative:");
            rf.push_str(alt);
            return Ok(candidate(
                "CHOOSE_REWARD_ALTERNATIVE",
                rf.clone(),
                Some(rf),
                None,
            ));
        }
        if let Some(c) = obj.get("card").and_then(|v| v.as_i64()) {
            let card = index
                .groups
                .get(&(group, c))
                .ok_or_else(|| format!("Missing reward card ref for ({group}, {c})"))?
                .clone();
            return Ok(candidate(
                "TAKE_CARD_REWARD",
                format!("take:{rf}:{card}"),
                Some(card),
                None,
            ));
        }
        return Ok(candidate(
            "TAKE_REWARD",
            format!("take:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("chest_relic") {
        let rf = format!("treasure:{position}");
        return Ok(candidate(
            "TAKE_TREASURE_RELIC",
            format!("take:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("item")
        || obj.contains_key("buy_card")
        || obj.contains_key("buy_potion")
        || obj.contains_key("buy_relic")
    {
        let rf = format!("shop:{position}");
        return Ok(candidate("BUY_ITEM", format!("buy:{rf}"), Some(rf), None));
    }
    let rf = if let Some(di) = obj.get("deck_index").and_then(|v| v.as_u64()) {
        index
            .selection_by_deck
            .get(&(di as usize))
            .ok_or_else(|| format!("Missing selected deck instance for {di}"))?
            .clone()
    } else {
        let opt = ["choose", "grant", "smith", "reward_card"]
            .into_iter()
            .find_map(|k| obj.get(k).and_then(|v| v.as_u64()))
            .ok_or_else(|| format!("Unmapped candidate {action}"))? as usize;
        index
            .selection_by_option
            .get(&opt)
            .ok_or_else(|| format!("Missing selection option ref for {opt}"))?
            .clone()
    };
    Ok(candidate("SELECT_ONE", rf.clone(), Some(rf), None))
}


pub(crate) fn training_candidates(
    decision: &crate::sim::campaign::training::Decision,
    deck: &DeckSnapshot,
    piles: &TypedCombatPiles,
    combat: Option<&sts2_core::CombatState>,
) -> Result<(Vec<Candidate>, Value, ActionIndex), String> {
    use crate::sim::campaign::training::Legal;
    use sts2_core::cards::{CardType, TargetType};

    let mut index = ActionIndex::default();
    let bindings = &decision.bindings;
    let deck_len = deck.deck_refs.len();
    index.bind_remaining(
        &decision.room_facts,
        bindings.selection.as_ref(),
        deck_len,
        Some(deck),
        Some(piles),
    )?;
    let mut rows = Vec::with_capacity(decision.legal.len());
    let active_enemies: Vec<Option<&sts2_core::Creature>> = combat
        .map(|c| {
            c.active_enemy_uids()
                .into_iter()
                .map(|uid| c.creatures.iter().find(|e| e.id == uid.0))
                .collect()
        })
        .unwrap_or_default();
    let end_turn_consequence = combat.map(compute_end_turn_consequence);
    let enemy = |i: usize| {
        bindings
            .enemy_refs
            .get(i)
            .cloned()
            .ok_or_else(|| format!("Missing enemy ref for {i}"))
    };
    for (position, action) in decision.legal.iter().enumerate() {
        let row = match *action {
            Legal::Play(i, target) => {
                let card = bindings
                    .hand
                    .get(i)
                    .ok_or_else(|| format!("Missing hand card for {i}"))?;
                let mut cand = play(
                    card.reference.clone(),
                    target.map(enemy).transpose()?,
                    card.card_type == CardType::Attack,
                    card.target_type == TargetType::Random,
                    // The ordered hand leads the pile snapshot. It owns the
                    // previews moved from the corresponding hand bindings.
                    piles.cards[i]
                        .previews
                        .as_ref()
                        .and_then(Value::as_array)
                        .map(Vec::as_slice),
                )?;
                if let Some(c) = combat {
                    cand.consequence = CandidateConsequence::PlayCard(compute_play_card_consequence(
                        c,
                        i,
                        target,
                        &piles.cards[i],
                        card.target_type,
                        &bindings.enemy_refs,
                        &active_enemies,
                    ));
                }
                cand
            }
            Legal::EndTurn => {
                let mut cand = candidate("END_TURN", "end_turn".into(), None, None);
                if let Some(conseq) = end_turn_consequence {
                    cand.consequence = CandidateConsequence::EndTurn(conseq);
                }
                cand
            }
            Legal::Potion(slot, target) => {
                let source = format!("potion:{slot}");
                let mut destination = target.map(enemy).transpose()?;
                if destination.is_none() && decision.phase == "combat" {
                    let mode = bindings
                        .potion_targets
                        .iter()
                        .find(|(s, _)| usize::from(*s) == slot)
                        .ok_or_else(|| format!("Missing potion target mode for {slot}"))?
                        .1;
                    if mode == "Self" {
                        destination = Some("player".into());
                    }
                }
                candidate(
                    "USE_POTION",
                    format!("use:{source}:{}", destination.as_deref().unwrap_or("none")),
                    Some(source),
                    destination,
                )
            }
            Legal::Discard(slot) => {
                let source = format!("potion:{slot}");
                candidate(
                    "DISCARD_POTION",
                    format!("discard:{source}"),
                    Some(source),
                    None,
                )
            }
            Legal::Travel(col, floor) => {
                let source = format!("map:{col}:{floor}");
                candidate("MOVE_TO_NODE", format!("move:{source}"), Some(source), None)
            }
            Legal::Select(i) | Legal::Deck(i) => {
                let source = if matches!(action, Legal::Select(_)) {
                    index.selection_by_option.get(&i)
                } else {
                    index.selection_by_deck.get(&i)
                }
                .ok_or_else(|| format!("Missing selection reference for {action:?}"))?;
                candidate("SELECT_ONE", source.clone(), Some(source.clone()), None)
            }
            Legal::Confirm => candidate("FINISH_SELECTION", "stop".into(), None, None),
            Legal::Room => from_action(
                &decision.room_facts["legal"][position],
                position,
                &decision.room_facts,
                &index,
                deck_len,
            )?,
        };
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("Independent decision has no legal actions".into());
    }
    if rows.len() == 1 {
        return Ok((rows, Value::Null, index));
    }
    let mut slots = ahash::AHashSet::with_capacity(rows.len());
    if !rows.iter().all(|row| slots.insert(&row.slot)) {
        return Err("Ambiguous decoder slots".into());
    }
    let selection = if decision.phase == "card_select" {
        crate::sim::selection::context(
            &index,
            bindings
                .selection
                .as_ref()
                .ok_or("Missing buffered selector or its decoder bank")?,
            rows.iter().any(|row| row.verb == "FINISH_SELECTION"),
            rows.iter().any(|row| row.verb == "CANCEL"),
        )?
    } else {
        Value::Null
    };
    Ok((rows, selection, index))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_action_maps_swap_potion_take_relic_and_sacrifice_in_card_select() {
        let index = ActionIndex::default();
        let rewards_frame = json!({"phase": "rewards", "deck": []});
        let decline = from_action(&json!({"swap_potion": null}), 0, &rewards_frame, &index, 0).unwrap();
        assert_eq!(decline.verb, "LEAVE_REWARDS");
        let swap = from_action(&json!({"swap_potion": 2}), 1, &rewards_frame, &index, 0).unwrap();
        assert_eq!(swap.verb, "DISCARD_POTION");
        assert_eq!(swap.source.as_deref(), Some("potion:2"));

        let cr_frame = json!({"phase": "card_reward", "deck": []});
        let tr = from_action(&json!("take_relic"), 0, &cr_frame, &index, 0).unwrap();
        assert_eq!(tr.verb, "TAKE_REWARD");
        assert_eq!(tr.source.as_deref(), Some("reward:relic"));

        let cs_frame = json!({"phase": "card_select", "deck": []});
        let sac = from_action(&json!("sacrifice_card_reward"), 0, &cs_frame, &index, 0).unwrap();
        assert_eq!(sac.verb, "CHOOSE_REWARD_ALTERNATIVE");
        assert_eq!(sac.source.as_deref(), Some("reward:alternative:SACRIFICE"));
    }

    #[test]
    fn bind_remaining_resolves_missing_uid_generated_options_via_instances() {
        let frame = json!({"phase": "card_select", "deck": []});
        let inputs = json!({
            "selection": {
                "cancelable": false,
                "instances": [
                    {"id": "CARD.STRIKE_IRONCLAD", "upgraded": true, "uid": null, "source": "None"},
                    {"id": "CARD.STRIKE_IRONCLAD", "upgraded": false, "uid": null, "source": "None"},
                ]
            }
        });
        let piles = TypedCombatPiles::default();
        let index = ActionIndex::from_projection(&frame, &inputs, None, Some(&piles)).unwrap();
        assert_eq!(index.selection_cancelable, Some(false));
        assert_eq!(index.selection_by_option.len(), 2);
        let bank = index.selection_bank.as_ref().expect("bank populated");
        assert_eq!(bank, &vec!["card:0".to_owned(), "card:1".to_owned()]);
    }
}
