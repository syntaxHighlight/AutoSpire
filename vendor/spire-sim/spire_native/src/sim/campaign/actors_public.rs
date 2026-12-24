use serde_json::{json, Value};
use std::sync::OnceLock;
use sts2_core::cards::{CardTag, CardType};
use sts2_core::orbs::{focus_bonus, focus_scaled, lightning_orb_bonus, Orb};
use sts2_core::{CombatState, Creature, CreatureUid, Phase, PowerUid, RunManager};

pub(crate) fn actors_catalog() -> &'static Value {
    catalog()
}

fn catalog() -> &'static Value {
    static CATALOG: OnceLock<Value> = OnceLock::new();
    CATALOG.get_or_init(|| serde_json::from_str(include_str!("../../../../versions/370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d.actors.json")).unwrap())
}

#[cfg(test)]
fn player_row(game: &RunManager, character: &str, c: Option<&CombatState>) -> Value {
    let r = &game.run_state;
    let mut row = json!({
        "ref":"player","entity_type":"player","character":character.trim_start_matches("CHARACTER."),
        "ascension":r.ascension_level,"act":r.act_index,"floor":super::floor(r),
        "hp":c.map_or(r.current_hp,|c|c.player.current_hp),"max_hp":c.map_or(r.max_hp,|c|c.player.max_hp),
        "block":c.map_or(0,|c|c.player.block),"gold":c.map_or(r.gold,|c|c.gold),"energy":c.map(|c|c.player.energy),
        "max_energy":c.map(|c| sts2_core::combat_loop::effective_max_energy(c)+i32::from(c.turn_number() >= 3 && c.relics.owns(sts2_core::RelicKind::PaelsFlesh))),"stars":c.map(|c|c.player.stars),"round":c.map(|c|c.round),
        "capacity":r.max_potion_slots,"free_travel":r.winged_boots_uses_remaining(),"unlimited_travel":false,
        "lost_hp_this_turn":c.map(|c|c.combat_log.unblocked_damage_received_this_combat>c.combat_log.public_counts.hp_losses_at_side_start)
    });
    let Some(c) = c else { return row };
    let p = &c.player;
    let h = &c.combat_log;
    let public = &h.public_counts;
    let counters = json!({
        "cards_played_this_turn":public.started.iter().sum::<u32>(),
        "attacks_played_this_turn":public.started[CardType::Attack.index()],
        "skills_played_this_turn":public.started[CardType::Skill.index()],
        "powers_played_this_turn":public.started[CardType::Power.index()],
        "cards_finished_this_turn":public.finished.iter().sum::<u32>(),"cards_drawn_this_turn":c.cards_drawn-public.draw_at_side_start,
        "cards_discarded_this_turn":h.cards_discarded_this_turn,"cards_exhausted_this_turn":h.cards_exhausted_this_turn,
        "energy_spent_this_turn":h.energy_spent_this_turn,"orbs_channeled_this_combat":public.orbs,
        "play_series_this_turn":p.cards_first_in_series_this_turn,
        "attacks_finished_this_turn":public.finished[CardType::Attack.index()],
        "skills_finished_this_turn":public.finished[CardType::Skill.index()],"shivs_finished_this_turn":p.shivs_played_this_turn,
        "manual_plays_finished_this_turn":public.finished.iter().sum::<u32>().saturating_sub(public.auto_finished),"extra_draws_this_turn":h.cards_drawn_by_effect_this_turn,
        "stars_gained_this_turn":p.stars_gained_this_turn,"osty_attacks_this_turn":h.osty_attacks_this_turn,
        "doom_applications_this_turn":public.doom,
        "cards_finished_this_combat":h.player_card_plays_this_combat,"ethereal_cards_finished_this_combat":h.ethereal_cards_played_this_combat,
        "status_cards_drawn_this_turn":h.status_cards_drawn_this_turn,"cards_bound_this_turn":h.bound_cards_afflicted_by_chains_this_turn,
        "card_block_gains_this_turn":h.unmovable_card_block_plays.iter().enumerate().filter(|(i,x)|!h.unmovable_card_block_plays[..*i].contains(x)).count(),"lightning_channeled_this_combat":h.lightning_orbs_channeled_this_combat,
        "cards_generated_this_combat":p.generated_cards_this_combat,"cards_drawn_this_combat":c.cards_drawn,
        "cards_exhausted_this_combat":h.cards_exhausted_this_combat,"hp_loss_events_this_combat":h.unblocked_damage_received_this_combat,
        "unblocked_hits_last_player_turn":public.hits_last_player_turn,"unblocked_hits_this_turn":public.unblocked_total-public.unblocked_at_side_start,"player_turn_number":c.turn_number(),
        "melody_wah_this_turn":u8::from(sts2_core::fool::played_this_turn(c,CardTag::Wah)),
        "melody_cho_this_turn":u8::from(sts2_core::fool::played_this_turn(c,CardTag::Cho)),
        "melody_ki_this_turn":u8::from(sts2_core::fool::played_this_turn(c,CardTag::Ki))
    });
    let Value::Object(counters) = counters else { unreachable!() };
    row.as_object_mut().unwrap().extend(counters);
    if c.side == sts2_core::Side::Enemy {
        // Turn-scoped entries use the current side in the native combat history.
        for key in [
            "cards_discarded_this_turn",
            "cards_exhausted_this_turn",
            "energy_spent_this_turn",
            "play_series_this_turn",
            "shivs_finished_this_turn",
            "extra_draws_this_turn",
            "stars_gained_this_turn",
            "osty_attacks_this_turn",
            "status_cards_drawn_this_turn",
            "cards_bound_this_turn",
            "card_block_gains_this_turn",
        ] {
            row[key] = json!(0);
        }
    }
    let slots = sts2_core::fool::arrow_slot_count(c);
    if slots > 0 || character.ends_with("FOOL") {
        row["arrow_capacity"] = json!(slots);
        row["available_arrows"] = json!(sts2_core::fool::available_arrow_count(c));
    }
    row
}

pub(super) fn power_model_id(name: &str) -> String {
    if name == "AMBERGRIS" {
        "POWER.EXTRA_TURN_POWER".to_owned()
    } else {
        let full = format!("POWER.{name}_POWER");
        if !catalog()["powers"][&full].is_null() {
            full
        } else {
            format!("POWER.{name}")
        }
    }
}

#[cfg(test)]
fn nightmare_saved_card(c: &CombatState, uid: PowerUid) -> Value {
    match c
        .combat_log
        .nightmare_snapshots
        .iter()
        .find(|(id, _)| *id == uid)
    {
        Some((_, card)) => {
            let content_id = ["CARD.", sts2_core::cards::card_model_entry(card.card_id)].concat();
            json!({"content_id": content_id})
        }
        None => json!({"known": false}),
    }
}

#[cfg(test)]
fn push_powers(rows: &mut Vec<Value>, c: &CombatState, owner: &str, powers: &[PowerUid]) {
    for &uid in powers {
        let Some(p) = c.powers.get_by_id(uid.0) else {
            continue;
        };
        let name = p.kind.python_name();
        let id = power_model_id(name);
        let def = &catalog()["powers"][&id];
        let mut row = json!({"entity_type":"power","content_id":id,"owner_ref":owner,"stacks":p.amount,"stats":def["stats"]});
        if def["counter"] == true {
            row["counter"] = json!(p.amount);
        }
        let counter = p.counter;
        match name {
            "NIGHTMARE" => row["saved_card"] = nightmare_saved_card(c, uid),
            "MONOLOGUE" if counter != 0 => {
                row["stats"]["StrengthApplied"] = json!(counter);
                row["counter"] = json!(counter);
            }
            "SLOTH" => row["counter"] = json!(counter),
            "PANACHE" => {
                let n = if counter < 0 { 5 } else { counter };
                row["counter"] = json!(n);
                row["stats"]["CardsLeft"] = json!(n);
            }
            "ORBIT" => row["counter"] = json!(4 - counter % 4),
            "AUTOMATION" => row["counter"] = json!(10 - counter),
            "SHRINK" if p.amount < 0 => {
                row.as_object_mut().unwrap().remove("counter");
            }
            "IMPALED" => {
                row["counter"] = json!(counter);
                row["stats"]["HitCounter"] = json!(counter);
            }
            "TORIC_TOUGHNESS" => {
                row["stats"]["Block"] = c
                    .combat_log
                    .toric_block_values
                    .iter()
                    .find(|(u, _, _)| *u == uid)
                    .map_or_else(|| json!(counter), |(_, n, d)| json!(*n as f64 / *d as f64));
            }
            "CRIMSON_MANTLE" | "INFERNO" => row["stats"]["SelfDamage"] = json!(counter),
            "WITHERING_PRESENCE" => {
                row["stats"]["CardsLeft"] = json!(p.amount - counter);
                row["counter"] = json!(p.amount - counter);
            }
            "SLOW" => {
                row["counter"] = json!(counter * 10);
                row["stats"]["DisplayAmount"] = json!(counter * 10);
                row["stats"]["SlowAmount"] = json!(counter);
            }
            "SKITTISH" => row["used"] = json!(counter != 0),
            "CHAINS_OF_BINDING" => {
                row["used"] = json!(c.combat_log.chains_bound_card_played_this_turn)
            }
            "TENDER" => row["counter"] = json!(counter),
            "HARDENED_SHELL" => row["counter"] = json!((p.amount - counter).max(0)),
            "SURROUNDED" => {
                row["facing"] = json!(if counter == sts2_core::hooks::SURROUNDED_FACING_RIGHT {
                    "Right"
                } else {
                    "Left"
                })
            }
            "THIEVERY" => row["stats"]["Gold"] = json!(counter),
            "FERAL" => {
                row["counter"] = json!((p.amount
                    - i32::from(c.combat_log.zero_cost_attacks_played_this_turn))
                .max(0))
            }
            "DARK_EMBRACE" => row["count"] = json!(counter),
            "PALE_BLUE_DOT" => {
                row["counter"] = json!((5
                    - (c.combat_log.public_counts.finished.iter().sum::<u32>() as i32))
                    .max(0));
                row["used"] = json!(counter != 0);
            }
            "VOID_FORM" => row["remaining"] = json!((p.amount - counter).max(0)),
            "HELLRAISER" => {
                row["remaining"] =
                    json!((CombatState::HELLRAISER_INFINITE_AUTO_PLAY_CAP - counter).max(0))
            }
            "ENCORE" => {
                let n = (p.amount - sts2_core::fool::fool(c).map_or(0, |f| f.encore_plays as i32))
                    .max(0);
                row["counter"] = json!(n);
                row["stats"]["PlaysRemaining"] = json!(n);
            }
            "ENNUI" => {
                row["counter"] = json!(counter);
                row["stats"]["Cards"] = json!(counter);
            }
            _ => {}
        }
        rows.push(row);
    }
}

#[cfg(test)]
fn push_orbs(rows: &mut Vec<Value>, c: &CombatState) {
    rows.push(json!({"entity_type":"orb_slots","capacity":c.player.orbs.capacity}));
    let focus = focus_bonus(c);
    let light = lightning_orb_bonus(c);
    for (i, orb) in c
        .player
        .orbs
        .slots
        .iter()
        .filter(|o| !o.is_empty())
        .enumerate()
    {
        let (name, passive, evoke) = match orb {
            Orb::Empty => continue,
            Orb::Lightning => (
                "LIGHTNING",
                focus_scaled(3, focus) + light,
                focus_scaled(8, focus) + light,
            ),
            Orb::Frost => ("FROST", focus_scaled(2, focus), focus_scaled(5, focus)),
            Orb::Plasma => ("PLASMA", 1, 2),
            Orb::Dark { stored } => ("DARK", focus_scaled(6, focus), stored + 6),
            Orb::Glass { current_passive } => (
                "GLASS",
                focus_scaled(*current_passive, focus),
                focus_scaled(*current_passive, focus) * 2,
            ),
        };
        rows.push(json!({"entity_type":"orb","content_id":format!("ORB.{name}_ORB"),"owner_ref":"player","position":i,"stats":{"passive":passive,"evoke":evoke}}));
    }
}

#[cfg(test)]
fn push_creature(
    rows: &mut Vec<Value>,
    c: &CombatState,
    e: &Creature,
    position: Option<usize>,
    reference: &str,
) {
    let uid = CreatureUid(e.id);
    let class = super::privileged::canonical_monster_class(e.monster_id.0);
    let ident = format!("MONSTER.{}", super::privileged::model_entry(class));
    let no_numbers = e.is_beaten_sentinel();
    let shell = e
        .powers
        .iter()
        .filter_map(|id| c.powers.get_by_id(id.0))
        .any(|p| p.kind == sts2_core::PowerKind::HardenedShell && p.counter >= p.amount);
    let display = if no_numbers {
        "InfiniteWithoutNumbers"
    } else if shell {
        "InfiniteWithNumbers"
    } else {
        "Normal"
    };
    let mut row = json!({"ref":reference,"entity_type":if position.is_some(){"enemy"}else{"summon"},
        "content_id":ident,"hp_display":display,
        "hp":(!e.is_beaten_sentinel()).then_some(e.current_hp),"max_hp":(!e.is_beaten_sentinel()).then_some(e.max_hp),"block":e.block,"known":true});
    if let Some(i) = position {
        row["position"] = json!(i);
        row["hits_from_player_this_turn"] = json!(if c.side == sts2_core::Side::Player {
            c.count_player_powered_hits_on_target_this_turn(uid)
        } else {
            0
        });
        row["hits_from_allies_this_turn"] = json!(c
            .combat_log
            .osty_powered_hits_by_target_this_turn
            .iter()
            .find(|(u, _)| *u == uid)
            .map_or(0, |(_, v)| *v));
    }
    rows.push(row);
    rows.extend(intents(c, e, reference));
}

pub fn intents(c: &CombatState, e: &Creature, reference: &str) -> Vec<Value> {
    let mut rows = Vec::new();
    let class = super::privileged::canonical_monster_class(e.monster_id.0);
    let ident = format!("MONSTER.{}", super::privileged::model_entry(class));
    let Some(mv) = e.ai.as_ref().and_then(|m| m.current_move_opt()) else {
        return rows;
    };
    let illusion = e
        .powers
        .iter()
        .filter_map(|uid| c.powers.get_by_id(uid.0))
        .any(|p| p.kind == sts2_core::PowerKind::Illusion && p.amount != 0);
    let list = if e.current_hp <= 0 && class == "TestSubject" {
        catalog()["moves"][&ident]["RESPAWN_MOVE"].clone()
    } else if e.current_hp <= 0 && illusion {
        json!(["Heal"])
    } else if super::privileged::native_stun(class, mv.id) {
        json!(["Stun"])
    } else {
        let id = super::privileged::state_symbol(class, mv.id).unwrap_or(mv.id);
        catalog()["moves"][&ident][id].clone()
    };
    if let Some(intents) = list.as_array() {
        for intent in intents {
            let mut row = json!({"entity_type":"intent","owner_ref":reference,"intent":intent});
            if matches!(intent.as_str(), Some("Attack" | "DeathBlow")) {
                if let Some((damage, hits)) = sts2_core::combat_loop::effective_intent_of(c, e) {
                    row["damage"] = json!(damage);
                    row["hits"] = json!(hits);
                    row["total_damage"] = json!(damage * i32::from(hits));
                }
            }
            rows.push(row);
        }
    }
    rows
}

pub(super) fn public_creatures(c: &sts2_core::CombatState) -> Vec<(CreatureUid, Option<usize>)> {
    let summons = c
        .creatures
        .iter()
        .map(|creature| CreatureUid(creature.id))
        .filter(|uid| Some(*uid) != c.player.creature_uid && !c.enemy_uids.contains(uid));
    summons
        .map(|uid| (uid, None))
        .chain(
            c.active_enemy_uids()
                .into_iter()
                .enumerate()
                .map(|(index, uid)| (uid, Some(index))),
        )
        .collect()
}

#[cfg(test)]
pub(super) fn public_rows(game: &RunManager, character: &str) -> Vec<Value> {
    if game.phase() == Phase::RunOver {
        return Vec::new();
    }
    let combat = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat);
    let mut rows = vec![player_row(game, character, combat)];
    if let Some(c) = combat {
        let player_powers = c.player_power_uids();
        let mut owners = vec![("player".to_string(), player_powers.as_slice())];
        for (uid, position) in public_creatures(c) {
            let Some(e) = c.creatures.iter().find(|e| e.id == uid.0) else {
                continue;
            };
            let reference = format!("creature:{}", owners.len());
            push_creature(&mut rows, c, e, position, &reference);
            owners.push((reference, &e.powers));
        }
        push_orbs(&mut rows, c);
        for (owner, powers) in owners {
            push_powers(&mut rows, c, &owner, powers);
        }
    }
    rows
}

fn player_typed(
    game: &RunManager,
    character: &str,
    c: Option<&CombatState>,
) -> crate::sim::typed::TypedPlayer {
    use crate::sim::typed::{PlayerCombatCounters, TypedPlayer};
    let r = &game.run_state;
    let counters = c.map(|c| {
        let p = &c.player;
        let h = &c.combat_log;
        let public = &h.public_counts;
        let enemy_side = c.side == sts2_core::Side::Enemy;
        let slots = sts2_core::fool::arrow_slot_count(c);
        let has_arrows = slots > 0 || character.ends_with("FOOL");
        PlayerCombatCounters {
            cards_played_this_turn: public.started.iter().sum::<u32>(),
            attacks_played_this_turn: public.started[CardType::Attack.index()],
            skills_played_this_turn: public.started[CardType::Skill.index()],
            powers_played_this_turn: public.started[CardType::Power.index()],
            cards_finished_this_turn: public.finished.iter().sum::<u32>(),
            cards_drawn_this_turn: c.cards_drawn - public.draw_at_side_start,
            cards_discarded_this_turn: if enemy_side { 0 } else { h.cards_discarded_this_turn },
            cards_exhausted_this_turn: if enemy_side { 0 } else { h.cards_exhausted_this_turn },
            energy_spent_this_turn: if enemy_side { 0 } else { h.energy_spent_this_turn },
            orbs_channeled_this_combat: public.orbs,
            play_series_this_turn: if enemy_side { 0 } else { p.cards_first_in_series_this_turn },
            attacks_finished_this_turn: public.finished[CardType::Attack.index()],
            skills_finished_this_turn: public.finished[CardType::Skill.index()],
            shivs_finished_this_turn: if enemy_side { 0 } else { p.shivs_played_this_turn },
            manual_plays_finished_this_turn: public
                .finished
                .iter()
                .sum::<u32>()
                .saturating_sub(public.auto_finished),
            extra_draws_this_turn: if enemy_side { 0 } else { h.cards_drawn_by_effect_this_turn },
            stars_gained_this_turn: if enemy_side { 0 } else { p.stars_gained_this_turn },
            osty_attacks_this_turn: if enemy_side { 0 } else { h.osty_attacks_this_turn },
            doom_applications_this_turn: public.doom,
            cards_finished_this_combat: h.player_card_plays_this_combat,
            ethereal_cards_finished_this_combat: h.ethereal_cards_played_this_combat,
            status_cards_drawn_this_turn: if enemy_side { 0 } else { h.status_cards_drawn_this_turn },
            cards_bound_this_turn: if enemy_side {
                0
            } else {
                h.bound_cards_afflicted_by_chains_this_turn
            },
            card_block_gains_this_turn: if enemy_side {
                0
            } else {
                h.unmovable_card_block_plays
                    .iter()
                    .enumerate()
                    .filter(|(i, x)| !h.unmovable_card_block_plays[..*i].contains(x))
                    .count()
            },
            lightning_channeled_this_combat: h.lightning_orbs_channeled_this_combat,
            cards_generated_this_combat: p.generated_cards_this_combat,
            cards_drawn_this_combat: c.cards_drawn,
            cards_exhausted_this_combat: h.cards_exhausted_this_combat,
            hp_loss_events_this_combat: h.unblocked_damage_received_this_combat,
            unblocked_hits_last_player_turn: public.hits_last_player_turn,
            unblocked_hits_this_turn: public.unblocked_total - public.unblocked_at_side_start,
            player_turn_number: c.turn_number(),
            melody_wah_this_turn: u8::from(sts2_core::fool::played_this_turn(c, CardTag::Wah)),
            melody_cho_this_turn: u8::from(sts2_core::fool::played_this_turn(c, CardTag::Cho)),
            melody_ki_this_turn: u8::from(sts2_core::fool::played_this_turn(c, CardTag::Ki)),
            arrow_capacity: has_arrows.then_some(slots),
            available_arrows: has_arrows.then(|| sts2_core::fool::available_arrow_count(c)),
        }
    });
    TypedPlayer {
        character: character.trim_start_matches("CHARACTER.").to_owned(),
        ascension: r.ascension_level,
        act: r.act_index,
        floor: super::floor(r),
        hp: c.map_or(r.current_hp, |c| c.player.current_hp),
        max_hp: c.map_or(r.max_hp, |c| c.player.max_hp),
        block: c.map_or(0, |c| c.player.block),
        gold: c.map_or(r.gold, |c| c.gold),
        energy: c.map(|c| c.player.energy),
        max_energy: c.map(|c| {
            sts2_core::combat_loop::effective_max_energy(c)
                + i32::from(c.turn_number() >= 3 && c.relics.owns(sts2_core::RelicKind::PaelsFlesh))
        }),
        stars: c.map(|c| i32::from(c.player.stars)),
        round: c.map(|c| c.round),
        capacity: r.max_potion_slots,
        free_travel: r.winged_boots_uses_remaining(),
        unlimited_travel: false,
        lost_hp_this_turn: c.map(|c| {
            c.combat_log.unblocked_damage_received_this_combat
                > c.combat_log.public_counts.hp_losses_at_side_start
        }),
        counters,
    }
}

fn push_powers_typed(
    rows: &mut Vec<crate::sim::typed::TypedEntity>,
    c: &CombatState,
    owner: &str,
    powers: &[PowerUid],
) {
    use crate::sim::typed::{TypedEntity, TypedPower};
    for &uid in powers {
        let Some(p) = c.powers.get_by_id(uid.0) else {
            continue;
        };
        let name = p.kind.python_name();
        let id = power_model_id(name);
        let def = &catalog()["powers"][&id];
        let mut row = TypedPower {
            content_id: id,
            owner_ref: owner.to_owned(),
            stacks: p.amount,
            counter: (def["counter"] == true).then_some(p.amount),
            saved_card: None,
            used: None,
            facing: None,
            count: None,
            remaining: None,
            stat_overrides: [None, None],
        };
        let counter = p.counter;
        match name {
            "NIGHTMARE" => {
                let saved = c
                    .combat_log
                    .nightmare_snapshots
                    .iter()
                    .find(|(id, _)| *id == uid)
                    .map(|(_, card)| {
                        ["CARD.", sts2_core::cards::card_model_entry(card.card_id)].concat()
                    });
                row.saved_card = Some(saved);
            }
            "MONOLOGUE" if counter != 0 => {
                row.stat_overrides[0] = Some(("StrengthApplied", f64::from(counter)));
                row.counter = Some(counter);
            }
            "SLOTH" => row.counter = Some(counter),
            "PANACHE" => {
                let n = if counter < 0 { 5 } else { counter };
                row.counter = Some(n);
                row.stat_overrides[0] = Some(("CardsLeft", f64::from(n)));
            }
            "ORBIT" => row.counter = Some(4 - counter % 4),
            "AUTOMATION" => row.counter = Some(10 - counter),
            "SHRINK" if p.amount < 0 => {
                row.counter = None;
            }
            "IMPALED" => {
                row.counter = Some(counter);
                row.stat_overrides[0] = Some(("HitCounter", f64::from(counter)));
            }
            "TORIC_TOUGHNESS" => {
                let val = c
                    .combat_log
                    .toric_block_values
                    .iter()
                    .find(|(u, _, _)| *u == uid)
                    .map_or(f64::from(counter), |(_, n, d)| *n as f64 / *d as f64);
                row.stat_overrides[0] = Some(("Block", val));
            }
            "CRIMSON_MANTLE" | "INFERNO" => {
                row.stat_overrides[0] = Some(("SelfDamage", f64::from(counter)));
            }
            "WITHERING_PRESENCE" => {
                row.stat_overrides[0] = Some(("CardsLeft", f64::from(p.amount - counter)));
                row.counter = Some(p.amount - counter);
            }
            "SLOW" => {
                row.counter = Some(counter * 10);
                row.stat_overrides[0] = Some(("DisplayAmount", f64::from(counter * 10)));
                row.stat_overrides[1] = Some(("SlowAmount", f64::from(counter)));
            }
            "SKITTISH" => row.used = Some(counter != 0),
            "CHAINS_OF_BINDING" => row.used = Some(c.combat_log.chains_bound_card_played_this_turn),
            "TENDER" => row.counter = Some(counter),
            "HARDENED_SHELL" => row.counter = Some((p.amount - counter).max(0)),
            "SURROUNDED" => {
                row.facing = Some(if counter == sts2_core::hooks::SURROUNDED_FACING_RIGHT {
                    "Right"
                } else {
                    "Left"
                });
            }
            "THIEVERY" => row.stat_overrides[0] = Some(("Gold", f64::from(counter))),
            "FERAL" => {
                row.counter = Some(
                    (p.amount - i32::from(c.combat_log.zero_cost_attacks_played_this_turn)).max(0),
                );
            }
            "DARK_EMBRACE" => row.count = Some(counter),
            "PALE_BLUE_DOT" => {
                row.counter = Some(
                    (5 - (c.combat_log.public_counts.finished.iter().sum::<u32>() as i32)).max(0),
                );
                row.used = Some(counter != 0);
            }
            "VOID_FORM" => row.remaining = Some((p.amount - counter).max(0)),
            "HELLRAISER" => {
                row.remaining = Some((CombatState::HELLRAISER_INFINITE_AUTO_PLAY_CAP - counter).max(0));
            }
            "ENCORE" => {
                let n = (p.amount - sts2_core::fool::fool(c).map_or(0, |f| f.encore_plays as i32))
                    .max(0);
                row.counter = Some(n);
                row.stat_overrides[0] = Some(("PlaysRemaining", f64::from(n)));
            }
            "ENNUI" => {
                row.counter = Some(counter);
                row.stat_overrides[0] = Some(("Cards", f64::from(counter)));
            }
            _ => {}
        }
        rows.push(TypedEntity::Power(row));
    }
}

fn push_orbs_typed(rows: &mut Vec<crate::sim::typed::TypedEntity>, c: &CombatState) {
    use crate::sim::typed::{TypedEntity, TypedOrb, TypedOrbSlots};
    rows.push(TypedEntity::OrbSlots(TypedOrbSlots {
        capacity: c.player.orbs.capacity,
    }));
    let focus = focus_bonus(c);
    let light = lightning_orb_bonus(c);
    for (i, orb) in c
        .player
        .orbs
        .slots
        .iter()
        .filter(|o| !o.is_empty())
        .enumerate()
    {
        let (content_id, passive, evoke) = match orb {
            Orb::Empty => continue,
            Orb::Lightning => (
                "ORB.LIGHTNING_ORB",
                focus_scaled(3, focus) + light,
                focus_scaled(8, focus) + light,
            ),
            Orb::Frost => ("ORB.FROST_ORB", focus_scaled(2, focus), focus_scaled(5, focus)),
            Orb::Plasma => ("ORB.PLASMA_ORB", 1, 2),
            Orb::Dark { stored } => ("ORB.DARK_ORB", focus_scaled(6, focus), stored + 6),
            Orb::Glass { current_passive } => (
                "ORB.GLASS_ORB",
                focus_scaled(*current_passive, focus),
                focus_scaled(*current_passive, focus) * 2,
            ),
        };
        rows.push(TypedEntity::Orb(TypedOrb {
            content_id,
            position: i,
            passive,
            evoke,
        }));
    }
}

fn push_creature_typed(
    rows: &mut Vec<crate::sim::typed::TypedEntity>,
    c: &CombatState,
    e: &Creature,
    position: Option<usize>,
    reference: &str,
) {
    use crate::sim::typed::{TypedEnemy, TypedEntity, TypedIntent, TypedSummon};
    let uid = CreatureUid(e.id);
    let class = super::privileged::canonical_monster_class(e.monster_id.0);
    let ident = format!("MONSTER.{}", super::privileged::model_entry(class));
    let no_numbers = e.is_beaten_sentinel();
    let shell = e
        .powers
        .iter()
        .filter_map(|id| c.powers.get_by_id(id.0))
        .any(|p| p.kind == sts2_core::PowerKind::HardenedShell && p.counter >= p.amount);
    let hp_display = if no_numbers {
        "InfiniteWithoutNumbers"
    } else if shell {
        "InfiniteWithNumbers"
    } else {
        "Normal"
    };
    let hp = (!no_numbers).then_some(e.current_hp);
    let max_hp = (!no_numbers).then_some(e.max_hp);
    if let Some(pos) = position {
        rows.push(TypedEntity::Enemy(TypedEnemy {
            reference: reference.to_owned(),
            content_id: ident.clone(),
            hp_display,
            hp,
            max_hp,
            block: e.block,
            known: true,
            position: pos,
            hits_from_player_this_turn: if c.side == sts2_core::Side::Player {
                c.count_player_powered_hits_on_target_this_turn(uid)
            } else {
                0
            },
            hits_from_allies_this_turn: c
                .combat_log
                .osty_powered_hits_by_target_this_turn
                .iter()
                .find(|(u, _)| *u == uid)
                .map_or(0, |(_, v)| *v),
        }));
    } else {
        rows.push(TypedEntity::Summon(TypedSummon {
            reference: reference.to_owned(),
            content_id: ident.clone(),
            hp_display,
            hp,
            max_hp,
            block: e.block,
            known: true,
        }));
    }
    let Some(mv) = e.ai.as_ref().and_then(|m| m.current_move_opt()) else {
        return;
    };
    let illusion = e
        .powers
        .iter()
        .filter_map(|uid| c.powers.get_by_id(uid.0))
        .any(|p| p.kind == sts2_core::PowerKind::Illusion && p.amount != 0);
    let static_slice: Option<&[&str]> = if e.current_hp <= 0 && illusion && class != "TestSubject" {
        Some(&["Heal"])
    } else if !(e.current_hp <= 0 && class == "TestSubject")
        && super::privileged::native_stun(class, mv.id)
    {
        Some(&["Stun"])
    } else {
        None
    };
    let mut emit_intent = |intent_name: &str| {
        let (damage, hits, total_damage) = if matches!(intent_name, "Attack" | "DeathBlow") {
            if let Some((dmg, h)) = sts2_core::combat_loop::effective_intent_of(c, e) {
                (Some(dmg), Some(i32::from(h)), Some(dmg * i32::from(h)))
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };
        rows.push(TypedEntity::Intent(TypedIntent {
            owner_ref: reference.to_owned(),
            intent: intent_name.to_owned(),
            damage,
            hits,
            total_damage,
        }));
    };
    if let Some(intents) = static_slice {
        for &intent_name in intents {
            emit_intent(intent_name);
        }
    } else {
        let key = if e.current_hp <= 0 && class == "TestSubject" {
            "RESPAWN_MOVE"
        } else {
            super::privileged::state_symbol(class, mv.id).unwrap_or(mv.id)
        };
        if let Some(intents) = catalog()["moves"][&ident][key].as_array() {
            for intent in intents {
                if let Some(intent_name) = intent.as_str() {
                    emit_intent(intent_name);
                }
            }
        }
    }
}

pub(super) fn public_rows_typed(
    game: &RunManager,
    character: &str,
) -> Vec<crate::sim::typed::TypedEntity> {
    if game.phase() == Phase::RunOver {
        return Vec::new();
    }
    let combat = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat);
    let mut rows = Vec::with_capacity(if combat.is_some() { 24 } else { 1 });
    rows.push(crate::sim::typed::TypedEntity::Player(player_typed(
        game, character, combat,
    )));
    if let Some(c) = combat {
        let player_powers = c.player_power_uids();
        let mut owners = vec![("player".to_string(), player_powers.as_slice())];
        for (uid, position) in public_creatures(c) {
            let Some(e) = c.creatures.iter().find(|e| e.id == uid.0) else {
                continue;
            };
            let reference = format!("creature:{}", owners.len());
            push_creature_typed(&mut rows, c, e, position, &reference);
            owners.push((reference, &e.powers));
        }
        push_orbs_typed(&mut rows, c);
        for (owner, powers) in owners {
            push_powers_typed(&mut rows, c, &owner, powers);
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use sts2_content::cards::v0111::card_pod_for;
    use sts2_core::{cards::CardId, GameVersion};

    #[test]
    fn nightmare_saved_card_emits_compact_content_id_or_unknown() {
        let mut combat = CombatState::default();
        let uid = PowerUid(std::num::NonZeroU32::new(42).unwrap());
        assert_eq!(nightmare_saved_card(&combat, uid), json!({"known": false}));

        let card = card_pod_for(CardId::StrikeSilent, false, GameVersion::default()).unwrap();
        combat.combat_log.nightmare_snapshots.push((uid, card));
        let saved = nightmare_saved_card(&combat, uid);
        let cid = saved
            .get("content_id")
            .and_then(Value::as_str)
            .expect("expected content_id string");
        assert!(cid.starts_with("CARD."), "unexpected content_id: {cid}");
        assert_eq!(saved.as_object().unwrap().len(), 1);
    }
}
