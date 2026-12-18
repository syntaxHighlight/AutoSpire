pub(crate) mod saved;
#[path = "block_properties.rs"]
mod block_properties;
use serde_json::{json, Value};
use sts2_content::cards::{spec_index::card_is_removable_instance, v0111::card_pod_for};
use sts2_core::{
    card_effects as kw,
    cards::{card_model_entry, Card},
    GameVersion,
};

pub fn instance(c: &Card, version: GameVersion) -> Value {
    let base = card_pod_for(c.card_id, c.upgraded, version);
    let keywords = [
        ("Eternal", !card_is_removable_instance(c)),
        ("Ethereal", kw::card_ethereal_inst(c)),
        ("Exhaust", kw::card_exhausts_inst(c)),
        ("Innate", kw::card_innate_inst(c)),
        ("Retain", kw::card_retain_inst(c)),
        ("Sly", kw::card_sly_in(c.card_id, version)),
        ("Unplayable", kw::card_unplayable_inst(c)),
    ]
    .into_iter()
    .filter_map(|(name, active)| active.then_some(name))
    .collect::<Vec<_>>();
    let enchantments = c
        .enchantments
        .iter()
        .map(|(id, amount)| json!([format!("ENCHANTMENT.{}", id.python_name()), amount]))
        .collect::<Vec<_>>();
    let mad_science = (c.card_id == sts2_core::cards::CardId::MadScience).then(|| {
        let (kind, rider) = sts2_content::cards::colorless::helpers::mad_science_variant_of(c);
        json!([format!("{kind:?}"), format!("{rider:?}")])
    });
    let remaining_combats = (c.card_id == sts2_core::cards::CardId::Guilty).then(|| {
        sts2_core::runstate::GUILTY_MAX_COMBATS - c.combat_var(sts2_core::cards::VarKey::Generic)
    });
    json!({
        "remaining_combats":remaining_combats, "mad_science":mad_science, "id": format!("CARD.{}", card_model_entry(c.card_id)), "level": c.upgrade_level(),
        "cost_delta":base.as_ref().map(|b| i32::from(c.local_cost()) - i32::from(b.local_cost())), "keywords": keywords,
        "damage_delta": base.as_ref().map(|b| c.base_damage-b.base_damage),
        "block_delta": base.as_ref().map(|b| c.base_block-b.base_block),
        "enchantments": enchantments,
        "affliction": c.affliction.map(|a| json!([format!("AFFLICTION.{:?}", a.kind).to_uppercase(),a.stacks])),
        "base_replays":c.base_replay_count
    })
}

use sts2_core::cards::{CardId, VarKey};
use sts2_core::energy_cost::CostExpiry;
use sts2_core::hooks::{self, BlockCtx, CreatureRef, ValueProps};
use sts2_core::CombatState;

fn modifiers(card: &Card) -> Vec<Value> {
    let energy = card.cost.mods();
    let stars = card.cost.star_mods();
    energy
        .into_iter()
        .map(|value| ("energy", value))
        .chain(stars.into_iter().map(|value| ("stars", value)))
        .map(|(scope, value)| {
            let expiration = match value.expiry() {
                CostExpiry::Combat => "EndOfCombat",
                CostExpiry::Turn => "EndOfTurn",
                CostExpiry::Played => "WhenPlayed",
                CostExpiry::TurnOrPlayed => "EndOfTurn, WhenPlayed",
            };
            json!([
                scope,
                value.amount(),
                if value.is_absolute() {
                    "Absolute"
                } else {
                    "Relative"
                },
                expiration,
                value.is_reduce_only()
            ])
        })
        .collect()
}

fn combat_instance(state: &CombatState, card: &Card, zone: &str, automatic: bool) -> Value {
    let mut row = instance(card, state.game_version);
    let preview = (zone == "hand" || zone == "play" || card.card_id == CardId::IAmInvincible)
        .then(|| sts2_core::fool::stretch_preview_state(state, card.uid))
        .flatten();
    let block_state = preview.as_ref().unwrap_or(state);
    let block = |amount, props| {
        hooks::modify_block(
            block_state,
            amount,
            &BlockCtx {
                target: CreatureRef::Player,
                props,
                card_source: Some(card.uid),
            },
        )
    };
    let printed_block =
        block_properties::printed_block(card_model_entry(card.card_id), card.upgraded);
    let (mut block_basis, mut props) = printed_block
        .map(|(amount, bits)| {
            (
                amount + row["block_delta"].as_i64().unwrap_or(0) as i32,
                ValueProps(bits),
            )
        })
        .unwrap_or((card.base_block, ValueProps::MOVE));
    if card.card_id == CardId::Entrench {
        block_basis = state.player.block;
        props = props.union(ValueProps::UNPOWERED);
    }
    if card.card_id == CardId::SovereignBlade {
        block_basis = state.player_power_amount(sts2_core::PowerKind::Parry);
    }
    let displayed_block = if automatic && printed_block.is_some() {
        block(block_basis, props)
    } else if card.card_id == CardId::BoneShards && !state.living_own_osty() {
        0
    } else {
        sts2_content::cards::preview::calculated_block(state, card, None)
            .unwrap_or_else(|| block(block_basis, props))
    };
    let adroit = card
        .enchantments
        .iter()
        .find(|(key, _)| key.python_name() == "ADROIT")
        .map(|(_, amount)| block(i32::from(amount), ValueProps::MOVE).max(0));
    let resolved = if card.is_x_cost() {
        card.energy_spent
    } else {
        hooks::effective_card_cost_inst(state, card, card.uid).max(0)
    };
    let deck_link = state
        .deck_link
        .and_then(|link| link.deck_index_of(card.uid));
    let replay_bonus = sts2_core::enchantment_hooks::enchant_play_count_bonus(card);
    let used = card.combat_var(VarKey::EnchantmentUsed);
    let plays = matches!(
        card.card_id,
        CardId::Fetch | CardId::Bolas | CardId::ThrummingHatchet
    )
    .then(|| {
        state.combat_log.event_log.watched_counts(
            card.uid,
            state.round,
            state.side,
            state.turn_number(),
        )
    });
    // Use the same dynamic Shiv targeting as legal play and resolution.
    let all_enemies_override = match card.card_id {
        CardId::Shiv => sts2_core::cards::shiv_hits_all_enemies(state),
        CardId::SovereignBlade => state.player_power_amount(sts2_core::PowerKind::SeekingEdge) > 0,
        _ => false,
    };
    row["uid"] = json!(card.uid.get());
    row["live"] = json!({
        "ethereal":sts2_core::combat_loop::card_is_ethereal_at_play(state,card),
        "star_free":card.combat_var(VarKey::StarCostFreeThisTurn) != 0 || card.combat_var(VarKey::StarCostFreeThisCombat) != 0,
        "extra_damage":if card.card_id == CardId::Wither {3*card.combat_var(VarKey::WitherFakeUpgradeLevel)} else {card.combat_var(VarKey::RampageDamage)},
        "all_enemies_override":all_enemies_override,
        "generated":deck_link.is_none(),"replays":card.base_replay_count + replay_bonus, "enchantment_used":used != 0,
        "cost":resolved, "retain":kw::card_retain_inst(card) || state.player.retain_this_turn.contains(&card.uid),
        "exhaust_on_next_play":card.combat_var(VarKey::ExhaustOnNextPlay) != 0,
        "sly_keyword":state.player.sly_this_combat.contains(&card.uid) || state.player.sly_this_turn.contains(&card.uid),
        "modifiers":modifiers(card), "displayed_block":displayed_block, "enchantment_block":adroit,
        "instance_plays":plays, "remaining_replays":(zone == "play").then(|| state.combat_log.event_log.remaining_replays(card.uid)).flatten()
    });
    row
}

pub fn combat_piles(game: &sts2_core::RunManager) -> Value {
    if game.phase() != sts2_core::Phase::Combat {
        return json!({});
    }
    let Some(c) = &game.combat else {
        return json!({});
    };
    let mut result = serde_json::Map::new();
    let has_automatic = [
        sts2_core::PowerKind::Simpleton,
        sts2_core::PowerKind::Stampede,
    ]
    .into_iter()
    .any(|kind| c.player_power_amount(kind) > 0);
    let mut previews = has_automatic.then(|| crate::action_inputs::AttackPreviews::new(c));
    for (zone, pile) in [
        ("hand", c.player.hand.as_slice()),
        ("draw_pile", c.player.draw.as_slice()),
        ("discard_pile", c.player.discard.as_slice()),
        ("exhaust_pile", c.player.exhaust.as_slice()),
        ("play", c.player.play.as_slice()),
    ] {
        if zone == "play" && pile.is_empty() {
            continue;
        }
        let rows = pile
            .iter()
            .map(|&uid| {
                let card = sts2_core::card_by_uid(&c.cards, uid).expect("pile card");
                let automatic = has_automatic
                    && matches!(zone, "draw_pile" | "discard_pile")
                    && crate::action_inputs::automatic_pile_card(card);
                let mut row = combat_instance(c, card, zone, automatic);
                if automatic {
                    row["live"]["automatic_pile_preview"] = json!(true);
                    if let Some(attacks) = previews.as_mut().and_then(|p| p.for_card(card)) {
                        row["live"]["pile_attack_previews"] = attacks;
                    }
                }
                row
            })
            .collect::<Vec<_>>();
        result.insert(zone.into(), Value::Array(rows));
    }
    if !c.player.play.is_empty() {
        let participants = crate::actors_public::public_creatures(c);
        let targets: Vec<_> = c
            .combat_log
            .event_log
            .resolving_targets()
            .filter(|(card, _)| c.player.play.contains(card))
            .filter_map(|(card, target)| {
                let reference = if Some(target) == c.player.creature_uid {
                    "player".into()
                } else {
                    format!(
                        "creature:{}",
                        participants.iter().position(|&(uid, _)| uid == target)? + 1
                    )
                };
                Some(json!([card.get(), reference]))
            })
            .collect();
        result.insert("targets".into(), json!(targets));
    }
    Value::Object(result)
}
