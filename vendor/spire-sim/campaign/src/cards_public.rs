#[path = "block_properties.rs"]
mod block_properties;
pub(crate) mod saved;
use serde_json::{json, Value};
use sts2_content::cards::{spec_index::card_is_removable_instance, v0111::card_pod_for};
use sts2_core::{
    card_effects as kw,
    cards::{card_model_entry, Card, CardId, CardType, VarKey},
    energy_cost::CostExpiry,
    hooks::{self, BlockCtx, CreatureRef, ValueProps},
    CombatState, GameVersion, RunManager,
};

pub struct CardInstance {
    pub id: String,
    pub level: u8,
    pub cost_delta: Option<i32>,
    pub damage_delta: Option<i32>,
    pub block_delta: Option<i32>,
    pub keywords: Vec<String>,
    pub enchantments: Vec<(String, i32)>,
    pub affliction: Option<(String, i32)>,
    pub base_replays: i32,
    pub mad_science: Option<(String, String)>,
    pub remaining_combats: Option<i32>,
}

pub type CostModifier = (String, i32, String, String, bool);

pub struct LiveCard {
    pub ethereal: bool,
    pub star_free: bool,
    pub extra_damage: i32,
    pub all_enemies_override: bool,
    pub generated: bool,
    pub replays: i32,
    pub enchantment_used: bool,
    pub cost: i32,
    pub retain: bool,
    pub exhaust_on_next_play: bool,
    pub sly_keyword: bool,
    pub modifiers: Vec<CostModifier>,
    pub displayed_block: i32,
    pub enchantment_block: Option<i32>,
    pub instance_plays: Option<(usize, usize)>,
    pub remaining_replays: Option<i32>,
    pub automatic_pile_preview: bool,
    // Already in the public entity format. Forward the owned array unchanged.
    pub pile_attack_previews: Option<Value>,
}

pub struct TrainingCard {
    pub uid: u64,
    pub instance: CardInstance,
    pub live: LiveCard,
}

#[derive(Default)]
pub struct TrainingPiles {
    pub zones: Vec<(&'static str, Vec<TrainingCard>)>,
    pub targets: Vec<(u64, String)>,
}

fn card_instance(c: &Card, version: GameVersion) -> CardInstance {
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
    .filter_map(|(name, active)| active.then(|| name.to_owned()))
    .collect::<Vec<_>>();
    let enchantments = c
        .enchantments
        .iter()
        .map(|(id, amount)| (format!("ENCHANTMENT.{}", id.python_name()), amount))
        .collect::<Vec<_>>();
    let mad_science = (c.card_id == sts2_core::cards::CardId::MadScience).then(|| {
        let (kind, rider) = sts2_content::cards::colorless::helpers::mad_science_variant_of(c);
        (format!("{kind:?}"), format!("{rider:?}"))
    });
    let remaining_combats = (c.card_id == sts2_core::cards::CardId::Guilty).then(|| {
        sts2_core::runstate::GUILTY_MAX_COMBATS - c.combat_var(sts2_core::cards::VarKey::Generic)
    });
    CardInstance {
        id: ["CARD.", card_model_entry(c.card_id)].concat(),
        level: c.upgrade_level(),
        cost_delta: base.as_ref().map(|b| c.local_cost() - b.local_cost()),
        damage_delta: base.as_ref().map(|b| c.base_damage - b.base_damage),
        block_delta: base.as_ref().map(|b| c.base_block - b.base_block),
        keywords,
        enchantments,
        affliction: c
            .affliction
            .map(|a| (format!("AFFLICTION.{:?}", a.kind).to_uppercase(), a.stacks)),
        base_replays: c.base_replay_count,
        mad_science,
        remaining_combats,
    }
}

impl CardInstance {
    fn diagnostic(&self) -> Value {
        json!({
            "id": self.id, "level": self.level, "cost_delta": self.cost_delta,
            "damage_delta": self.damage_delta, "block_delta": self.block_delta,
            "keywords": self.keywords, "enchantments": self.enchantments,
            "affliction": self.affliction, "base_replays": self.base_replays,
            "mad_science": self.mad_science, "remaining_combats": self.remaining_combats,
        })
    }
}

pub fn instance(c: &Card, version: GameVersion) -> Value {
    card_instance(c, version).diagnostic()
}

fn modifiers(card: &Card) -> Vec<CostModifier> {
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
            (
                scope.to_owned(),
                value.amount(),
                if value.is_absolute() {
                    "Absolute"
                } else {
                    "Relative"
                }
                .to_owned(),
                expiration.to_owned(),
                value.is_reduce_only(),
            )
        })
        .collect()
}

fn combat_instance(state: &CombatState, card: &Card, zone: &str, automatic: bool) -> TrainingCard {
    let instance = card_instance(card, state.game_version);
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
        .map(|(amount, bits)| (amount + instance.block_delta.unwrap_or(0), ValueProps(bits)))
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
    let live = LiveCard {
        ethereal: sts2_core::combat_loop::card_is_ethereal_at_play(state, card),
        star_free: card.combat_var(VarKey::StarCostFreeThisTurn) != 0
            || card.combat_var(VarKey::StarCostFreeThisCombat) != 0,
        extra_damage: if card.card_id == CardId::Wither {
            3 * card.combat_var(VarKey::WitherFakeUpgradeLevel)
        } else {
            card.combat_var(VarKey::RampageDamage)
        },
        all_enemies_override,
        generated: deck_link.is_none(),
        replays: card.base_replay_count + replay_bonus,
        enchantment_used: used != 0,
        cost: resolved,
        retain: kw::card_retain_inst(card) || state.player.retain_this_turn.contains(&card.uid),
        exhaust_on_next_play: card.combat_var(VarKey::ExhaustOnNextPlay) != 0,
        sly_keyword: state.player.sly_this_combat.contains(&card.uid)
            || state.player.sly_this_turn.contains(&card.uid),
        modifiers: modifiers(card),
        displayed_block,
        enchantment_block: adroit,
        instance_plays: plays,
        remaining_replays: (zone == "play")
            .then(|| state.combat_log.event_log.remaining_replays(card.uid))
            .flatten(),
        automatic_pile_preview: automatic,
        pile_attack_previews: None,
    };
    TrainingCard {
        uid: card.uid.get().into(),
        instance,
        live,
    }
}

pub fn training_piles(game: &RunManager) -> TrainingPiles {
    if game.phase() != sts2_core::Phase::Combat {
        return TrainingPiles::default();
    }
    let Some(c) = &game.combat else {
        return TrainingPiles::default();
    };
    let mut zones = Vec::with_capacity(5);
    let has_automatic = [
        sts2_core::PowerKind::Simpleton,
        sts2_core::PowerKind::Stampede,
    ]
    .into_iter()
    .any(|kind| c.player_power_amount(kind) > 0);
    // AttackPreviews clones the whole combat. Automatic block previews do not
    // use that copy, and many combat piles contain no eligible attacks.
    let mut previews = None;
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
                if automatic && card.card_type == CardType::Attack {
                    row.live.pile_attack_previews = previews
                        .get_or_insert_with(|| crate::action_inputs::AttackPreviews::new(c))
                        .for_card(card);
                }
                row
            })
            .collect::<Vec<_>>();
        zones.push((zone, rows));
    }
    let mut targets = Vec::new();
    if !c.player.play.is_empty() {
        let participants = crate::actors_public::public_creatures(c);
        targets = c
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
                Some((u64::from(card.get()), reference))
            })
            .collect();
    }
    TrainingPiles { zones, targets }
}

impl TrainingCard {
    fn diagnostic(self) -> Value {
        let mut row = self.instance.diagnostic();
        let live = self.live;
        row["uid"] = self.uid.into();
        row["live"] = json!({
            "ethereal": live.ethereal, "star_free": live.star_free,
            "extra_damage": live.extra_damage, "all_enemies_override": live.all_enemies_override,
            "generated": live.generated, "replays": live.replays,
            "enchantment_used": live.enchantment_used, "cost": live.cost, "retain": live.retain,
            "exhaust_on_next_play": live.exhaust_on_next_play, "sly_keyword": live.sly_keyword,
            "modifiers": live.modifiers, "displayed_block": live.displayed_block,
            "enchantment_block": live.enchantment_block, "instance_plays": live.instance_plays,
            "remaining_replays": live.remaining_replays,
        });
        if live.automatic_pile_preview {
            row["live"]["automatic_pile_preview"] = true.into();
            if let Some(attacks) = live.pile_attack_previews {
                row["live"]["pile_attack_previews"] = attacks;
            }
        }
        row
    }
}

pub fn combat_piles(game: &RunManager) -> Value {
    let piles = training_piles(game);
    let mut result = serde_json::Map::new();
    for (zone, cards) in piles.zones {
        let rows = cards.into_iter().map(TrainingCard::diagnostic).collect();
        result.insert(zone.into(), Value::Array(rows));
    }
    if result.contains_key("play") {
        result.insert("targets".into(), json!(piles.targets));
    }
    Value::Object(result)
}
