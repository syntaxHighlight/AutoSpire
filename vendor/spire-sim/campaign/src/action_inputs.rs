//! Instance bindings and the audited subset of attack previews for public-state-v7.
use serde_json::{json, Value};
use std::collections::HashMap;
use sts2_core::{
    cards::{card_model_entry, CardId, CardType},
    damage::compute_modified_damage,
    hooks::{modify_hp_lost, CreatureRef, HpLostCtx, ValueProps},
    potions::PotionTargetType,
    CombatState, CreatureUid, Phase,
};

mod deck_choices;
mod static_attacks;

#[derive(Copy, Clone)]
enum Hits {
    Fixed([i32; 2]),
    Calculated,
    Energy,
    Drill,
    Stars,
    Melody,
    Arrow,
    Unknown,
}
fn direct_selection_refs(c: &CombatState, deck_size: usize) -> Option<Value> {
    let choice = c.pending_choice.as_ref()?;
    let source = c
        .resolving_card
        .or_else(|| c.player.play.last().copied())
        .and_then(|uid| sts2_core::card_by_uid(&c.cards, uid))
        .map(|card| card.card_id)?;
    // The original selectors for these card effects use CardSelectorPrefs with Cancelable=false.
    if !matches!(
        source,
        CardId::Headbutt
            | CardId::Survivor
            | CardId::HiddenDaggers
            | CardId::Prepared
            | CardId::ThinkingAhead
            | CardId::WahKi
            | CardId::KiChant
            | CardId::Acrobatics
    ) {
        return None;
    }
    let mut refs = HashMap::new();
    let mut offset = deck_size;
    for (order_known, pile) in [
        (true, c.player.hand.as_slice()),
        (false, c.player.draw.as_slice()),
        (false, c.player.discard.as_slice()),
        (false, c.player.exhaust.as_slice()),
        (true, c.player.play.as_slice()),
    ] {
        let mut entries: Vec<_> = pile
            .iter()
            .map(|&uid| sts2_core::card_by_uid(&c.cards, uid))
            .collect::<Option<_>>()?;
        if !order_known {
            entries.sort_by_key(|card| card_model_entry(card.card_id));
        }
        for (i, &card) in entries.iter().enumerate() {
            // Equal-ID cards in unordered piles can sort by current cost, affliction, or a public history counter.
            // Leave their identity for the full entity builder, which sees those tie-breakers.
            if !order_known
                && ((i > 0 && entries[i - 1].card_id == card.card_id)
                    || entries
                        .get(i + 1)
                        .is_some_and(|next| next.card_id == card.card_id))
            {
                continue;
            }
            refs.insert(card.uid, format!("card:{}", offset + i));
        }
        offset += entries.len();
    }
    let mut options = Vec::new();
    for o in &choice.options {
        let uid = o.card_uid?;
        options.push((sts2_core::card_by_uid(&c.cards, uid)?, refs.get(&uid)?));
    }
    let by_option: Vec<_> = options.iter().map(|(_, r)| *r).collect();
    options.sort_by_key(|(card, _)| card_model_entry(card.card_id));
    for pair in options.windows(2) {
        if pair[0].0.card_id == pair[1].0.card_id {
            let mut other = *pair[1].0;
            other.uid = pair[0].0.uid;
            if other != *pair[0].0 {
                return None;
            }
        }
    }
    let bank: Vec<_> = options.iter().map(|(_, reference)| *reference).collect();
    Some(json!({"by_option":by_option,"bank":bank,"cancelable":false}))
}

pub(super) struct AttackPreviews<'a> {
    c: &'a CombatState,
    hooks: Option<CombatState>,
    enemies: Vec<CreatureUid>,
    enemy_refs: Vec<String>,
}

impl<'a> AttackPreviews<'a> {
    pub(super) fn new(c: &'a CombatState) -> Self {
        let enemies = c.active_enemy_uids();
        // CombatState.Creatures enumerates the player's side before its enemies.
        let allies = c
            .creatures
            .iter()
            .filter(|obj| !c.enemy_uids.contains(&CreatureUid(obj.id)))
            .count();
        let enemy_refs: Vec<_> = (0..enemies.len())
            .map(|i| format!("creature:{}", allies + i))
            .collect();
        Self {
            c,
            hooks: None,
            enemies: enemies.into_iter().collect(),
            enemy_refs,
        }
    }

    pub(super) fn for_card(&mut self, card: &sts2_core::cards::Card) -> Option<Value> {
        if card.card_type != CardType::Attack {
            return None;
        }
        let (calculated, count, arrow) = static_attacks::rules(card_model_entry(card.card_id))?;
        let c = self.c;
        // Many hands need enemy references but have no attack previews.
        let hooks = self.hooks.get_or_insert_with(|| c.clone());
        let uid = card.uid;
        let random = sts2_core::cards::effective_target_type(c, card)
            == sts2_core::cards::TargetType::Random;
        hooks.resolving_card = Some(uid);
        hooks.combat_log.pen_nib_attack_to_double = c.combat_log.pen_nib_attack_to_double;
        if hooks.combat_log.pen_nib_attack_to_double.is_none()
            && hooks.relics.iter().any(|r| {
                !r.is_melted
                    && r.kind == sts2_core::RelicKind::PenNib
                    && r.counter.rem_euclid(10) == 9
            })
        {
            hooks.combat_log.pen_nib_attack_to_double = Some(uid);
        }
        // These gameplay hooks use the played-card slot for C#'s explicit cardSource.
        // Keep the physical piles in c unchanged for calculated damage and hit variables.
        hooks.player.play.push(uid);
        let mut previews = Vec::new();
        let mut complete = true;
        for (&target, reference) in self.enemies.iter().zip(&self.enemy_refs) {
            if !c.is_hittable_enemy(target) {
                continue;
            }
            let enemy = c
                .creatures
                .iter()
                .find(|obj| obj.id == target.0)
                .expect("active enemy");
            let has = |kind| {
                enemy
                    .powers
                    .iter()
                    .any(|pid| c.powers.iter().any(|p| p.id == pid.0 && p.kind == kind))
            };
            let can_shoot = !card.tags.contains(sts2_core::cards::CardTag::Shoot)
                || sts2_core::fool::available_arrow_count(c) > 0;
            let unavailable = !can_shoot
                || (card.card_id == CardId::Nail && !has(sts2_core::PowerKind::Impaled))
                || (card.card_id == CardId::PactsEnd && c.player.exhaust.len() < 3);
            let live = sts2_content::cards::live::live_attack(c, uid, target);
            let (shown, hits) = if unavailable || (live.is_none() && card.card_id.is_osty_attack())
            {
                (0, Some(0))
            } else if let Some(live) = live {
                let calc = if card.card_id == CardId::TheTower {
                    Some(i32::from(c.total_floor) * (1 + i32::from(card.upgraded)))
                } else if card.card_id == CardId::FiendFire {
                    // CalculatedHits counts all other cards in the physical hand.
                    Some(c.player.hand.iter().filter(|&&other| other != uid).count() as i32)
                } else if card.card_id == CardId::MelodicShot {
                    Some(1 + sts2_core::fool::melodies_this_turn(c))
                } else if calculated || matches!(count, Hits::Calculated) {
                    sts2_content::cards::preview::calculated_value(c, card, Some(target))
                } else {
                    None
                };
                if (calculated || matches!(count, Hits::Calculated)) && calc.is_none() {
                    complete = false;
                    break;
                }
                let props = if arrow {
                    ValueProps(ValueProps::MOVE.0 | ValueProps::FROM_ARROW.0)
                } else {
                    ValueProps::MOVE
                };
                let base = if card.card_id == CardId::TheTower {
                    calc.expect("The Tower live base")
                } else {
                    live.base
                };
                let damage = compute_modified_damage(
                    hooks,
                    live.dealer,
                    target,
                    base,
                    props,
                    Some(card.card_id),
                );
                let blocked = damage.min(enemy.block);
                let shown = blocked
                    + modify_hp_lost(
                        hooks,
                        damage - blocked,
                        &HpLostCtx {
                            dealer: CreatureRef::Player,
                            target: CreatureRef::Enemy(target),
                            props,
                        },
                    );
                let modify_x = |x| sts2_core::relic_effects::dispatch_modify_x_value(c, x);
                let mut hits = match count {
                    Hits::Calculated => calc,
                    Hits::Fixed(n) => Some(n[usize::from(card.upgraded)]),
                    Hits::Stars => Some(modify_x(i32::from(c.player.stars))),
                    Hits::Energy => Some(modify_x(c.player.energy)),
                    Hits::Drill => {
                        let x = modify_x(c.player.energy);
                        Some(if x >= 4 { 2 * x } else { x })
                    }
                    Hits::Melody => Some(
                        1 + i32::from(
                            [
                                sts2_core::cards::CardTag::Ki,
                                sts2_core::cards::CardTag::Cho,
                            ]
                            .iter()
                            .any(|t| sts2_core::fool::played_this_turn(c, *t)),
                        ),
                    ),
                    Hits::Arrow => Some(1),
                    Hits::Unknown => None,
                };
                if card.card_id == CardId::Dismantle && !has(sts2_core::PowerKind::Vulnerable)
                    || card.card_id == CardId::Spite && c.combat_log.hp_lost_this_turn == 0
                {
                    hits = Some(1);
                }
                if card.card_id == CardId::MadScience {
                    let (_, rider) =
                        sts2_content::cards::colorless::helpers::mad_science_variant_of(card);
                    if format!("{rider:?}") == "Violence" {
                        hits = Some(3);
                    }
                }
                // HitCountVar and CalculatedHitCountVar both delegate their UI value to the
                // original attack-count hook. The kernel calculated_value above gives a raw count.
                hits = hits.map(|n| {
                    sts2_core::card_effects::modify_attack_hit_count(c, Some(CardType::Attack), n)
                });
                (shown, hits)
            } else {
                complete = false;
                break;
            };
            previews.push(json!({"damage":shown,"hits":hits,"scope":"before_block",
                "hit_scope":if random {"if_hit"} else {"guaranteed"}, "target_refs":[reference]}));
        }
        hooks.player.play.pop();
        complete.then_some(Value::Array(previews))
    }
}

pub(super) fn automatic_pile_card(card: &sts2_core::cards::Card) -> bool {
    static_attacks::automatic(card_model_entry(card.card_id))
}

pub struct HandBinding {
    pub reference: String,
    pub card_type: CardType,
    pub target_type: sts2_core::cards::TargetType,
    pub public_previews: Option<Vec<Value>>,
}

#[derive(Default)]
pub struct Bindings {
    pub hand: Vec<HandBinding>,
    pub enemy_refs: Vec<String>,
    pub potion_targets: Vec<(u8, &'static str)>,
    pub selection: Option<Value>,
}

fn combat_bindings(c: &CombatState, deck_size: usize) -> Bindings {
    let mut previews = AttackPreviews::new(c);
    let mut cards = Vec::with_capacity(c.player.hand.len());
    for (pos, &uid) in c.player.hand.iter().enumerate() {
        let card = sts2_core::card_by_uid(&c.cards, uid).expect("hand card must exist");
        cards.push(HandBinding {
            reference: format!("card:{}", deck_size + pos),
            card_type: card.card_type,
            target_type: sts2_core::cards::effective_target_type(c, card),
            public_previews: previews.for_card(card).map(|row| {
                let Value::Array(items) = row else {
                    unreachable!()
                };
                items
            }),
        });
    }
    let mut potion_targets = Vec::new();
    for (ordinal, &potion) in c.player.potions.iter().enumerate() {
        let slot = c
            .player
            .potion_slot_indices
            .get(ordinal)
            .copied()
            .unwrap_or(ordinal as u8);
        let target = match sts2_content::potions::all::spec_for(potion).target_type {
            PotionTargetType::Self_ | PotionTargetType::AnyPlayer => "Self",
            PotionTargetType::AnyEnemy => "AnyEnemy",
            PotionTargetType::AllEnemies => "AllEnemies",
        };
        potion_targets.push((slot, target));
    }
    let selection = c.pending_choice.as_ref().map(|prompt| {
        let mut s = direct_selection_refs(c,deck_size).unwrap_or_else(||json!({"cancelable":false}));
        let rows:Vec<_> = prompt.options.iter().map(|o|json!({"id":format!("CARD.{}",card_model_entry(o.card_id)),
             "upgraded":o.upgraded,"uid":o.card_uid.map(|u|u.0.get()),"source":format!("{:?}",o.source_pile)})).collect();
        s["instances"] = Value::Array(rows);
        s["kind"]=json!(format!("{:?}",prompt.kind));
        s["source_card"] = json!(c.resolving_card.or_else(|| c.player.play.last().copied()).and_then(|uid|sts2_core::card_by_uid(&c.cards,uid)).map(|card|card_model_entry(card.card_id)));
        s["minimum"] = json!(prompt.min_select);
        s["maximum"] = json!(prompt.max_select);
        s
    });
    Bindings {
        hand: cards,
        enemy_refs: previews.enemy_refs,
        potion_targets,
        selection,
    }
}

pub fn bindings(campaign: &crate::Campaign, deck_size: usize) -> Bindings {
    let game = &campaign.game;
    match (game.phase(), game.combat.as_ref()) {
        (Phase::Combat, Some(c)) => {
            let mut bindings = combat_bindings(c, deck_size);
            if let Some(selection) = bindings.selection.as_mut().and_then(Value::as_object_mut) {
                let picked: Vec<_> =
                    if let Some(sts2_core::RunAction::CombatResolveChoice { option: Some(i) }) =
                        campaign.selected
                    {
                        vec![i]
                    } else {
                        campaign
                            .combat_selected
                            .iter()
                            .map(|&i| usize::from(i))
                            .collect()
                    };
                selection.insert("picked".into(), json!(picked));
            }
            bindings
        }
        _ => Bindings {
            selection: deck_choices::noncombat(campaign),
            ..Bindings::default()
        },
    }
}

pub fn for_game(campaign: &crate::Campaign) -> Value {
    let deck_size = campaign.visible_deck(|_| Value::Null).len();
    let bindings = bindings(campaign, deck_size);
    let mut out = json!({"selection": bindings.selection});
    if campaign.game.phase() == Phase::Combat && campaign.game.combat.is_some() {
        out["hand"] = Value::Array(
            bindings
                .hand
                .into_iter()
                .enumerate()
                .map(|(position, card)| {
                    let mut row = json!({
                        "ref":card.reference,"entity_type":"card","zone":"hand","position":position,
                        "card_type":format!("{:?}",card.card_type),
                        "target_type":if card.target_type == sts2_core::cards::TargetType::Random {
                            "RandomEnemy".into()
                        } else { format!("{:?}", card.target_type) }
                    });
                    if let Some(values) = card.public_previews {
                        row["public_previews"] = Value::Array(values);
                    }
                    row
                })
                .collect(),
        );
        out["enemy_refs"] = json!(bindings.enemy_refs);
        out["potion_targets"] = Value::Array(
            bindings
                .potion_targets
                .into_iter()
                .map(|(slot, target)| json!({"slot":slot,"target_type":target}))
                .collect(),
        );
    }
    out
}
