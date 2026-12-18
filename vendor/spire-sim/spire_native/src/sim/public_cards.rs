use crate::sim::catalogs;
use serde_json::{json, Map, Value};
use spire_campaign::{
    cards_public::{CardInstance, LiveCard, TrainingPiles},
    training::HandBinding,
};
use std::collections::HashMap;

pub const SELECTION_FIELDS: &[&str] = &[
    "entity_type",
    "content_id",
    "cost",
    "card_type",
    "rarity",
    "upgraded",
    "upgrade_level",
    "x_cost",
    "star_cost",
    "base_star_cost",
    "stars_x",
    "retain",
    "exhaust_on_next_play",
    "rider_effect",
    "keywords",
    "stats",
    "enchantment",
    "enchantment_amount",
    "affliction",
    "affliction_amount",
    "target_type",
    "effect_coverage",
    "semantic_program",
    "turn_end_in_hand",
    "card_family",
    "melodies",
];

const EXTRA_PILE_FIELDS: &[&str] = &[
    "growth_scope",
    "enchantment_status",
    "replay_count",
    "displayed_block",
    "enchantment_block",
    "modifiers",
    "instance_plays_this_turn",
    "instance_plays_last_player_turn",
    "remaining_replays",
    "resolving_post_play",
];

const SEMANTIC_PROGRAM_FIELDS: &[&str] = &["kind", "op", "content_id", "coverage"];
const MODIFIER_FIELDS: &[&str] = &[
    "scope",
    "amount",
    "mode",
    "valid_until",
    "reduce_only",
    "step_index",
];

fn write_ordered_obj<S: AsRef<str>>(out: &mut Vec<u8>, obj: &Map<String, Value>, order: &[S]) {
    out.push(b'{');
    let mut first = true;
    let mut field = |key: &str, value: &Value| {
        if !first {
            out.push(b',');
        }
        first = false;
        serde_json::to_writer(&mut *out, key).unwrap();
        out.push(b':');
        serde_json::to_writer(&mut *out, value).unwrap();
    };
    for key in order {
        if let Some(value) = obj.get(key.as_ref()) {
            field(key.as_ref(), value);
        }
    }
    for (key, value) in obj {
        if !order.iter().any(|k| k.as_ref() == key) {
            field(key, value);
        }
    }
    out.push(b'}');
}

fn write_card_field(out: &mut Vec<u8>, key: &str, val: &Value, stats_order: &[String]) {
    match key {
        "semantic_program" => {
            if let Some(m) = val.as_object() {
                write_ordered_obj(out, m, SEMANTIC_PROGRAM_FIELDS);
            } else {
                serde_json::to_writer(&mut *out, val).unwrap();
            }
        }
        "stats" => {
            if let Some(m) = val.as_object() {
                write_ordered_obj(out, m, stats_order);
            } else {
                serde_json::to_writer(&mut *out, val).unwrap();
            }
        }
        "modifiers" => {
            if let Some(arr) = val.as_array() {
                out.push(b'[');
                for (idx, item) in arr.iter().enumerate() {
                    if idx > 0 {
                        out.push(b',');
                    }
                    if let Some(m) = item.as_object() {
                        write_ordered_obj(out, m, MODIFIER_FIELDS);
                    } else {
                        serde_json::to_writer(&mut *out, item).unwrap();
                    }
                }
                out.push(b']');
            } else {
                serde_json::to_writer(&mut *out, val).unwrap();
            }
        }
        _ => serde_json::to_writer(&mut *out, val).unwrap(),
    }
}

pub fn selection_sort_key(face: &Map<String, Value>) -> String {
    let cid = face
        .get("content_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let upg = usize::from(
        face.get("upgraded")
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
    );
    let empty: Vec<String> = Vec::new();
    let stats_order = catalogs()
        .cards
        .get(cid)
        .map(|forms| forms[upg].stats_key_order.as_slice())
        .unwrap_or(&empty);
    let mut out = Vec::with_capacity(768);
    out.push(b'{');
    let mut first = true;
    for &k in SELECTION_FIELDS {
        if let Some(v) = face.get(k) {
            if !first {
                out.push(b',');
            }
            first = false;
            serde_json::to_writer(&mut out, k).unwrap();
            out.push(b':');
            write_card_field(&mut out, k, v, stats_order);
        }
    }
    out.push(b'}');
    String::from_utf8(out).unwrap()
}

pub fn pile_sort_key(face: &Map<String, Value>, stats_order: &[String]) -> Vec<u8> {
    let mut out = Vec::with_capacity(768);
    out.push(b'{');
    let mut first = true;
    for &k in SELECTION_FIELDS.iter().chain(EXTRA_PILE_FIELDS.iter()) {
        if let Some(v) = face.get(k) {
            if !first {
                out.push(b',');
            }
            first = false;
            serde_json::to_writer(&mut out, k).unwrap();
            out.push(b':');
            write_card_field(&mut out, k, v, stats_order);
        }
    }
    for (k, v) in face {
        if !SELECTION_FIELDS.contains(&k.as_str()) && !EXTRA_PILE_FIELDS.contains(&k.as_str()) {
            if !first {
                out.push(b',');
            }
            first = false;
            serde_json::to_writer(&mut out, k).unwrap();
            out.push(b':');
            write_card_field(&mut out, k, v, stats_order);
        }
    }
    out.push(b'}');
    out
}

// Only the diagnostic packet and the infrequently changed deck use these readers.
// Training passes the same fields directly from the campaign.
fn read<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T, String> {
    T::deserialize(value).map_err(|e| e.to_string())
}

fn packet_instance(row: &Value) -> Result<CardInstance, String> {
    Ok(CardInstance {
        id: row["id"].as_str().ok_or("Missing card id")?.to_owned(),
        level: read(&row["level"])?,
        cost_delta: read(&row["cost_delta"])?,
        damage_delta: read(&row["damage_delta"])?,
        block_delta: read(&row["block_delta"])?,
        keywords: read(&row["keywords"])?,
        enchantments: read(&row["enchantments"])?,
        affliction: read(&row["affliction"])?,
        base_replays: read(&row["base_replays"])?,
        mad_science: read(&row["mad_science"])?,
        remaining_combats: read(&row["remaining_combats"])?,
    })
}

fn packet_live(row: &Value) -> Result<LiveCard, String> {
    Ok(LiveCard {
        ethereal: read(&row["ethereal"])?,
        star_free: read(&row["star_free"])?,
        extra_damage: read(&row["extra_damage"])?,
        all_enemies_override: read(&row["all_enemies_override"])?,
        generated: read(&row["generated"])?,
        replays: read(&row["replays"])?,
        enchantment_used: read(&row["enchantment_used"])?,
        cost: read(&row["cost"])?,
        retain: read(&row["retain"])?,
        exhaust_on_next_play: read(&row["exhaust_on_next_play"])?,
        sly_keyword: read(&row["sly_keyword"])?,
        modifiers: read(&row["modifiers"])?,
        displayed_block: read(&row["displayed_block"])?,
        enchantment_block: read(&row["enchantment_block"])?,
        instance_plays: read(&row["instance_plays"])?,
        remaining_replays: read(&row["remaining_replays"])?,
        automatic_pile_preview: row["automatic_pile_preview"] == true,
        pile_attack_previews: row.get("pile_attack_previews").cloned(),
    })
}

pub fn describe(instance: &Value) -> Result<(Map<String, Value>, &'static [String]), String> {
    describe_card(packet_instance(instance)?, None, "")
}

fn describe_card(
    mut instance: CardInstance,
    live: Option<LiveCard>,
    zone: &str,
) -> Result<(Map<String, Value>, &'static [String]), String> {
    let card_id = instance.id.as_str();
    let forms = catalogs()
        .cards
        .get(card_id)
        .ok_or_else(|| format!("Unknown card id {card_id}"))?;
    let template = &forms[usize::from(instance.level > 0)];
    let mut face = template.face.clone();
    face["upgrade_level"] = instance.level.into();
    if let Some((kind, rider)) = instance.mad_science {
        let target = if kind == "Attack" { "AnyEnemy" } else { "Self" };
        face["card_type"] = kind.into();
        face["rider_effect"] = rider.into();
        face["target_type"] = target.into();
    }
    let extra_damage = live.as_ref().map_or(0, |l| l.extra_damage);
    let disabled = live.as_ref().is_some_and(|l| l.enchantment_used);
    let repeats = if let Some(live) = live {
        face["cost"] = live.cost.into();
        face["retain"] = live.retain.into();
        face["exhaust_on_next_play"] = live.exhaust_on_next_play.into();
        for (active, keyword) in [(live.ethereal, "Ethereal"), (live.sly_keyword, "Sly")] {
            if active && !instance.keywords.iter().any(|k| k == keyword) {
                instance.keywords.push(keyword.into());
                instance.keywords.sort_unstable();
            }
        }
        if live.star_free && face["star_cost"].as_i64().unwrap_or(-1) >= 0 {
            face["star_cost"] = 0.into();
        }
        if live.generated && face.get("growth_scope").and_then(Value::as_str) == Some("run") {
            face["growth_scope"] = "combat".into();
        }
        if live.all_enemies_override {
            face["target_type"] = "AllEnemies".into();
        }
        let repeats = live.replays;
        apply_live(&mut face, card_id, zone, live);
        repeats
    } else {
        let cost = face["cost"].as_i64().unwrap_or(0) + i64::from(instance.cost_delta.unwrap_or(0));
        face["cost"] = cost.into();
        let bonus = instance.enchantments.first().is_some_and(|(id, _)| {
            matches!(id.as_str(), "ENCHANTMENT.GLAM" | "ENCHANTMENT.SPIRAL")
        });
        instance.base_replays + i32::from(bonus)
    };
    face["keywords"] = Value::Array(instance.keywords.into_iter().map(Value::String).collect());
    if let Some(stats) = face.get_mut("stats").and_then(Value::as_object_mut) {
        for (field, delta) in [
            (
                "Damage",
                i64::from(instance.damage_delta.unwrap_or(0)) + i64::from(extra_damage),
            ),
            ("Block", i64::from(instance.block_delta.unwrap_or(0))),
        ] {
            if delta == 0 {
                continue;
            }
            if let Some(cur) = stats.get_mut(field) {
                if let Some(amount) = cur.as_i64() {
                    *cur = (amount + delta).into();
                }
            }
        }
        if let Some(remaining) = instance.remaining_combats {
            stats.insert("Combats".into(), remaining.into());
        }
    }
    if instance.enchantments.len() > 1 {
        return Err(format!(
            "Cannot encode multiple native enchantments on {card_id}"
        ));
    }
    if let Some((id, amount)) = instance.enchantments.pop() {
        face["enchantment"] = id.into();
        face["enchantment_amount"] = amount.into();
        let status = if disabled { "Disabled" } else { "Normal" };
        face.insert("enchantment_status".into(), status.into());
    }
    if let Some((id, amount)) = instance.affliction {
        face["affliction"] = id.into();
        face["affliction_amount"] = amount.into();
    }
    if repeats != 0 {
        face.insert("replay_count".into(), repeats.into());
    }
    Ok((face, template.stats_key_order.as_slice()))
}

fn apply_live(face: &mut Map<String, Value>, card_id: &str, zone: &str, live: LiveCard) {
    let show_block = zone == "hand"
        || live.automatic_pile_preview
        || (matches!(zone, "draw_pile" | "discard_pile") && card_id == "CARD.I_AM_INVINCIBLE");
    if show_block {
        let has_block_stat = face
            .get("stats")
            .and_then(Value::as_object)
            .is_some_and(|s| s.contains_key("Block") || s.contains_key("CalculatedBlock"));
        if (has_block_stat || card_id == "CARD.ENTRENCH")
            && (card_id != "CARD.MAD_SCIENCE"
                || face.get("card_type").and_then(Value::as_str) == Some("Skill"))
        {
            face.insert("displayed_block".into(), live.displayed_block.into());
        }
    }
    if show_block || zone == "play" {
        if let Some(block) = live.enchantment_block {
            face.insert("enchantment_block".into(), block.into());
        }
    }
    if !live.modifiers.is_empty() {
        let rows = live
            .modifiers
            .into_iter()
            .enumerate()
            .map(|(i, (scope, amount, mode, until, reduce))| {
                let mut row = Map::new();
                row.insert("scope".into(), scope.into());
                row.insert("amount".into(), amount.into());
                row.insert("mode".into(), mode.into());
                row.insert("valid_until".into(), until.into());
                row.insert("reduce_only".into(), reduce.into());
                row.insert("step_index".into(), i.into());
                Value::Object(row)
            })
            .collect();
        face.insert("modifiers".into(), Value::Array(rows));
    }
    if let Some((this_turn, last_turn)) = live.instance_plays {
        face.insert("instance_plays_this_turn".into(), this_turn.into());
        if card_id != "CARD.FETCH" {
            face.insert("instance_plays_last_player_turn".into(), last_turn.into());
        }
    }
    if zone == "play" {
        if let Some(replays) = live.remaining_replays {
            face.insert("remaining_replays".into(), replays.into());
        }
        face.insert("resolving_post_play".into(), false.into());
    }
}

type PileCard<T = usize> = (T, Map<String, Value>, &'static [String]);

fn order_pile<T>(cards: &mut [PileCard<T>]) {
    // Catalog identifiers are unescaped ASCII. Their string order is the same
    // as the first two fields of the canonical JSON key, including prefixes.
    fn prefix(face: &Map<String, Value>) -> (&str, &str) {
        (
            face["entity_type"].as_str().unwrap(),
            face["content_id"].as_str().unwrap(),
        )
    }
    fn same_face<T>(group: &[PileCard<T>]) -> bool {
        group[1..].iter().all(|(_, face, _)| *face == group[0].1)
    }

    // A single discount or upgrade must not force a whole stack of duplicate
    // cards through JSON. The next four keys are cost, type, rarity and upgrade.
    // Single-digit costs and bools have the same numeric and JSON byte order.
    fn variant(face: &Map<String, Value>) -> Option<(u64, bool)> {
        let cost = face.get("cost")?.as_u64()?;
        let upgraded = face.get("upgraded")?.as_bool()?;
        (cost < 10).then_some((cost, upgraded))
    }

    cards.sort_by(|(_, a, _), (_, b, _)| prefix(a).cmp(&prefix(b)));
    for group in cards.chunk_by_mut(|(_, a, _), (_, b, _)| prefix(a) == prefix(b)) {
        if same_face(group) {
            continue;
        }
        let first = &group[0].1;
        if group.iter().all(|(_, face, _)| {
            variant(face).is_some()
                && face.get("card_type") == first.get("card_type")
                && face.get("rarity") == first.get("rarity")
        }) {
            group.sort_by_key(|(_, face, _)| variant(face));
            for tie in group.chunk_by_mut(|(_, a, _), (_, b, _)| variant(a) == variant(b)) {
                if !same_face(tie) {
                    tie.sort_by_cached_key(|(_, face, stats)| pile_sort_key(face, stats));
                }
            }
        } else {
            group.sort_by_cached_key(|(_, face, stats)| pile_sort_key(face, stats));
        }
    }
}

fn write_pile<T>(
    mut described: Vec<PileCard<(T, Option<Value>)>>,
    zone: &str,
    offset: usize,
    entities: &mut Vec<Value>,
    mut bind: impl FnMut(T, String),
) {
    let ordered = matches!(zone, "hand" | "play");
    if !ordered {
        order_pile(&mut described);
    }
    let count = described.len();
    for (index, ((key, previews), mut face, _)) in described.into_iter().enumerate() {
        let reference = format!("card:{}", offset + index);
        bind(key, reference.clone());
        face.insert("ref".into(), reference.into());
        face.insert("zone".into(), zone.into());
        face.insert("owner_ref".into(), "player".into());
        if let Some(previews) = previews {
            face.insert("public_previews".into(), previews);
        }
        if ordered {
            face.insert("position".into(), index.into());
        }
        entities.push(Value::Object(face));
    }
    entities.push(json!({
        "entity_type": "pile_summary",
        "zone": zone,
        "count": count,
        "complete": true,
        "order_known": ordered
    }));
}

pub fn build_pile(
    instances: &[Value],
    zone: &str,
    offset: usize,
) -> Result<(Vec<Value>, Vec<String>), String> {
    let mut described = Vec::with_capacity(instances.len());
    for (position, instance) in instances.iter().enumerate() {
        let mut live = instance.get("live").map(packet_live).transpose()?;
        let previews = live.as_mut().and_then(|l| l.pile_attack_previews.take());
        let (face, order) = describe_card(packet_instance(instance)?, live, zone)?;
        described.push(((position, previews), face, order));
    }
    let mut refs = vec![String::new(); instances.len()];
    let mut entities = Vec::with_capacity(instances.len() + 1);
    write_pile(
        described,
        zone,
        offset,
        &mut entities,
        |position, reference| {
            refs[position] = reference;
        },
    );
    Ok((entities, refs))
}

#[derive(Clone)]
pub struct DeckSnapshot {
    pub entities: Vec<Value>,
    pub deck_refs: Vec<String>,
}

pub fn deck(instances: &[Value]) -> Result<DeckSnapshot, String> {
    let (entities, deck_refs) = build_pile(instances, "deck", 0)?;
    Ok(DeckSnapshot {
        entities,
        deck_refs,
    })
}

#[derive(Default)]
pub struct CombatPilesSnapshot {
    pub entities: Vec<Value>,
    pub uid_refs: HashMap<u64, String>,
    pub relations: Vec<Value>,
}

/// Moves hand previews into the ordered hand rows of the snapshot. The
/// bindings retain card references and types for candidate projection.
pub fn training_piles(
    piles: TrainingPiles,
    mut offset: usize,
    hand_bindings: &mut [HandBinding],
) -> Result<CombatPilesSnapshot, String> {
    let count = piles
        .zones
        .iter()
        .map(|(_, cards)| cards.len())
        .sum::<usize>();
    let mut entities = Vec::with_capacity(count + piles.zones.len());
    let mut uid_refs = HashMap::with_capacity(count);
    for (zone, cards) in piles.zones {
        let size = cards.len();
        let mut described = Vec::with_capacity(size);
        for (position, mut card) in cards.into_iter().enumerate() {
            let previews = if zone == "hand" {
                hand_bindings
                    .get_mut(position)
                    .and_then(|b| b.public_previews.take())
                    .map(Value::Array)
            } else {
                card.live.pile_attack_previews.take()
            };
            let (face, order) = describe_card(card.instance, Some(card.live), zone)?;
            described.push(((card.uid, previews), face, order));
        }
        write_pile(described, zone, offset, &mut entities, |uid, reference| {
            uid_refs.insert(uid, reference);
        });
        offset += size;
    }
    let relations = piles
        .targets
        .into_iter()
        .filter_map(|(uid, target)| {
            let source = uid_refs.get(&uid)?;
            Some(json!({"source": source, "target": target, "role": "target"}))
        })
        .collect();
    Ok(CombatPilesSnapshot {
        entities,
        uid_refs,
        relations,
    })
}

pub fn combat_piles(
    piles: &Value,
    mut offset: usize,
    hand_bindings: &[Value],
) -> Result<CombatPilesSnapshot, String> {
    let mut entities = Vec::new();
    let mut uid_refs = HashMap::new();
    let Some(map) = piles.as_object() else {
        return Ok(CombatPilesSnapshot {
            entities,
            uid_refs,
            relations: Vec::new(),
        });
    };
    for zone in ["hand", "draw_pile", "discard_pile", "exhaust_pile", "play"] {
        let Some(instances) = map.get(zone).and_then(|v| v.as_array()) else {
            continue;
        };
        let (mut rows, refs) = build_pile(instances, zone, offset)?;
        if zone == "hand" {
            for (row, binding) in rows.iter_mut().zip(hand_bindings.iter()) {
                if let Some(previews) = binding.get("public_previews") {
                    if let Some(obj) = row.as_object_mut() {
                        obj.insert("public_previews".into(), previews.clone());
                    }
                }
            }
        }
        entities.extend(rows);
        for (card, r) in instances.iter().zip(refs.iter()) {
            if let Some(uid) = card["uid"].as_u64() {
                uid_refs.insert(uid, r.clone());
            }
        }
        offset += refs.len();
    }
    let mut relations = Vec::new();
    if let Some(targets) = map.get("targets").and_then(|v| v.as_array()) {
        for pair in targets {
            if let Some(arr) = pair.as_array() {
                if let (Some(uid), Some(target)) = (arr[0].as_u64(), arr[1].as_str()) {
                    if let Some(source) = uid_refs.get(&uid) {
                        relations
                            .push(json!({"source": source, "target": target, "role": "target"}));
                    }
                }
            }
        }
    }
    Ok(CombatPilesSnapshot {
        entities,
        uid_refs,
        relations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combat_projection_preserves_hand_previews_and_sorted_uid_bindings() {
        use spire_campaign::{cards_public, init_registries, Campaign};
        use sts2_content::cards::spec_index::card_pod_from_id;
        use sts2_core::cards::{CardId, VarKey};

        init_registries();
        let mut campaign =
            Campaign::reset_training("CHARACTER.SILENT", "GRP-97730-3-2", 0, false).unwrap();
        assert!(cards_public::training_piles(&campaign.game)
            .zones
            .is_empty());
        campaign.advance_training(0).unwrap();
        let strike = card_pod_from_id(CardId::StrikeSilent, false).unwrap();
        campaign.game.run_state.master_deck = vec![strike; 12];
        for _ in 0..3 {
            campaign.advance_training(0).unwrap();
        }
        let combat = campaign.game.combat.as_mut().unwrap();
        let hand_len = combat.player.hand.len();
        let first = combat.player.draw[0];
        let cheaper = combat.player.draw[1];
        let card = sts2_core::card_by_uid_mut(&mut combat.cards, cheaper).unwrap();
        card.cost.set_this_turn(0, false);
        card.base_damage += 2;
        card.set_combat_var(VarKey::RampageDamage, 3);
        let resolving = combat.player.draw.pop().unwrap();
        combat.player.play.push(resolving);
        combat
            .combat_log
            .event_log
            .observe_play_start(resolving, 2, Some(combat.enemy_uids[0]));

        let offset = campaign.training_deck().len();
        let mut hand = campaign.training_decision(offset).unwrap().bindings.hand;
        let bindings: Vec<_> = hand
            .iter()
            .map(|b| json!({"public_previews":b.public_previews}))
            .collect();
        let snapshot = training_piles(
            cards_public::training_piles(&campaign.game),
            offset,
            &mut hand,
        )
        .unwrap();
        assert!(hand.iter().all(|binding| binding.public_previews.is_none()));
        let draw_start = hand_len + 1;
        let row = &snapshot.entities[draw_start];
        assert_eq!(row["zone"], "draw_pile");
        assert_eq!(row["cost"], 0);
        assert_eq!(row["stats"]["Damage"], 11);
        assert_eq!(
            row["modifiers"],
            json!([{"scope":"energy", "amount":0, "mode":"Absolute",
            "valid_until":"EndOfTurn", "reduce_only":false, "step_index":0}])
        );
        assert_eq!(
            snapshot.uid_refs[&u64::from(cheaper.get())],
            format!("card:{}", offset + hand_len)
        );
        assert_eq!(
            snapshot.uid_refs[&u64::from(first.get())],
            format!("card:{}", offset + hand_len + 1)
        );
        assert!(row.get("position").is_none());
        assert_eq!(snapshot.entities[0]["position"], 0);
        assert!(snapshot.entities[0]["public_previews"]
            .as_array()
            .is_some_and(|a| !a.is_empty()));
        let played = &snapshot.entities[snapshot.entities.len() - 2];
        assert_eq!(played["zone"], "play");
        assert_eq!(played["remaining_replays"], 2);
        assert_eq!(
            played["ref"],
            snapshot.uid_refs[&u64::from(resolving.get())]
        );
        assert_eq!(
            snapshot.relations,
            [json!({"source": played["ref"], "target": "creature:1", "role": "target"})]
        );

        let diagnostic = combat_piles(
            &cards_public::combat_piles(&campaign.game),
            offset,
            &bindings,
        )
        .unwrap();
        assert_eq!(snapshot.entities, diagnostic.entities);
        assert_eq!(snapshot.uid_refs, diagnostic.uid_refs);
        assert_eq!(snapshot.relations, diagnostic.relations);
    }

    #[test]
    fn mixed_pile_order_matches_canonical_json_for_variants_and_ties() {
        let mut cards: Vec<PileCard> = vec![
            ("CARD.A", 1, true, "Skill", 4),
            ("CARD.A", 1, false, "Skill", 7),
            ("CARD.A", 0, true, "Skill", 5),
            ("CARD.A", 1, false, "Skill", 4),
            ("CARD.A", 1, false, "Skill", 4),
            ("CARD.B", 2, false, "Skill", 4),
            ("CARD.B", 10, true, "Skill", 4),
            ("CARD.B", -1, false, "Skill", 4),
            ("CARD.C", 1, false, "Skill", 4),
            ("CARD.C", 1, true, "Attack", 4),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (id, cost, upgraded, kind, block))| {
            let face = json!({
                "entity_type":"card", "content_id":id, "cost":cost, "card_type":kind,
                "rarity":"Common", "upgraded":upgraded, "stats":{"Block":block},
            });
            (i, face.as_object().unwrap().clone(), &[][..])
        })
        .collect();
        let mut reference = cards.clone();
        reference.sort_by_cached_key(|(_, face, stats)| pile_sort_key(face, stats));
        order_pile(&mut cards);
        assert_eq!(cards, reference);
        assert_eq!(
            cards.iter().map(|(i, _, _)| *i).collect::<Vec<_>>(),
            [2, 3, 4, 1, 0, 7, 6, 5, 9, 8]
        );
    }

    #[test]
    fn pile_prefix_sort_matches_full_keys_and_retains_equal_card_order() {
        let mut cards: Vec<PileCard> = vec![
            ("CARD.A_PLUS", 0),
            ("CARD.A", 2),
            ("CARD.B", 0),
            ("CARD.A", 1),
            ("CARD.A", 1),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (id, cost))| {
            let row = json!({"entity_type":"card", "content_id":id, "cost":cost});
            (i, row.as_object().unwrap().clone(), &[][..])
        })
        .collect();
        let mut reference = cards.clone();
        reference.sort_by_cached_key(|(_, face, stats)| pile_sort_key(face, stats));
        order_pile(&mut cards);
        assert_eq!(cards, reference);
    }
}
