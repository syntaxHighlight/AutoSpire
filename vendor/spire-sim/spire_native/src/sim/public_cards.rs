use crate::sim::catalogs;
use serde_json::{json, Map, Value};
use crate::sim::campaign::{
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
        generic_var: row.get("generic_var").map(read).transpose()?.flatten(),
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

pub struct LiveCardOverlay {
    pub displayed_block: Option<i32>,
    pub enchantment_block: Option<i32>,
    pub instance_plays_this_turn: Option<usize>,
    pub instance_plays_last_player_turn: Option<usize>,
    pub remaining_replays: Option<i32>,
    pub resolving_post_play: bool,
}

impl LiveCard {
    pub fn effective_star_cost(&self, base: Option<i64>) -> Option<i64> {
        base.map(|c| if self.star_free && c >= 0 { 0 } else { c })
    }

    pub fn effective_growth_scope<'a>(&self, base: Option<&'a str>) -> Option<&'a str> {
        base.map(|gs| if self.generated && gs == "run" { "combat" } else { gs })
    }

    pub fn effective_target_type<'a>(&self, base: Option<&'a str>) -> Option<&'a str> {
        if self.all_enemies_override {
            Some("AllEnemies")
        } else {
            base
        }
    }

    pub fn enchantment_status(&self) -> &'static str {
        if self.enchantment_used { "Disabled" } else { "Normal" }
    }

    pub fn extra_keywords(&self) -> [(bool, &'static str); 2] {
        [(self.ethereal, "Ethereal"), (self.sly_keyword, "Sly")]
    }

    pub fn overlay(&self, card_id: &str, zone: &str, has_block_stat: bool, is_skill: bool) -> LiveCardOverlay {
        let show_block = zone == "hand"
            || self.automatic_pile_preview
            || (matches!(zone, "draw_pile" | "discard_pile") && card_id == "CARD.I_AM_INVINCIBLE");
        let displayed_block = (show_block
            && (has_block_stat || card_id == "CARD.ENTRENCH")
            && (card_id != "CARD.MAD_SCIENCE" || is_skill))
            .then_some(self.displayed_block);
        let enchantment_block = (show_block || zone == "play").then_some(self.enchantment_block).flatten();
        let (instance_plays_this_turn, instance_plays_last_player_turn) = match self.instance_plays {
            Some((this_turn, last_turn)) => (
                Some(this_turn),
                (card_id != "CARD.FETCH").then_some(last_turn),
            ),
            None => (None, None),
        };
        let remaining_replays = (zone == "play").then_some(self.remaining_replays).flatten();
        LiveCardOverlay {
            displayed_block,
            enchantment_block,
            instance_plays_this_turn,
            instance_plays_last_player_turn,
            remaining_replays,
            resolving_post_play: zone == "play",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DynamicCardStat {
    Damage,
    Block,
    Combats,
    ShowOffAimPower,
    DowsingRooms,
}

pub fn dynamic_card_stat_kind(card_id: &str, stat_name: &str) -> Option<DynamicCardStat> {
    match stat_name {
        "Damage" => Some(DynamicCardStat::Damage),
        "Block" => Some(DynamicCardStat::Block),
        "Combats" => Some(DynamicCardStat::Combats),
        "AimPower" if card_id == "CARD.SHOW_OFF" => Some(DynamicCardStat::ShowOffAimPower),
        "Rooms" if card_id == "CARD.DOWSING" => Some(DynamicCardStat::DowsingRooms),
        _ => None,
    }
}

pub fn eval_dynamic_card_stat(
    kind: DynamicCardStat,
    base: Option<i64>,
    instance: &CardInstance,
    extra_damage: i32,
) -> Option<i64> {
    match kind {
        DynamicCardStat::Damage => base.map(|b| {
            b + i64::from(instance.damage_delta.unwrap_or(0)) + i64::from(extra_damage)
        }),
        DynamicCardStat::Block => base.map(|b| b + i64::from(instance.block_delta.unwrap_or(0))),
        DynamicCardStat::Combats => instance.remaining_combats.map(i64::from).or(base),
        DynamicCardStat::ShowOffAimPower => {
            base.map(|cur| instance.generic_var.map_or(cur, |g| cur + i64::from(g)))
        }
        DynamicCardStat::DowsingRooms => base.map(|cur| {
            instance
                .generic_var
                .map_or(cur, |g| (cur - i64::from(g)).max(0))
        }),
    }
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
    if let Some((kind, rider)) = instance.mad_science.take() {
        let target = if kind == "Attack" { "AnyEnemy" } else { "Self" };
        face["card_type"] = kind.into();
        face["rider_effect"] = rider.into();
        face["target_type"] = target.into();
    }
    let extra_damage = live.as_ref().map_or(0, |l| l.extra_damage);
    let ench_status = live.as_ref().map_or("Normal", LiveCard::enchantment_status);
    let repeats = if let Some(live) = live {
        face["cost"] = live.cost.into();
        face["retain"] = live.retain.into();
        face["exhaust_on_next_play"] = live.exhaust_on_next_play.into();
        for (active, keyword) in live.extra_keywords() {
            if active && !instance.keywords.iter().any(|k| k == keyword) {
                instance.keywords.push(keyword.into());
                instance.keywords.sort_unstable();
            }
        }
        if let Some(star) = live.effective_star_cost(face["star_cost"].as_i64()) {
            face["star_cost"] = star.into();
        }
        if let Some(gs) = live.effective_growth_scope(face.get("growth_scope").and_then(Value::as_str)) {
            face["growth_scope"] = gs.into();
        }
        if let Some(tt) = live.effective_target_type(face.get("target_type").and_then(Value::as_str)) {
            face["target_type"] = tt.into();
        }
        let has_block_stat = face
            .get("stats")
            .and_then(Value::as_object)
            .is_some_and(|s| s.contains_key("Block") || s.contains_key("CalculatedBlock"));
        let is_skill = face.get("card_type").and_then(Value::as_str) == Some("Skill");
        let ov = live.overlay(card_id, zone, has_block_stat, is_skill);
        if let Some(b) = ov.displayed_block {
            face.insert("displayed_block".into(), b.into());
        }
        if let Some(b) = ov.enchantment_block {
            face.insert("enchantment_block".into(), b.into());
        }
        if let Some(t) = ov.instance_plays_this_turn {
            face.insert("instance_plays_this_turn".into(), t.into());
        }
        if let Some(l) = ov.instance_plays_last_player_turn {
            face.insert("instance_plays_last_player_turn".into(), l.into());
        }
        if let Some(r) = ov.remaining_replays {
            face.insert("remaining_replays".into(), r.into());
        }
        if ov.resolving_post_play {
            face.insert("resolving_post_play".into(), false.into());
        }
        live.replays
    } else {
        let cost = face["cost"].as_i64().unwrap_or(0) + i64::from(instance.cost_delta.unwrap_or(0));
        face["cost"] = cost.into();
        let bonus = instance.enchantments.first().is_some_and(|(id, _)| {
            matches!(id.as_str(), "ENCHANTMENT.GLAM" | "ENCHANTMENT.SPIRAL")
        });
        instance.base_replays + i32::from(bonus)
    };
    let keywords = std::mem::take(&mut instance.keywords);
    face["keywords"] = Value::Array(keywords.into_iter().map(Value::String).collect());
    if let Some(stats) = face.get_mut("stats").and_then(Value::as_object_mut) {
        for (name, cur) in stats.iter_mut() {
            if let Some(kind) = dynamic_card_stat_kind(card_id, name) {
                if let Some(val) =
                    eval_dynamic_card_stat(kind, cur.as_i64(), &instance, extra_damage)
                {
                    *cur = val.into();
                }
            }
        }
        if !stats.contains_key("Combats") {
            if let Some(val) =
                eval_dynamic_card_stat(DynamicCardStat::Combats, None, &instance, extra_damage)
            {
                stats.insert("Combats".into(), val.into());
            }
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
        face.insert("enchantment_status".into(), ench_status.into());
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
pub struct TypedCombatCard {
    pub uid: u64,
    pub reference: String,
    pub zone: &'static str,
    pub position: Option<usize>,
    pub instance: CardInstance,
    pub live: LiveCard,
    pub previews: Option<Value>,
    pub target_type: &'static str,
}

#[derive(Default)]
pub struct TypedCombatPiles {
    pub cards: Vec<TypedCombatCard>,
    pub summaries: Vec<(&'static str, usize, bool)>,
    pub uid_refs: HashMap<u64, String>,
    pub relations: Vec<crate::sim::typed::TypedRelation>,
}

impl TypedCombatCard {
    pub fn to_json_map(&self) -> Result<Map<String, Value>, String> {
        let (mut face, _) = describe_card(
            self.instance.clone(),
            Some(self.live.clone()),
            self.zone,
        )?;
        face.insert("ref".into(), self.reference.clone().into());
        face.insert("zone".into(), self.zone.into());
        face.insert("owner_ref".into(), "player".into());
        if let Some(previews) = &self.previews {
            face.insert("public_previews".into(), previews.clone());
        }
        if let Some(pos) = self.position {
            face.insert("position".into(), pos.into());
        }
        Ok(face)
    }
}

fn same_typed_card(a: &TypedCombatCard, b: &TypedCombatCard) -> bool {
    a.instance == b.instance && a.live == b.live
}

fn sort_by_canonical_key(slice: &mut [TypedCombatCard]) -> Result<(), String> {
    let mut keyed: Vec<(Vec<u8>, usize)> = Vec::with_capacity(slice.len());
    for (idx, c) in slice.iter().enumerate() {
        let face = c.to_json_map()?;
        let stats_order = catalogs()
            .cards
            .get(c.instance.id.as_str())
            .map(|f| f[usize::from(c.instance.level > 0)].stats_key_order.as_slice())
            .unwrap_or(&[]);
        keyed.push((pile_sort_key(&face, stats_order), idx));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    let perm: Vec<usize> = keyed.into_iter().map(|(_, i)| i).collect();
    apply_permutation_in_place(slice, &perm);
    Ok(())
}

fn order_typed_pile(cards: &mut [TypedCombatCard]) -> Result<(), String> {
    cards.sort_by(|a, b| a.instance.id.cmp(&b.instance.id));
    for group in cards.chunk_by_mut(|a, b| a.instance.id == b.instance.id) {
        if group.len() <= 1 || group[1..].iter().all(|c| same_typed_card(c, &group[0])) {
            continue;
        }
        let all_simple = group.iter().all(|c| {
            c.live.cost >= 0
                && c.live.cost < 10
                && c.instance.mad_science.is_none()
        });
        if all_simple {
            group.sort_by_key(|c| (c.live.cost, c.instance.level > 0));
            for tie in group.chunk_by_mut(|a, b| {
                (a.live.cost, a.instance.level > 0) == (b.live.cost, b.instance.level > 0)
            }) {
                if tie.len() > 1 && !tie[1..].iter().all(|c| same_typed_card(c, &tie[0])) {
                    sort_by_canonical_key(tie)?;
                }
            }
        } else {
            sort_by_canonical_key(group)?;
        }
    }
    Ok(())
}

fn apply_permutation_in_place<T>(slice: &mut [T], perm: &[usize]) {
    let mut inv = vec![0usize; perm.len()];
    for (dst, &src) in perm.iter().enumerate() {
        inv[src] = dst;
    }
    for i in 0..slice.len() {
        while inv[i] != i {
            let j = inv[i];
            slice.swap(i, j);
            inv.swap(i, j);
        }
    }
}

/// Zero-JSON combat pile builder: avoids cloning `template.face` (`BTreeMap<String, Value>`)
/// on every combat card while preserving exact pile sorting, refs, and target types.
pub fn training_piles_typed(
    piles: TrainingPiles,
    mut offset: usize,
    hand_bindings: &mut [HandBinding],
) -> Result<TypedCombatPiles, String> {
    let count: usize = piles.zones.iter().map(|(_, cards)| cards.len()).sum();
    let mut out_cards = Vec::with_capacity(count);
    let mut summaries = Vec::with_capacity(piles.zones.len());
    let mut uid_refs = HashMap::with_capacity(count);
    let cat = &catalogs().cards;

    for (zone, cards) in piles.zones {
        let size = cards.len();
        let ordered = matches!(zone, "hand" | "play");
        let start_idx = out_cards.len();
        for (position, mut card) in cards.into_iter().enumerate() {
            let previews = if zone == "hand" {
                hand_bindings
                    .get_mut(position)
                    .and_then(|b| b.public_previews.take())
                    .map(Value::Array)
            } else {
                card.live.pile_attack_previews.take()
            };
            let forms = cat
                .get(card.instance.id.as_str())
                .ok_or_else(|| format!("Unknown card id {}", card.instance.id))?;
            let template = &forms[usize::from(card.instance.level > 0)];
            let target_type: &'static str = if card.live.all_enemies_override {
                "AllEnemies"
            } else if let Some((ref kind, _)) = card.instance.mad_science {
                if kind == "Attack" { "AnyEnemy" } else { "Self" }
            } else {
                match template.face.get("target_type").and_then(Value::as_str) {
                    Some("AnyEnemy") => "AnyEnemy",
                    Some("AllEnemies") => "AllEnemies",
                    Some("Self") => "Self",
                    Some("None") => "None",
                    Some("RandomEnemy") => "RandomEnemy",
                    Some("AnyPlayer") => "AnyPlayer",
                    Some("AnyAlly") => "AnyAlly",
                    Some("AllAllies") => "AllAllies",
                    Some("Osty") => "Osty",
                    _ => "",
                }
            };
            out_cards.push(TypedCombatCard {
                uid: card.uid,
                reference: String::new(),
                zone,
                position: ordered.then_some(position),
                instance: card.instance,
                live: card.live,
                previews,
                target_type,
            });
        }
        if !ordered {
            order_typed_pile(&mut out_cards[start_idx..])?;
        }
        for (index, c) in out_cards[start_idx..].iter_mut().enumerate() {
            let reference = format!("card:{}", offset + index);
            uid_refs.insert(c.uid, reference.clone());
            c.reference = reference;
        }
        summaries.push((zone, size, ordered));
        offset += size;
    }

    let relations = piles
        .targets
        .into_iter()
        .filter_map(|(uid, target)| {
            let source = uid_refs.get(&uid)?;
            Some(crate::sim::typed::TypedRelation::new(source.clone(), target, "target"))
        })
        .collect();

    Ok(TypedCombatPiles {
        cards: out_cards,
        summaries,
        uid_refs,
        relations,
    })
}

/// Moves hand previews into the ordered hand rows of the snapshot. The
/// bindings retain card references and types for candidate projection.
#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn apply_permutation_in_place_handles_three_cycle() {
        let mut items = ["a", "b", "c"];
        apply_permutation_in_place(&mut items, &[1, 2, 0]);
        assert_eq!(items, ["b", "c", "a"]);

        let mut items2 = [10, 20, 30, 40];
        apply_permutation_in_place(&mut items2, &[2, 0, 3, 1]);
        assert_eq!(items2, [30, 10, 40, 20]);
    }
}
