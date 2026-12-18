//! One revision. Borrow both Arc-backed sections and dynamic records until the
//! local row numbers, edges and legal operands have all been resolved.
use super::pool::Charge;
use super::{rows::Rows, Vocabulary};
use crate::sim::engine::{SplitFrame, StaticDeck, StaticMap};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Weak};

type Entity = Map<String, Value>;
type Refs<'a> = ahash::AHashMap<&'a str, u32>;

// Keep transformed rows only, never the engine's snapshots or dynamic records.
// Weak identity survives address recycling and follows the engine version gate.
struct StaticRows<T> {
    source: Weak<T>,
    vocabulary: Arc<()>,
    rows: Rows,
    starts: Vec<usize>,
    charge: Option<Charge>,
}

impl<T> StaticRows<T> {
    fn prepare(
        source: Option<&Arc<T>>,
        previous: Option<&Arc<Self>>,
        vocabulary: &Vocabulary,
        entities: impl FnOnce(&T) -> &[Entity],
    ) -> Result<Option<Arc<Self>>, String> {
        let Some(source) = source else {
            return Ok(None);
        };
        let version = Arc::downgrade(source);
        if let Some(old) = previous.filter(|old| {
            old.source.ptr_eq(&version) && Arc::ptr_eq(&old.vocabulary, &vocabulary.identity)
        }) {
            return Ok(Some(old.clone()));
        }
        let mut rows = Rows::default();
        let mut starts = vec![0];
        for e in entities(source) {
            rows.entity(vocabulary, e)?;
            rows.effects(vocabulary, e)?;
            starts.push(rows.offsets.len() - 1);
        }
        Ok(Some(Arc::new(Self {
            source: version,
            vocabulary: vocabulary.identity.clone(),
            rows,
            starts,
            charge: None,
        })))
    }

    fn new_bytes(cache: &Option<Arc<Self>>) -> usize {
        use std::mem::size_of;
        let Some(new) = cache.as_ref().filter(|rows| rows.charge.is_none()) else {
            return 0;
        };
        size_of::<Self>()
            + (2 + new.starts.capacity()) * size_of::<usize>()
            + (new.rows.offsets.capacity()
                + new.rows.indices.capacity()
                + new.rows.weights.capacity())
                * 4
    }

    fn assign(cache: &mut Option<Arc<Self>>, charge: &mut Charge) {
        let bytes = Self::new_bytes(cache);
        if bytes != 0 {
            // Only an unpublished version can be uncharged.
            Arc::get_mut(cache.as_mut().unwrap()).unwrap().charge = Some(charge.split(bytes));
        }
    }

    fn span(&self, i: usize) -> (&Rows, usize, usize) {
        (&self.rows, self.starts[i], self.starts[i + 1])
    }
}

#[derive(Default)]
pub struct Frame {
    deck: Option<Arc<StaticRows<StaticDeck>>>,
    map: Option<Arc<StaticRows<StaticMap>>>,
    pub rows: Rows,
    pub sections: Vec<[u32; 2]>,
    pub edges: Vec<[i32; 4]>,
    pub operations: Vec<u32>,
    pub operands: Vec<[i32; 4]>,
    pub stable: HashMap<String, u32>,
    pub removed: Vec<String>,
    pub critic: Vec<[u32; 3]>,
    pub in_combat: bool,
    pub act: u32,
    pub floor: u32,
    pub outcome: u32,
}

fn id(ids: &HashMap<String, u32>, name: &str, what: &str) -> Result<u32, String> {
    ids.get(name)
        .copied()
        .ok_or_else(|| format!("Unknown training {what} {name}"))
}

fn resolve(refs: &Refs, name: &str) -> Result<u32, String> {
    refs.get(name)
        .copied()
        .ok_or_else(|| format!("Unresolved public reference {name}"))
}

fn number(e: &Entity, field: &str) -> Result<u32, String> {
    e.get(field)
        .and_then(Value::as_u64)
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| format!("Expected unsigned {field}"))
}

fn section(e: &Entity) -> Result<&'static str, String> {
    Ok(
        match e
            .get("entity_type")
            .and_then(Value::as_str)
            .ok_or("Missing entity_type")?
        {
            "player" => "player",
            "enemy" => "enemies",
            "map_node" => "map_nodes",
            "card" => match e.get("zone").and_then(Value::as_str) {
                Some("deck") => "deck",
                Some("hand") => "hand",
                Some("play") => "play",
                Some("draw_pile") => "draw_pile",
                Some("discard_pile") => "discard_pile",
                Some("exhaust_pile") => "exhaust_pile",
                _ => "cards",
            },
            "pile_summary" => "piles",
            "orb" | "orb_slots" => "orbs",
            "power" => "powers",
            "intent" => "intents",
            "summon" => "pets",
            "potion" => "potions",
            "relic" => "relics",
            "event" | "event_state" => "event",
            "event_option" | "rest_option" | "bundle" | "tool" | "board_cell" => "choices",
            "reward" | "reward_alternative" => "rewards",
            "shop_item" => "shop",
            "displayed_variable" => "parameters",
            "history_rule" | "history_probability" | "previous_intent" | "known_draw_position" => {
                "memory"
            }
            _ => "other",
        },
    )
}

impl Frame {
    pub(super) fn new_static_bytes(&self) -> usize {
        StaticRows::new_bytes(&self.deck) + StaticRows::new_bytes(&self.map)
    }

    pub(super) fn charge_static(&mut self, charge: &mut Charge) {
        StaticRows::assign(&mut self.deck, charge);
        StaticRows::assign(&mut self.map, charge);
    }

    fn count(&self) -> u32 {
        (self.rows.offsets.len() - 1) as u32
    }

    fn section(&mut self, v: &Vocabulary, name: &str, start: u32) -> Result<(), String> {
        if self.count() > start {
            self.sections
                .push([id(&v.sections, name, "section")?, self.count() - start]);
        }
        Ok(())
    }

    fn edge(
        &mut self,
        v: &Vocabulary,
        src: u32,
        dst: u32,
        kind: &str,
        pos: i32,
    ) -> Result<(), String> {
        self.edges.push([
            src as i32,
            dst as i32,
            id(&v.relations, kind, "relation")? as i32,
            pos,
        ]);
        Ok(())
    }

    fn relation(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        src: &str,
        dst: &str,
        role: &str,
    ) -> Result<(), String> {
        let kind = match role {
            "map_edge" => "map_child",
            "offers" => "reward_card",
            other => other,
        };
        self.edge(v, resolve(refs, src)?, resolve(refs, dst)?, kind, -1)
    }

    fn selection(&mut self, v: &Vocabulary, refs: &Refs, context: &Entity) -> Result<(), String> {
        let start = self.count();
        let mut record = context.clone();
        record.insert("entity_type".into(), Value::from("selection"));
        self.rows.entity(v, &record)?;
        self.section(v, "selection", start)?;
        let selected = context
            .get("selected_refs")
            .and_then(Value::as_array)
            .ok_or("Missing selected_refs")?;
        let count = number(context, "selected_count")?;
        if selected.len() != count as usize {
            return Err("Inconsistent selected_count".into());
        }
        for (pos, name) in selected.iter().enumerate() {
            let row = resolve(refs, name.as_str().ok_or("Invalid selected_ref")?)?;
            self.edge(v, start, row, "selected", pos as i32)?;
        }
        Ok(())
    }

    fn operand(
        &mut self,
        v: &Vocabulary,
        role: &str,
        scalar: bool,
        value: i32,
    ) -> Result<(), String> {
        self.operands.push([
            self.operations.len() as i32 - 1,
            id(&v.roles, role, "role")? as i32,
            scalar as i32,
            value,
        ]);
        Ok(())
    }

    fn attachments(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        records: &[Record],
    ) -> Result<HashMap<(u32, u32), u32>, String> {
        let mut previews = HashMap::new();
        let start = self.count();
        for (src, &(e, _)) in records.iter().enumerate() {
            let Some(items) = e.get("public_previews").and_then(Value::as_array) else {
                continue;
            };
            for item in items {
                let row = self.count();
                let mut preview = item.as_object().ok_or("Invalid public preview")?.clone();
                preview.insert("entity_type".into(), Value::from("preview"));
                self.rows.entity(v, &preview)?;
                self.edge(v, src as u32, row, "target_damage", -1)?;
                for name in item["target_refs"]
                    .as_array()
                    .ok_or("Missing preview targets")?
                {
                    let dst = resolve(&refs, name.as_str().ok_or("Invalid preview target")?)?;
                    if previews.insert((src as u32, dst), row).is_some() {
                        return Err("Ambiguous source-target preview".into());
                    }
                    self.edge(v, row, dst, "preview_target", -1)?;
                }
            }
        }
        self.section(v, "previews", start)?;
        let start = self.count();
        for (src, &(e, cached)) in records.iter().enumerate() {
            let first = self.count();
            let n = if let Some((rows, start, end)) = cached {
                self.rows.append(rows, start + 1, end)?;
                end - start - 1
            } else {
                self.rows.effects(v, e)?
            };
            for pos in 0..n {
                self.edge(v, src as u32, first + pos as u32, "effect", pos as i32)?;
            }
        }
        self.section(v, "effects", start)?;
        Ok(previews)
    }

    fn candidate(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        entities: &[Record],
        previews: &HashMap<(u32, u32), u32>,
        c: &Value,
    ) -> Result<(), String> {
        let verb = c["verb"].as_str().ok_or("Missing verb")?;
        self.operations.push(id(&v.verbs, verb, "verb")?);
        let sources = c["source_refs"].as_array().ok_or("Missing source_refs")?;
        let targets = c["target_refs"].as_array().ok_or("Missing target_refs")?;
        let control = matches!(
            verb,
            "END_TURN"
                | "FINISH_SELECTION"
                | "CANCEL"
                | "OPEN_CHEST"
                | "LEAVE_REWARDS"
                | "LEAVE_ROOM"
        );
        if sources.len() != usize::from(!control) {
            return Err(format!("Invalid source count for {verb}"));
        }
        let source = if let Some(s) = sources.first() {
            let row = resolve(refs, s.as_str().ok_or("Invalid source_ref")?)?;
            let e = entities[row as usize].0;
            if verb == "PLAY_CARD"
                && e.get("target_type").and_then(Value::as_str) == Some("AnyEnemy")
                && targets.len() != 1
            {
                return Err("PLAY_CARD requires one enemy target".into());
            }
            if verb == "MOVE_TO_NODE" {
                self.operand(v, "map_node", false, row as i32)?;
                for (role, field) in [("row", "floor"), ("col", "col")] {
                    let n = e
                        .get(field)
                        .and_then(Value::as_i64)
                        .and_then(|n| n.try_into().ok())
                        .ok_or_else(|| format!("Missing travel {field}"))?;
                    self.operand(v, role, true, n)?;
                }
            } else {
                self.operand(v, "source", false, row as i32)?;
            }
            Some(row)
        } else {
            None
        };
        if verb == "DIVINE_CELL" && targets.len() != 1 {
            return Err("DIVINE_CELL requires one target".into());
        }
        for t in targets {
            let target = resolve(refs, t.as_str().ok_or("Invalid target_ref")?)?;
            self.operand(v, "target", false, target as i32)?;
        }
        // Candidate previews are a subset of the card's public previews.
        // RandomEnemy moves hits to the candidate; the original row retains it.
        if let Some(items) = c["public_previews"].as_array() {
            let src = source.ok_or("Missing preview source")?;
            for p in items {
                for t in p["target_refs"]
                    .as_array()
                    .ok_or("Missing preview targets")?
                {
                    if !targets.is_empty() && !targets.contains(t) {
                        return Err("Mismatched preview target".into());
                    }
                    let dst = resolve(refs, t.as_str().ok_or("Invalid preview target")?)?;
                    let row = previews
                        .get(&(src, dst))
                        .ok_or("Missing source-target preview")?;
                    self.operand(v, "target_preview", false, *row as i32)?;
                }
            }
        }
        Ok(())
    }
}

const ENCOUNTER_HORIZON: usize = 3;

/// Project only the cached encounter queues. Draw and move rows arrive
/// separately on every decision. Positions are never renumbered here.
pub(crate) fn critic_future(rows: &[Value]) -> impl Iterator<Item = &Value> {
    rows.iter().filter(|row| {
        matches!(row["kind"].as_str(), Some("normal" | "elite"))
            && row["order"].as_u64().is_some_and(|i| i < ENCOUNTER_HORIZON as u64)
    })
}

fn critic_rows(v: &Vocabulary, items: &[Value], enemies: usize) -> Vec<[u32; 3]> {
    // Native order resets per act. Flatten each queue in act order, preserving
    // missing symbols as zero slots before applying the Critic's horizon.
    let mut queues = [Vec::new(), Vec::new(), Vec::new()];
    let mut moves = Vec::new();
    let mut act_offsets = [(0, 0usize); 3];
    for item in items {
        let Some(order) = item["order"].as_u64() else {
            continue;
        };
        let symbol = item["symbol"].as_str().unwrap_or("");
        let kind = match item["kind"].as_str() {
            Some("draw") => 0,
            Some("normal") => 1,
            Some("elite") => 2,
            Some("selected_move") if order < enemies as u64 => {
                let key = if symbol.ends_with(".STUNNED") && !v.moves.contains_key(symbol) {
                    "STUNNED"
                } else {
                    symbol
                };
                if let Some(&move_id) = v.moves.get(key) {
                    moves.push([3, order as u32, move_id]);
                }
                continue;
            }
            _ => continue,
        };
        let limit = if kind == 0 { 8 } else { ENCOUNTER_HORIZON };
        let queue = &mut queues[kind];
        let act = item["act"].as_u64().unwrap_or(0);
        let (last, base) = &mut act_offsets[kind];
        if *last != act {
            *last = act;
            *base = queue.len();
        }
        let pos = base.saturating_add(order as usize);
        if pos < limit {
            let def = v.ids.get(&format!("def:{symbol}")).copied().unwrap_or(0);
            let level = item["upgrade_level"].as_u64().unwrap_or(0) as u32;
            if queue.len() <= pos {
                queue.resize(pos + 1, [kind as u32, 0, 0]);
            }
            queue[pos] = [kind as u32, def, level];
        }
    }
    queues.into_iter().flatten().chain(moves).collect()
}

type Record<'a> = (&'a Entity, Option<(&'a Rows, usize, usize)>);
type RecordGroup<'a> = (&'static str, Vec<Record<'a>>);

// Keep first-seen section order and native order within each section.
fn grouped_records<'a>(
    split: &'a SplitFrame,
    deck_rows: Option<&'a StaticRows<StaticDeck>>,
    map_rows: Option<&'a StaticRows<StaticMap>>,
) -> Result<Vec<RecordGroup<'a>>, String> {
    let public = &split.frame["public"];
    let dynamic = public["entities"]
        .as_array()
        .ok_or("Missing public entities")?;
    let mut groups = Vec::<RecordGroup>::new();
    let mut push = |entry: Record<'a>| -> Result<(), String> {
        let name = section(entry.0)?;
        if let Some((_, items)) = groups.iter_mut().find(|(k, _)| *k == name) {
            items.push(entry);
        } else {
            groups.push((name, vec![entry]));
        }
        Ok(())
    };
    for i in 0..=dynamic.len() {
        if i == split.deck_insert_pos {
            if let Some(deck) = &split.deck {
                for (index, e) in deck.entities_maps.iter().enumerate() {
                    push((e, deck_rows.map(|rows| rows.span(index))))?;
                }
            }
        }
        if i == split.map_insert_pos {
            if let Some(map) = &split.map {
                for (index, e) in map.entities_maps.iter().enumerate() {
                    push((e, map_rows.map(|rows| rows.span(index))))?;
                }
            }
        }
        if let Some(item) = dynamic.get(i) {
            push((item.as_object().ok_or("Invalid public record")?, None))?;
        }
    }
    if let Some(memory) = public["memory"].as_array() {
        for item in memory {
            push((item.as_object().ok_or("Invalid memory")?, None))?;
        }
    }
    Ok(groups)
}

#[cfg(test)]
pub fn encode(split: &SplitFrame, v: &Vocabulary) -> Result<Frame, String> {
    encode_after(split, v, None)
}

pub(super) fn encode_after(
    split: &SplitFrame,
    v: &Vocabulary,
    previous: Option<&Frame>,
) -> Result<Frame, String> {
    project(split, v, true, previous)
}

// Only the visibility of stable keys matters between published endpoints.
// Skip vocabulary transforms, entity rows, edges and policy / Critic inputs.
pub(super) fn evidence(split: &SplitFrame, v: &Vocabulary) -> Result<Frame, String> {
    project(split, v, false, None)
}

fn project(
    split: &SplitFrame,
    v: &Vocabulary,
    publish: bool,
    previous: Option<&Frame>,
) -> Result<Frame, String> {
    let public = &split.frame["public"];
    let mut out = Frame::default();
    let candidates = split.frame["legal"]["candidates"]
        .as_array()
        .ok_or("Missing legal candidates")?;
    if split.frame["boundary"] == "terminal" {
        if !candidates.is_empty() {
            return Err("Terminal with legal candidates".into());
        }
        out.outcome = match public["outcome"]["victory"].as_bool() {
            Some(true) => 1,
            Some(false) => 2,
            None => return Err("Unconfirmed terminal outcome".into()),
        };
        return Ok(out);
    }
    if candidates.is_empty() {
        return Err("Empty legal domain at a decision".into());
    }

    let (deck, map) = if publish {
        (
            StaticRows::prepare(
                split.deck.as_ref(),
                previous.and_then(|f| f.deck.as_ref()),
                v,
                |d| &d.entities_maps,
            )?,
            StaticRows::prepare(
                split.map.as_ref(),
                previous.and_then(|f| f.map.as_ref()),
                v,
                |m| &m.entities_maps,
            )?,
        )
    } else {
        (None, None)
    };
    let mut records = Vec::new();
    let mut refs = Refs::new();
    let mut enemies = 0;
    let enemy_key = |uid: &u32| format!("enemy:{}:{uid}", split.enemies.encounter);
    out.removed
        .extend(split.enemies.removed.iter().map(enemy_key));
    let combat = Map::from_iter([("entity_type".to_owned(), Value::from("combat"))]);
    for (name, items) in grouped_records(split, deck.as_deref(), map.as_deref())? {
        let start = out.count();
        if !publish && !matches!(name, "player" | "enemies" | "map_nodes") {
            continue;
        }
        let first = items[0].0;
        if name == "enemies" {
            enemies = items.len();
        }
        for (e, cached) in items {
            let row = out.count();
            if name == "enemies" && e.get("known") == Some(&Value::Bool(true)) {
                let pos = number(e, "position")? as usize;
                if let Some(uid) = split.enemies.active.get(pos) {
                    out.stable.insert(enemy_key(uid), row);
                }
            }
            if let Some(key) = e.get("ref").and_then(Value::as_str) {
                if publish && refs.insert(key, row).is_some() {
                    return Err(format!("Duplicate public reference {key}"));
                }
                if name == "map_nodes" {
                    if let Some(map) = &split.map {
                        out.stable.insert(format!("{}:{key}", map.unique_id), row);
                    }
                }
            }
            if publish {
                if let Some((rows, start, _)) = cached {
                    out.rows.append(rows, start, start + 1)?;
                } else {
                    out.rows.entity(v, e)?;
                }
                records.push((e, cached));
            }
        }
        if publish {
            out.section(v, name, start)?;
        }
        if name == "player" {
            let player = first;
            out.stable.insert("player".to_owned(), start);
            out.act = number(player, "act")?;
            out.floor = number(player, "floor")?;
            out.in_combat =
                public["phase"] == "combat" || player.get("round").is_some_and(Value::is_number);
            if publish && out.in_combat {
                let marker = out.count();
                out.rows.entity(v, &combat)?;
                records.push((&combat, None));
                out.section(v, "combat", marker)?;
            }
        }
    }
    if !publish {
        if !out.stable.contains_key("player") {
            return Err("Missing player at automatic step".into());
        }
        return Ok(out);
    }
    let player = resolve(&refs, "player")?;
    let start = out.count();
    let base = records.len();
    for row in 0..base {
        let e = records[row].0;
        let kind = e["entity_type"].as_str().ok_or("Invalid entity_type")?;
        if kind == "map_node" && e.get("current") == Some(&Value::Bool(true)) {
            out.edge(v, player, row as u32, "map_origin", -1)?;
        }
        if let Some(owner) = e.get("owner_ref").and_then(Value::as_str) {
            let relation = match kind {
                "displayed_variable" => "parameter",
                "intent" | "orb" | "potion" | "power" | "relic" => kind,
                "summon" => "pet",
                _ => "owner",
            };
            out.edge(v, resolve(&refs, owner)?, row as u32, relation, -1)?;
        } else if kind == "summon" {
            out.edge(v, player, row as u32, "pet", -1)?;
        }
        if kind == "bundle" {
            for (pos, card) in e["cards"]
                .as_array()
                .ok_or("Missing bundle cards")?
                .iter()
                .enumerate()
            {
                let face = card.as_object().ok_or("Invalid bundle card")?;
                out.edge(v, row as u32, out.count(), "bundle_card", pos as i32)?;
                out.rows.entity(v, face)?;
                records.push((face, None));
            }
        }
    }
    out.section(v, "bundle_cards", start)?;
    let rels = public["relations"]
        .as_array()
        .ok_or("Missing public relations")?;
    for i in 0..=rels.len() {
        if i == split.map_rel_insert_pos {
            if let Some(map) = &split.map {
                for (src, dst, role) in &map.relations {
                    out.relation(v, &refs, src, dst, role)?;
                }
            }
        }
        if let Some(r) = rels.get(i) {
            out.relation(
                v,
                &refs,
                r["source"].as_str().ok_or("Missing relation source")?,
                r["target"].as_str().ok_or("Missing relation target")?,
                r["role"].as_str().ok_or("Missing relation role")?,
            )?;
        }
    }
    if let Some(context) = public["selection_context"].as_object() {
        out.selection(v, &refs, context)?;
    }
    let previews = out.attachments(v, &refs, &records)?;
    for (i, c) in candidates.iter().enumerate() {
        out.candidate(v, &refs, &records, &previews, c)
            .map_err(|err| format!("Candidate {i}: {err}"))?;
    }
    if let Some(items) = split.frame["privileged"].as_array() {
        out.critic = critic_rows(v, items, enemies);
    }
    out.deck = deck;
    out.map = map;
    Ok(out)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;

    pub(in crate::training) fn vocab() -> Vocabulary {
        fn table(keys: &[&str]) -> HashMap<String, u32> {
            keys.iter()
                .enumerate()
                .map(|(i, k)| (k.to_string(), i as u32 + 1))
                .collect()
        }
        Vocabulary {
            ids: table(&[
                "kind:player",
                "kind:enemy",
                "kind:card",
                "kind:preview",
                "kind:selection",
                "num:damage",
                "def:CARD.A",
                "kind:map_node",
            ]).into_iter().collect(),
            transforms: [("damage".into(), "linear".into())].into_iter().collect(),
            verbs: table(&[
                "PLAY_CARD",
                "FINISH_SELECTION",
                "CANCEL",
                "SELECT_ONE",
                "MOVE_TO_NODE",
            ]),
            sections: table(&[
                "player",
                "enemies",
                "hand",
                "previews",
                "selection",
                "map_nodes",
            ]),
            relations: table(&[
                "target_damage",
                "preview_target",
                "selected",
                "map_origin",
                "map_child",
            ]),
            roles: table(&[
                "source",
                "target",
                "target_preview",
                "map_node",
                "row",
                "col",
            ]),
            moves: table(&["STUNNED"]),
            ..Default::default()
        }
    }

    pub(in crate::training) fn split(entities: Value, candidates: Value) -> SplitFrame {
        let mut frame = json!({
            "boundary":"decision",
            "public":{"entities":[{"entity_type":"player","ref":"player","act":1,"floor":2}],"relations":[]},
            "legal":{"candidates": candidates}
        });
        frame["public"]["entities"]
            .as_array_mut()
            .unwrap()
            .extend(entities.as_array().unwrap().iter().cloned());
        SplitFrame {
            frame,
            enemies: Default::default(),
            deck: None,
            map: None,
            deck_insert_pos: 1,
            map_insert_pos: 1,
            map_rel_insert_pos: 0,
        }
    }

    #[test]
    fn fan_of_knives_changes_shiv_targeting_in_the_same_hand() {
        use crate::sim::engine::NativeTrainingEngine;
        use sts2_content::cards::spec_index::card_pod_from_id;
        use sts2_core::cards::CardId;

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_split("SILENT", "GRP-97730-3-2", 0).unwrap();
        engine.step_index_split(0).unwrap();
        let run = &mut engine.current.as_mut().unwrap().game.run_state;
        run.master_deck = [CardId::Shiv, CardId::FanOfKnivesCard]
            .map(|id| card_pod_from_id(id, false).unwrap())
            .to_vec();
        // Resolve the opening card selection and enter the first fight.
        engine.step_index_split(0).unwrap();
        engine.step_index_split(0).unwrap();
        let mut frame = engine.step_index_split(0).unwrap();
        let mut v = vocab();
        v.ids.insert("def:CARD.SHIV".into(), 9);
        v.relations.insert("owner".into(), 6);
        for (expected, targets) in [
            ("AnyEnemy", json!(["creature:1"])),
            ("AllEnemies", json!([])),
        ] {
            let entities = frame.frame["public"]["entities"].as_array().unwrap();
            let candidates = frame.frame["legal"]["candidates"].as_array().unwrap();
            let shivs: Vec<_> = entities
                .iter()
                .filter(|e| e["content_id"] == "CARD.SHIV" && e["zone"] == "hand")
                .collect();
            assert_eq!(shivs.len(), if expected == "AnyEnemy" { 1 } else { 5 });
            for shiv in shivs {
                let play = candidates
                    .iter()
                    .find(|c| c["source_refs"][0] == shiv["ref"])
                    .unwrap();
                assert_eq!(play["target_refs"], targets);
                let sample = split(
                    json!([{"entity_type":"enemy","ref":"creature:1"}, shiv]),
                    json!([play]),
                );
                encode(&sample, &v).unwrap();
                assert_eq!(shiv["target_type"], expected);
            }
            if expected == "AnyEnemy" {
                let fan = entities
                    .iter()
                    .find(|e| e["content_id"] == "CARD.FAN_OF_KNIVES")
                    .unwrap();
                let index = candidates
                    .iter()
                    .position(|c| c["source_refs"][0] == fan["ref"])
                    .unwrap();
                frame = engine.step_index_split(index).unwrap();
            }
        }
    }

    #[test]
    fn target_preview_follows_operands_not_candidate_order() {
        let v = vocab();
        let a = json!({"target_refs":["a"],"damage":6});
        let b = json!({"target_refs":["b"],"damage":9});
        let mut s = split(
            json!([
                {"entity_type":"enemy","ref":"a"},{"entity_type":"enemy","ref":"b"},
                {"entity_type":"card","zone":"hand","ref":"card:0","target_type":"AnyEnemy","public_previews":[a,b]}
            ]),
            json!([
                {"verb":"PLAY_CARD","source_refs":["card:0"],"target_refs":["b"],"public_previews":[b]},
                {"verb":"PLAY_CARD","source_refs":["card:0"],"target_refs":["a"],"public_previews":[a]}
            ]),
        );
        let out = encode(&s, &v).unwrap();
        assert_eq!(out.stable, HashMap::from([("player".into(), 0)]));
        assert_eq!(
            out.operands,
            [
                [0, 1, 0, 3],
                [0, 2, 0, 2],
                [0, 3, 0, 5],
                [1, 1, 0, 3],
                [1, 2, 0, 1],
                [1, 3, 0, 4]
            ]
        );
        assert_eq!(out.rows.weights[out.rows.offsets[6] as usize - 1], 9.);
        assert_eq!(out.rows.weights[out.rows.offsets[5] as usize - 1], 6.);
        let c = &mut s.frame["legal"]["candidates"][0];
        c["target_refs"] = json!([]);
        assert!(encode(&s, &v).is_err());
        s.frame["legal"]["candidates"][0]["verb"] = json!("UNKNOWN");
        assert!(encode(&s, &v).err().unwrap().contains("UNKNOWN"));
    }

    #[test]
    fn selection_entity_keeps_bounds_controls_and_ordered_edges() {
        let mut v = vocab();
        for field in ["min_total", "max_total", "selected_count"] {
            v.transforms.insert(field.into(), "linear".into());
        }
        v.categories
            .extend(["can_cancel".into(), "can_finish".into()]);
        for (i, name) in [
            "state:min_total:zero",
            "num:max_total",
            "num:selected_count",
            "cat:can_cancel:true",
            "cat:can_finish:true",
            "state:selected_count:zero",
        ]
        .iter()
        .enumerate()
        {
            v.ids.insert((*name).into(), i as u32 + 9);
        }
        let mut s = split(
            json!([
                {"entity_type":"card","zone":"hand","ref":"a"},{"entity_type":"card","zone":"hand","ref":"b"}
            ]),
            json!([
                {"verb":"FINISH_SELECTION","source_refs":[],"target_refs":[]},
                {"verb":"CANCEL","source_refs":[],"target_refs":[]}
            ]),
        );
        s.frame["public"]["selection_context"] = json!({"min_total":0,"max_total":2,"can_cancel":true,"can_finish":true,"selected_refs":["b","a"],"selected_count":2});
        let out = encode(&s, &v).unwrap();
        assert_eq!(out.sections.last(), Some(&[5, 1]));
        let terms = out
            .rows
            .indices
            .iter()
            .copied()
            .zip(out.rows.weights.iter().copied())
            .skip(out.rows.offsets[3] as usize)
            .collect::<Vec<_>>();
        for term in [(5, 1.), (9, 1.), (10, 2.), (11, 2.), (12, 1.), (13, 1.)] {
            assert!(terms.contains(&term));
        }
        assert_eq!(out.edges, [[3, 2, 3, 0], [3, 1, 3, 1]]);
        assert_eq!(out.operations, [2, 3]);
        s.frame["public"]["selection_context"]["selected_count"] = json!(0);
        assert!(encode(&s, &v).is_err());
        s.frame["public"]["selection_context"]["selected_refs"] = json!([]);
        let empty = encode(&s, &v).unwrap();
        assert!(empty.rows.indices.contains(&14));
        assert!(empty.edges.is_empty());
    }

    #[test]
    fn projecting_future_encounters_keeps_cross_act_gaps_and_missing_symbols() {
        let future = json!([
            {"kind":"event","act":0,"order":0},
            {"kind":"normal","act":0,"order":0,"symbol":"CARD.A"},
            {"kind":"normal","act":0,"order":1,"symbol":"CARD.UNKNOWN"},
            {"kind":"elite","act":0,"order":1,"symbol":"CARD.A"},
            {"kind":"normal","act":1,"order":0,"symbol":"CARD.A"},
            {"kind":"normal","act":1,"order":4,"symbol":"CARD.A"},
            {"kind":"elite","act":1,"order":0,"symbol":"CARD.A"},
            {"kind":"boss","act":1,"order":0}
        ]);
        let all = future.as_array().unwrap();
        let projected = critic_future(all).cloned().collect::<Vec<_>>();
        assert_eq!(projected.len(), 5);
        assert_eq!(critic_rows(&vocab(), &projected, 0), critic_rows(&vocab(), all, 0));
    }

    #[test]
    fn privileged_queues_keep_gaps_and_normalize_stun() {
        let items = json!([
            {"kind":"draw","symbol":"CARD.A","order":0},
            {"kind":"draw","symbol":"CARD.UNKNOWN","order":1},
            {"kind":"draw","symbol":"CARD.A","order":3},
            {"kind":"selected_move","symbol":"MOVE:TEST.STUNNED","order":1}
        ]);
        assert_eq!(
            critic_rows(&vocab(), items.as_array().unwrap(), 2),
            [[0, 7, 0], [0, 0, 0], [0, 0, 0], [0, 7, 0], [3, 1, 1]]
        );
    }

    #[test]
    fn enemy_identity_survives_reordering_but_not_concealment_or_a_new_encounter() {
        let v = vocab();
        let mut s = split(
            json!([
                {"entity_type":"enemy","ref":"creature:1","known":true,"position":0},
                {"entity_type":"enemy","ref":"creature:2","known":true,"position":1}
            ]),
            json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
        );
        s.enemies.encounter = 1;
        s.enemies.active = vec![13, 18];
        let first = encode(&s, &v).unwrap();
        s.enemies.active.swap(0, 1);
        let next = encode(&s, &v).unwrap();
        assert_eq!(first.stable["enemy:1:13"], 1);
        assert_eq!(next.stable["enemy:1:13"], 2);
        s.frame["public"]["entities"][2]["known"] = json!(false);
        let hidden = encode(&s, &v).unwrap();
        assert!(!hidden.stable.contains_key("enemy:1:13"));
        assert!(hidden.removed.is_empty());
        s.frame["public"]["entities"].as_array_mut().unwrap().pop();
        s.enemies.active.pop();
        s.enemies.removed.push(13);
        let gone = encode(&s, &v).unwrap();
        assert_eq!(gone.removed, ["enemy:1:13"]);
        s.enemies.encounter = 2;
        s.enemies.removed.clear();
        assert!(!encode(&s, &v).unwrap().stable.contains_key("enemy:1:18"));
    }

    #[test]
    fn map_origin_and_legal_coordinates_come_from_the_borrowed_snapshot() {
        use crate::sim::engine::StaticMap;
        use std::sync::Arc;
        let v = vocab();
        let mut s = split(
            json!([]),
            json!([{"verb":"MOVE_TO_NODE","source_refs":["b"],"target_refs":[]}]),
        );
        let map = |unique_id| {
            Arc::new(StaticMap {
            unique_id,
            entities_maps: vec![
                json!({"entity_type":"map_node","ref":"a","current":true,"visited":true,"col":1,"floor":2}),
                json!({"entity_type":"map_node","ref":"b","current":false,"visited":false,"col":4,"floor":3})
            ].into_iter().map(|e|e.as_object().unwrap().clone()).collect(),
            node_refs: ahash::AHashSet::new(),
            relations: vec![("a".into(),"b".into(),"map_edge".into())],
            entities_json: vec![], relations_json: vec![]
        })
        };
        s.map = Some(map(5));
        let old = encode(&s, &v).unwrap();
        assert_eq!(old.edges, [[0, 1, 4, -1], [1, 2, 5, -1]]);
        assert_eq!(old.operands, [[0, 4, 0, 2], [0, 5, 1, 3], [0, 6, 1, 4]]);
        s.frame["public"]["entities"]
            .as_array_mut()
            .unwrap()
            .push(json!({"entity_type":"enemy","ref":"e"}));
        s.map_insert_pos = 2;
        let moved = encode_after(&s, &v, Some(&old)).unwrap();
        assert!(Arc::ptr_eq(
            old.map.as_ref().unwrap(),
            moved.map.as_ref().unwrap()
        ));
        assert_eq!(moved.edges, [[0, 2, 4, -1], [2, 3, 5, -1]]);
        assert_eq!(moved.operands[0], [0, 4, 0, 3]);
        let mut next = map(6);
        let nodes = &mut Arc::get_mut(&mut next).unwrap().entities_maps;
        nodes[0].insert("current".into(), json!(false));
        nodes[1].insert("current".into(), json!(true));
        s.map = Some(next);
        let new = encode_after(&s, &v, Some(&moved)).unwrap();
        assert!(!Arc::ptr_eq(
            new.map.as_ref().unwrap(),
            moved.map.as_ref().unwrap()
        ));
        assert_eq!(new.edges[0], [0, 3, 4, -1]);
        assert_eq!(old.stable["5:b"], 2);
        assert!(!new.stable.contains_key("5:b"));
    }

    #[test]
    fn deck_recipes_reuse_only_the_same_vocabulary_and_snapshot() {
        let vocabulary = |id| {
            let mut v = vocab();
            v.ids.insert("def:CARD.A".into(), id);
            v.ids.insert("effect:operation:damage".into(), 30);
            v.sections.insert("deck".into(), 20);
            v.sections.insert("effects".into(), 21);
            v.relations.insert("effect".into(), 22);
            v.effects.insert(
                "CARD.A".into(),
                vec![[("operation".into(), "damage".into())].into()],
            );
            v
        };
        let deck = |damage| {
            Arc::new(StaticDeck {
            entities_maps:vec![json!({"entity_type":"card","ref":"d","zone":"deck","content_id":"CARD.A","damage":damage}).as_object().unwrap().clone()],
            pile_summary:None, card_refs:ahash::AHashSet::new(), card_count:1, entities_json:vec![]
        })
        };
        let v = vocabulary(40);
        let mut s = split(
            json!([{"entity_type":"card","ref":"h","zone":"hand","damage":9}]),
            json!([{"verb":"PLAY_CARD","source_refs":["h"],"target_refs":[]}]),
        );
        s.deck = Some(deck(7));
        let old = encode(&s, &v).unwrap();
        s.frame["public"]["entities"][1]["damage"] = json!(14);
        let next = encode_after(&s, &v, Some(&old)).unwrap();
        assert!(Arc::ptr_eq(
            next.deck.as_ref().unwrap(),
            old.deck.as_ref().unwrap()
        ));
        assert_eq!(next.rows.offsets, [0, 1, 4, 6, 7]);
        assert_eq!(next.rows.indices, [1, 3, 40, 6, 3, 6, 30]);
        assert_eq!(next.rows.weights, [1., 1., 1., 7., 1., 14., 1.]);
        assert_eq!(next.edges, [[1, 3, 22, 0]]);
        let changed = encode_after(&s, &vocabulary(45), Some(&next)).unwrap();
        assert_eq!(changed.rows.indices[2], 45);
        s.deck = Some(deck(11));
        let updated = encode_after(&s, &v, Some(&next)).unwrap();
        assert_eq!(updated.rows.weights[3], 11.);
        assert_eq!(old.rows.weights, [1., 1., 1., 7., 1., 9., 1.]);
        assert!(old.deck.as_ref().unwrap().source.upgrade().is_none());
    }

    #[test]
    fn no_candidates_is_not_a_loss() {
        let v = vocab();
        let mut s = split(json!([]), json!([]));
        assert!(encode(&s, &v).is_err());
        s.frame["boundary"] = json!("terminal");
        s.frame["public"] = json!({"phase":"terminal"});
        assert!(encode(&s, &v).is_err());
        s.frame["public"]["outcome"] = json!({"victory":false});
        let out = encode(&s, &v).unwrap();
        assert_eq!(out.outcome, 2);
        assert_eq!(out.count(), 0);
    }
}
