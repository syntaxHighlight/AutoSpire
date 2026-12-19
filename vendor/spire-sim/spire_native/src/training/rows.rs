use super::Vocabulary;
use serde_json::{Map, Value};

type Entity = Map<String, Value>;
type Table<T> = std::collections::HashMap<String, T, super::SymbolHasher>;

struct TwoHot {
    anchors: Vec<f64>,
    bins: Vec<Option<u32>>,
}

struct Number {
    field: String,
    transform: String,
    scaled_log_divisor: f64,
    value: Option<u32>,
    zero: Option<u32>,
    unknown: Option<u32>,
    na: Option<u32>,
    two_hot: Option<TwoHot>,
}

struct Effect {
    symbols: Result<Vec<u32>, String>,
    parameter: Option<(String, String)>,
}

// Resolve qualified keys once per immutable vocabulary. Missing symbols still
// fail only when a public reading needs them, including in partial test plans.
#[derive(Default)]
pub(super) struct Projection {
    kinds: Table<u32>,
    definitions: Table<u32>,
    characters: Table<u32>,
    categories: Table<Table<u32>>,
    numbers: Table<Number>,
    stats: Table<Number>,
    effects: Table<Vec<Effect>>,
}

impl Vocabulary {
    pub(super) fn projection(&self) -> &Projection {
        self.projection.get_or_init(|| Projection::compile(self))
    }
}

impl Projection {
    fn compile(v: &Vocabulary) -> Self {
        let mut p = Self::default();
        for (key, &id) in &v.ids {
            if let Some(kind) = key.strip_prefix("kind:") {
                p.kinds.insert(kind.to_owned(), id);
            } else if let Some(name) = key.strip_prefix("def:") {
                p.definitions.insert(name.to_owned(), id);
                if let Some(character) = name.strip_prefix("CHARACTER.") {
                    p.characters.insert(character.to_owned(), id);
                }
            } else if let Some((field, value)) =
                key.strip_prefix("cat:").and_then(|s| s.split_once(':'))
            {
                p.categories
                    .entry(field.to_owned())
                    .or_default()
                    .insert(value.to_owned(), id);
            }
        }
        let scaled_log_divisor = if v.scaled_log_divisor > 0.0 {
            v.scaled_log_divisor
        } else {
            4.0
        };
        for (field, transform) in &v.transforms {
            let two_hot = transform.strip_prefix("two_hot:").and_then(|profile| {
                let anchors = v.anchors.get(profile)?.clone();
                let bins = (0..anchors.len())
                    .map(|k| v.ids.get(&format!("num:{field}:bin:{k}")).copied())
                    .collect();
                Some(TwoHot { anchors, bins })
            });
            let number = Number {
                field: field.clone(),
                transform: transform.clone(),
                scaled_log_divisor,
                value: v.ids.get(&format!("num:{field}")).copied(),
                zero: v.ids.get(&format!("state:{field}:zero")).copied(),
                unknown: v.ids.get(&format!("state:{field}:unknown")).copied(),
                na: v.ids.get(&format!("state:{field}:na")).copied(),
                two_hot,
            };
            if let Some(name) = field.strip_prefix("stats.") {
                p.stats.insert(name.to_owned(), number);
            } else {
                p.numbers.insert(field.clone(), number);
            }
        }
        for (source, effects) in &v.effects {
            let mut compiled = Vec::with_capacity(effects.len());
            for effect in effects {
                let symbols = effect
                    .iter()
                    .filter(|(field, _)| field.as_str() != "parameter")
                    .map(|(field, value)| {
                        let key = if field == "object" {
                            format!("def:{value}")
                        } else {
                            format!("effect:{field}:{value}")
                        };
                        v.ids
                            .get(&key)
                            .copied()
                            .ok_or_else(|| format!("Unknown training symbol {key}"))
                    })
                    .collect();
                let parameter = effect
                    .get("parameter")
                    .map(|name| (name.clone(), format!("stats.{name}")));
                compiled.push(Effect { symbols, parameter });
            }
            p.effects.insert(source.clone(), compiled);
        }
        p
    }
}

pub struct Rows {
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
}

impl Default for Rows {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            indices: Vec::new(),
            weights: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
enum Reading<'a> {
    Value(&'a Value),
    Absent,
    Unknown,
    Na,
}

struct Reader<'a> {
    entity: &'a Entity,
    applicable: Option<&'a Entity>,
    known: Option<&'a Entity>,
}

fn masked(masks: Option<&Entity>, key: &str) -> bool {
    masks.and_then(|m| m.get(key)) == Some(&Value::Bool(false))
}

impl<'a> Reader<'a> {
    fn new(entity: &'a Entity) -> Self {
        Self {
            entity,
            applicable: entity.get("applicable_masks").and_then(Value::as_object),
            known: entity.get("known_masks").and_then(Value::as_object),
        }
    }

    fn get(&self, key: &str) -> Reading<'a> {
        self.read(key, self.entity.get(key))
    }

    fn read(&self, key: &str, raw: Option<&'a Value>) -> Reading<'a> {
        if masked(self.applicable, key)
            || raw.and_then(|x| x.get("applicable")) == Some(&Value::Bool(false))
        {
            return Reading::Na;
        }
        if masked(self.known, key)
            || (key == "counter" && self.entity.get("counter_visible") == Some(&Value::Bool(false)))
            || raw.and_then(|x| x.get("known")) == Some(&Value::Bool(false))
        {
            return Reading::Unknown;
        }
        match raw {
            None => Reading::Absent,
            Some(x) => match x.get("value").unwrap_or(x) {
                Value::Null => Reading::Absent,
                value => Reading::Value(value),
            },
        }
    }
}

fn visible(e: &Entity) -> bool {
    ["known", "revealed", "applicable"]
        .iter()
        .all(|&k| e.get(k) != Some(&Value::Bool(false)))
}

fn stat_entity<'a>(
    e: &Reader,
    stats: &Reader<'a>,
    name: &str,
    field: &str,
    raw: Option<&'a Value>,
) -> Reading<'a> {
    if masked(e.applicable, field) {
        return Reading::Na;
    }
    if masked(e.known, field) {
        return Reading::Unknown;
    }
    if raw.is_none() || !visible(stats.entity) {
        return Reading::Absent;
    }
    match stats.read(name, raw) {
        Reading::Value(x) if !x.is_number() => Reading::Absent,
        reading => reading,
    }
}

fn stat_effect<'a>(
    e: &Reader,
    stats: &Reader<'a>,
    name: &str,
    field: &str,
    raw: Option<&'a Value>,
) -> Reading<'a> {
    if masked(e.applicable, field) {
        return Reading::Na;
    }
    if raw.is_none() || !visible(stats.entity) || masked(e.known, field) {
        return Reading::Unknown;
    }
    match stats.read(name, raw) {
        Reading::Absent => Reading::Unknown,
        Reading::Value(x) if !x.is_number() => Reading::Unknown,
        reading => reading,
    }
}

fn is_source(kind: &str) -> bool {
    matches!(
        kind,
        "card" | "power" | "relic" | "potion" | "enemy" | "summon" | "orb" | "event"
    )
}

impl Rows {
    pub(super) fn append(&mut self, rows: &Rows, start: usize, end: usize) -> Result<(), String> {
        if start == end {
            return Ok(());
        }
        let base = rows.offsets[start];
        let range = base as usize..rows.offsets[end] as usize;
        let offset = *self.offsets.last().unwrap();
        offset
            .checked_add(rows.offsets[end] - base)
            .ok_or("Too many training features")?;
        self.indices.extend_from_slice(&rows.indices[range.clone()]);
        self.weights.extend_from_slice(&rows.weights[range]);
        self.offsets.extend(
            rows.offsets[start + 1..=end]
                .iter()
                .map(|&x| offset + (x - base)),
        );
        Ok(())
    }

    fn push(&mut self, id: u32, weight: f32) {
        self.indices.push(id);
        self.weights.push(weight);
    }

    fn symbol(&mut self, ids: &Table<u32>, prefix: &str, key: &str) -> Result<(), String> {
        let id = ids
            .get(key)
            .ok_or_else(|| format!("Unknown training symbol {prefix}{key}"))?;
        self.push(*id, 1.);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), String> {
        self.offsets.push(
            self.indices
                .len()
                .try_into()
                .map_err(|_| "Too many training features")?,
        );
        Ok(())
    }

    fn category(&mut self, p: &Projection, field: &str, value: &str) {
        if let Some(id) = p
            .categories
            .get(field)
            .and_then(|ids| ids.get(value).or_else(|| ids.get("?")))
        {
            self.push(*id, 1.);
        }
    }

    fn number(&mut self, number: &Number, reading: Reading) -> Result<(), String> {
        let field = &number.field;
        let transform = &number.transform;
        let state = |rows: &mut Self, id: Option<u32>, name: &str| {
            let id = id.ok_or_else(|| format!("Unknown training symbol state:{field}:{name}"))?;
            rows.push(id, 1.);
            Ok(())
        };
        let x = match reading {
            Reading::Absent => return Ok(()),
            Reading::Na => return state(self, number.na, "na"),
            Reading::Unknown => return state(self, number.unknown, "unknown"),
            Reading::Value(value) => value
                .as_f64()
                .ok_or_else(|| format!("Expected numeric field {field}"))?,
        };
        if x == 0. {
            return state(self, number.zero, "zero");
        }
        if !x.is_finite() {
            return Err(format!("Unrepresentable training weight for {field}"));
        }
        if let Some(th) = &number.two_hot {
            let anchors = &th.anchors;
            let last = anchors.len() - 1;
            let bin = |k: usize| {
                th.bins[k].ok_or_else(|| format!("Unknown training symbol num:{field}:bin:{k}"))
            };
            if x < anchors[0] {
                let id = number
                    .value
                    .ok_or_else(|| format!("Unknown training number {field}"))?;
                self.push(bin(0)?, 1.);
                self.push(id, -((anchors[0] - x).ln_1p()) as f32);
                return Ok(());
            }
            if x > anchors[last] {
                let id = number
                    .value
                    .ok_or_else(|| format!("Unknown training number {field}"))?;
                self.push(bin(last)?, 1.);
                self.push(id, ((x - anchors[last]).ln_1p()) as f32);
                return Ok(());
            }
            let pos = anchors.partition_point(|&a| a < x);
            if pos < anchors.len() && (anchors[pos] - x).abs() <= 1e-9 {
                self.push(bin(pos)?, 1.);
                return Ok(());
            }
            let lo = pos - 1;
            if (x - anchors[lo]).abs() <= 1e-9 {
                self.push(bin(lo)?, 1.);
                return Ok(());
            }
            let hi = pos;
            let t = ((x - anchors[lo]) / (anchors[hi] - anchors[lo])) as f32;
            self.push(bin(lo)?, 1. - t);
            self.push(bin(hi)?, t);
            return Ok(());
        }
        let weight = match transform.as_str() {
            "linear" => x,
            "signed_log" => x.signum() * x.abs().ln_1p(),
            "scaled_signed_log" => x.signum() * x.abs().ln_1p() / number.scaled_log_divisor,
            _ => return Err(format!("Unknown transform {transform} for {field}")),
        } as f32;
        if !weight.is_finite() {
            return Err(format!("Unrepresentable training weight for {field}"));
        }
        let id = number
            .value
            .ok_or_else(|| format!("Unknown training number {field}"))?;
        self.push(id, weight);
        Ok(())
    }

    fn content(&mut self, p: &Projection, kind: &str, id: &str) -> Result<(), String> {
        if kind == "event_option" {
            if let Some(&sym) = p.categories.get("option").and_then(|ids| ids.get(id)) {
                self.push(sym, 1.);
                return Ok(());
            }
            if let Some((_, entry)) = id.rsplit_once(".options.") {
                if let Some(&sym) = p.definitions.get(&format!("RELIC.{entry}")) {
                    self.push(sym, 1.);
                    return Ok(());
                }
            }
            self.category(p, "option", id);
            return Ok(());
        }
        let field = match kind {
            "map_node" => "room_type",
            "displayed_variable" => "variable",
            "rest_option" => "rest",
            "event_state" => "event_state",
            "history_rule" if id.contains('.') => return self.symbol(&p.definitions, "def:", id),
            "reward" | "shop_item" if !id.contains('.') => kind,
            "history_rule"
            | "history_probability"
            | "tool"
            | "board_cell"
            | "reward_alternative" => kind,
            "reward" | "shop_item" => return self.symbol(&p.definitions, "def:", id),
            _ if is_source(kind) => return self.symbol(&p.definitions, "def:", id),
            _ => return Ok(()),
        };
        self.category(p, field, id);
        Ok(())
    }

    pub fn entity(&mut self, v: &Vocabulary, e: &Entity) -> Result<(), String> {
        let kind = e
            .get("entity_type")
            .and_then(Value::as_str)
            .ok_or("Missing entity_type")?;
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", kind)?;
        let shown = visible(e);
        let reader = Reader::new(e);
        if shown && kind == "card" {
            if let Some(cost) = p.numbers.get("cost") {
                let reading = match reader.get("cost") {
                    Reading::Absent => match e.get("cost") {
                        None => Reading::Na,
                        Some(_) => Reading::Unknown,
                    },
                    other => other,
                };
                self.number(cost, reading)?;
            }
        }
        for (field, raw) in e {
            let field = field.as_str();
            let read = || reader.read(field, Some(raw));
            if !shown && !matches!(field, "known" | "revealed" | "x" | "y") {
                continue;
            }
            match (kind, field) {
                ("card", "cost") => (),
                (_, "content_id") => {
                    if let Reading::Value(Value::String(id)) = read() {
                        self.content(p, kind, id)?;
                    }
                }
                ("player", "character") => {
                    if let Reading::Value(Value::String(id)) = read() {
                        self.symbol(&p.characters, "def:CHARACTER.", id)?;
                    }
                }
                ("displayed_variable", "names") | ("map_node", "encounter") => {
                    if let Reading::Value(Value::String(id)) = read() {
                        self.symbol(&p.definitions, "def:", id)?;
                    }
                }
                ("card" | "history_rule", "enchantment" | "affliction") => {
                    if let Reading::Value(Value::String(id)) = read() {
                        self.symbol(&p.definitions, "def:", id)?;
                    }
                }
                ("card", "rider_effect") => {
                    if let Reading::Value(Value::String(s)) = read() {
                        self.category(p, "rider_effect", s);
                    }
                }
                ("power", "saved_card") => {
                    if let Reading::Value(Value::Object(card)) = read() {
                        if let Some(id) = card.get("content_id").and_then(Value::as_str) {
                            self.symbol(&p.definitions, "def:", id)?;
                        }
                    }
                }
                (_, "stats") => {
                    if let Reading::Value(Value::Object(stats)) = read() {
                        let values = Reader::new(stats);
                        for (name, value) in stats {
                            if let Some(number) = p.stats.get(name) {
                                self.number(
                                    number,
                                    stat_entity(&reader, &values, name, &number.field, Some(value)),
                                )?;
                            }
                        }
                    }
                }
                _ if v.categories.contains(field) => match read() {
                    Reading::Absent | Reading::Na => (),
                    Reading::Unknown => self.category(p, field, "?"),
                    Reading::Value(Value::String(s)) => self.category(p, field, s),
                    Reading::Value(Value::Bool(b)) => {
                        self.category(p, field, if *b { "true" } else { "false" })
                    }
                    Reading::Value(Value::Array(values)) => {
                        for s in values.iter().filter_map(Value::as_str) {
                            self.category(p, field, s);
                        }
                    }
                    Reading::Value(_) => self.category(p, field, "?"),
                },
                ("enemy" | "summon", "hp" | "max_hp") => {
                    if let Some(number) = p.numbers.get(field) {
                        let reading = match read() {
                            Reading::Absent => Reading::Unknown,
                            other => other,
                        };
                        self.number(number, reading)?;
                    }
                }
                _ if !field.contains('.') => {
                    if let Some(number) = p.numbers.get(field) {
                        self.number(number, read())?;
                    }
                }
                _ => (),
            }
        }
        self.finish()
    }

    pub fn effects(&mut self, v: &Vocabulary, e: &Entity) -> Result<usize, String> {
        // A displayed name or a shop reference does not make this row the effect source.
        if !visible(e)
            || !e
                .get("entity_type")
                .and_then(Value::as_str)
                .is_some_and(is_source)
        {
            return Ok(0);
        }
        let reader = Reader::new(e);
        let Reading::Value(Value::String(source)) = reader.get("content_id") else {
            return Ok(0);
        };
        let p = v.projection();
        let Some(effects) = p.effects.get(source) else {
            return Ok(0);
        };
        let stats = match reader.get("stats") {
            Reading::Value(Value::Object(values)) => Some(Reader::new(values)),
            _ => None,
        };
        let amount = p.numbers.get("effect.amount");
        for effect in effects {
            for &id in effect.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let (Some((name, field)), Some(number)) = (&effect.parameter, amount) {
                let reading = match &stats {
                    Some(values) => {
                        stat_effect(&reader, values, name, field, values.entity.get(name))
                    }
                    _ => Reading::Unknown,
                };
                self.number(number, reading)?;
            }
            self.finish()?;
        }
        Ok(effects.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn vocabulary(keys: &[&str]) -> Vocabulary {
        let mut v = Vocabulary::default();
        for (i, key) in keys.iter().enumerate() {
            v.ids.insert(key.to_string(), i as u32);
        }
        v
    }

    #[test]
    fn cost_states_are_distinct() {
        let mut v = vocabulary(&[
            "kind:card",
            "def:CARD.BASH",
            "state:cost:zero",
            "state:cost:unknown",
            "state:cost:na",
            "num:cost",
        ]);
        v.transforms.insert("cost".into(), "signed_log".into());
        let mut rows = Rows::default();
        for (patch, id) in [
            (json!({"cost":0}), 2),
            (json!({"cost":null}), 3),
            (json!({"cost":9,"known_masks":{"cost":false}}), 3),
            (json!({}), 4),
            (json!({"cost":-1}), 5),
        ] {
            let mut e = json!({"entity_type":"card","content_id":"CARD.BASH"});
            e.as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            rows.entity(&v, e.as_object().unwrap()).unwrap();
            assert_eq!(rows.indices[rows.indices.len() - 3..], [0, id, 1]);
        }
        assert_eq!(rows.offsets, [0, 3, 6, 9, 12, 15]);
        assert_eq!(rows.weights[13], -std::f32::consts::LN_2);
    }

    #[test]
    fn variable_names_resolve_definitions_without_using_instance_references() {
        let v = vocabulary(&[
            "kind:displayed_variable",
            "cat:variable:Reward",
            "def:RELIC.A",
            "def:RELIC.B",
        ]);
        let mut rows = Rows::default();
        for reward in ["RELIC.A", "RELIC.B"] {
            let e = json!({"entity_type":"displayed_variable","content_id":"Reward","names":reward,"owner_ref":"option:1"});
            rows.entity(&v, e.as_object().unwrap()).unwrap();
        }
        assert_eq!(rows.indices, [0, 1, 2, 0, 1, 3]);
        let missing = json!({"entity_type":"displayed_variable","names":"RELIC.MISSING"});
        assert!(rows
            .entity(&v, missing.as_object().unwrap())
            .unwrap_err()
            .contains("RELIC.MISSING"));
    }

    #[test]
    fn categories_are_qualified_and_masked() {
        let mut v = vocabulary(&[
            "kind:selection",
            "cat:source:hand",
            "cat:destination:hand",
            "cat:order_matters:?",
            "cat:order_matters:true",
        ]);
        v.categories = ["source", "destination", "order_matters"]
            .map(String::from)
            .into_iter()
            .collect();
        let e = json!({"entity_type":"selection","source":"hand","destination":"hand","order_matters":true,"known_masks":{"order_matters":false}});
        let mut rows = Rows::default();
        rows.entity(&v, e.as_object().unwrap()).unwrap();
        rows.indices.sort_unstable();
        assert_eq!(rows.indices, [0, 1, 2, 3]);
    }

    #[test]
    fn nested_masks_and_category_fallback_preserve_public_row_order() {
        let mut v = vocabulary(&[
            "kind:relic",
            "def:RELIC.A",
            "state:counter:unknown",
            "cat:keywords:one:two",
            "cat:keywords:?",
            "state:stats.A:na",
            "state:stats.B:unknown",
            "num:stats.C",
        ]);
        v.categories.insert("keywords".into());
        for field in ["counter", "stats.A", "stats.B", "stats.C"] {
            v.transforms.insert(field.into(), "linear".into());
        }
        let e = json!({
            "content_id": "RELIC.A",
            "counter": 42, "counter_visible": false,
            "entity_type": "relic",
            "keywords": ["one:two", "unlisted", "one:two"],
            "stats": {"A": 1, "B": 2, "C": {"value": -3}, "known_masks": {"B": false}},
            "known_masks": {"stats.A": false},
            "applicable_masks": {"stats.A": false}
        });
        let mut rows = Rows::default();
        rows.entity(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.offsets, [0, 9]);
        assert_eq!(rows.indices, [0, 1, 2, 3, 4, 3, 5, 6, 7]);
        assert_eq!(rows.weights, [1., 1., 1., 1., 1., 1., 1., 1., -3.]);
    }

    #[test]
    fn missing_symbols_fail_only_when_requested_by_the_public_record() {
        let mut v = vocabulary(&["kind:card", "num:cost", "def:CARD.A"]);
        v.transforms.insert("cost".into(), "linear".into());
        v.effects.insert(
            "CARD.A".into(),
            vec![[("operation".into(), "damage".into())].into()],
        );
        let mut rows = Rows::default();
        let e = json!({"entity_type":"card","cost":1,"content_id":"CARD.A"});
        rows.entity(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices, [0, 1, 2]);
        let hidden = json!({"entity_type":"card","revealed":false,"content_id":"CARD.A"});
        assert_eq!(rows.effects(&v, hidden.as_object().unwrap()).unwrap(), 0);
        assert_eq!(
            rows.effects(&v, e.as_object().unwrap()).unwrap_err(),
            "Unknown training symbol effect:operation:damage"
        );
        let zero = json!({"entity_type":"card","cost":0});
        assert_eq!(
            rows.entity(&v, zero.as_object().unwrap()).unwrap_err(),
            "Unknown training symbol state:cost:zero"
        );
    }

    #[test]
    fn effect_parameters_follow_their_own_public_fields() {
        let mut v = vocabulary(&[
            "effect:operation:damage",
            "effect:operation:apply_power",
            "def:POWER.VULNERABLE_POWER",
            "effect:operation:draw",
            "effect:condition:enemy_intends_attack",
            "num:effect.amount",
            "state:effect.amount:unknown",
        ]);
        v.transforms.insert("effect.amount".into(), "linear".into());
        v.effects.insert(
            "CARD.BASH".into(),
            vec![
                [
                    ("operation".into(), "damage".into()),
                    ("parameter".into(), "Damage".into()),
                ]
                .into(),
                [
                    ("operation".into(), "apply_power".into()),
                    ("object".into(), "POWER.VULNERABLE_POWER".into()),
                    ("parameter".into(), "VulnerablePower".into()),
                ]
                .into(),
                [
                    ("operation".into(), "draw".into()),
                    ("condition".into(), "enemy_intends_attack".into()),
                ]
                .into(),
            ],
        );
        let mut e = json!({"entity_type":"card","content_id":"CARD.BASH","stats":{"Damage":8,"VulnerablePower":2}});
        let mut rows = Rows::default();
        assert_eq!(rows.effects(&v, e.as_object().unwrap()).unwrap(), 3);
        e["stats"] = json!({"Damage":2,"VulnerablePower":8});
        rows.effects(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.offsets, [0, 2, 5, 7, 9, 12, 14]);
        // Row 0: damage + amount(8); Row 1: apply_power + def:VULNERABLE + amount(2); Row 2: parameterless draw + condition
        assert_eq!(rows.indices, [0, 5, 2, 1, 5, 4, 3, 0, 5, 2, 1, 5, 4, 3]);
        assert_eq!(
            rows.weights,
            [1., 8., 1., 1., 2., 1., 1., 1., 2., 1., 1., 8., 1., 1.]
        );
        e["known_masks"] = json!({"stats.Damage":false});
        rows.effects(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[14..], [0, 6, 2, 1, 5, 4, 3]);
        e["stats"] = json!({"Damage":[9,1]});
        e["known_masks"] = json!({});
        rows.effects(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[21..], [0, 6, 2, 1, 6, 4, 3]);
        e["revealed"] = json!(false);
        assert_eq!(rows.effects(&v, e.as_object().unwrap()).unwrap(), 0);
        assert_eq!(rows.offsets.len(), 13);
    }

    #[test]
    fn absent_null_fields_emit_nothing_while_masked_fields_emit_unknown() {
        let mut v = vocabulary(&[
            "kind:card",
            "kind:player",
            "kind:enemy",
            "state:cost:unknown",
            "state:hp:unknown",
            "cat:lost_hp_this_turn:?",
        ]);
        v.categories.insert("lost_hp_this_turn".into());
        for field in ["cost", "hp", "affliction_amount", "enchantment_amount", "energy"] {
            v.transforms.insert(field.into(), "linear".into());
        }
        let mut rows = Rows::default();
        // Normal card with null affliction/enchantment amounts emits ONLY kind:card + state:cost:unknown (cost: null)
        let card = json!({
            "entity_type": "card",
            "cost": null,
            "affliction_amount": null,
            "enchantment_amount": null
        });
        rows.entity(&v, card.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[0..rows.offsets[1] as usize], &[0, 3]);

        // Out-of-combat player with null energy & lost_hp_this_turn emits ONLY kind:player
        let player = json!({"entity_type": "player", "energy": null, "lost_hp_this_turn": null});
        rows.entity(&v, player.as_object().unwrap()).unwrap();
        assert_eq!(
            &rows.indices[rows.offsets[1] as usize..rows.offsets[2] as usize],
            &[1]
        );

        // Beaten sentinel enemy with hp: null emits kind:enemy + state:hp:unknown
        let enemy = json!({"entity_type": "enemy", "hp": null});
        rows.entity(&v, enemy.as_object().unwrap()).unwrap();
        assert_eq!(
            &rows.indices[rows.offsets[2] as usize..rows.offsets[3] as usize],
            &[2, 4]
        );
    }

    #[test]
    fn resolves_enchantment_affliction_event_options_history_rule_and_saved_card() {
        let mut v = vocabulary(&[
            "kind:card",
            "kind:event_option",
            "kind:history_rule",
            "kind:power",
            "def:CARD.BASH",
            "def:ENCHANTMENT.SHARP",
            "def:AFFLICTION.BOUND",
            "def:RELIC.SILVER_CRUCIBLE",
            "def:POWER.NIGHTMARE_POWER",
            "cat:option:PROCEED",
            "cat:option:?",
            "cat:history_rule:question_previous_shop",
            "cat:history_rule:?",
        ]);
        v.categories = ["option", "history_rule"].map(String::from).into_iter().collect();
        let mut rows = Rows::default();

        let card = json!({
            "entity_type": "card",
            "content_id": "CARD.BASH",
            "enchantment": "ENCHANTMENT.SHARP",
            "affliction": "AFFLICTION.BOUND"
        });
        rows.entity(&v, card.as_object().unwrap()).unwrap();
        let mut card_ids = rows.indices[rows.offsets[0] as usize..rows.offsets[1] as usize].to_vec();
        card_ids.sort_unstable();
        assert_eq!(card_ids, [0, 4, 5, 6]);

        let neow_opt = json!({
            "entity_type": "event_option",
            "content_id": "NEOW.pages.INITIAL.options.SILVER_CRUCIBLE"
        });
        rows.entity(&v, neow_opt.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[rows.offsets[1] as usize..rows.offsets[2] as usize], [1, 7]);

        let proceed = json!({"entity_type": "event_option", "content_id": "PROCEED"});
        rows.entity(&v, proceed.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[rows.offsets[2] as usize..rows.offsets[3] as usize], [1, 9]);

        let history_card = json!({"entity_type": "history_rule", "content_id": "CARD.BASH"});
        rows.entity(&v, history_card.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[rows.offsets[3] as usize..rows.offsets[4] as usize], [2, 4]);

        let history_shop = json!({"entity_type": "history_rule", "content_id": "question_previous_shop"});
        rows.entity(&v, history_shop.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[rows.offsets[4] as usize..rows.offsets[5] as usize], [2, 11]);

        let nightmare = json!({
            "entity_type": "power",
            "content_id": "POWER.NIGHTMARE_POWER",
            "saved_card": {"content_id": "CARD.BASH"}
        });
        rows.entity(&v, nightmare.as_object().unwrap()).unwrap();
        let mut nm_ids = rows.indices[rows.offsets[5] as usize..rows.offsets[6] as usize].to_vec();
        nm_ids.sort_unstable();
        assert_eq!(nm_ids, [3, 4, 8]);
    }

    #[test]
    fn two_hot_and_scaled_signed_log_encode_exact_interpolated_and_out_of_range() {
        let mut v = Vocabulary::default();
        v.anchors.insert("small".into(), vec![0.0, 2.0, 6.0]);
        v.transforms.insert("hp".into(), "two_hot:small".into());
        v.transforms
            .insert("stats.Extra".into(), "scaled_signed_log".into());
        for (i, key) in [
            "kind:enemy",
            "num:hp",
            "state:hp:zero",
            "num:hp:bin:0",
            "num:hp:bin:1",
            "num:hp:bin:2",
            "num:stats.Extra",
        ]
        .into_iter()
        .enumerate()
        {
            v.ids.insert(key.into(), i as u32);
        }
        let mut rows = Rows::default();
        // Exact anchor hit: hp = 2 -> 1-hot bin:1
        let exact = json!({"entity_type": "enemy", "hp": 2});
        rows.entity(&v, exact.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[..], &[0, 4]);
        assert_eq!(&rows.weights[..], &[1.0, 1.0]);

        // Interior interpolation: hp = 3 -> 0.75 * bin:1 + 0.25 * bin:2
        rows = Rows::default();
        let interp = json!({"entity_type": "enemy", "hp": 3});
        rows.entity(&v, interp.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[..], &[0, 4, 5]);
        assert!((rows.weights[1] - 0.75).abs() < 1e-6);
        assert!((rows.weights[2] - 0.25).abs() < 1e-6);

        // Positive overflow: hp = 10 -> bin:2 (1.0) + num:hp (ln1p(4))
        rows = Rows::default();
        let over = json!({"entity_type": "enemy", "hp": 10});
        rows.entity(&v, over.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[..], &[0, 5, 1]);
        assert_eq!(rows.weights[1], 1.0);
        assert!((rows.weights[2] - 4.0f32.ln_1p()).abs() < 1e-6);

        // Negative underflow: hp = -3 -> bin:0 (1.0) + num:hp (-ln1p(3))
        rows = Rows::default();
        let under = json!({"entity_type": "enemy", "hp": -3});
        rows.entity(&v, under.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[..], &[0, 3, 1]);
        assert_eq!(rows.weights[1], 1.0);
        assert!((rows.weights[2] + 3.0f32.ln_1p()).abs() < 1e-6);

        // Zero state: hp = 0 -> state:hp:zero (1.0)
        rows = Rows::default();
        let zero = json!({"entity_type": "enemy", "hp": 0});
        rows.entity(&v, zero.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[..], &[0, 2]);
        assert_eq!(&rows.weights[..], &[1.0, 1.0]);

        // scaled_signed_log: stats.Extra = 15 -> ln1p(15) / 4
        rows = Rows::default();
        let extra = json!({"entity_type": "enemy", "stats": {"Extra": 15}});
        rows.entity(&v, extra.as_object().unwrap()).unwrap();
        assert_eq!(&rows.indices[..], &[0, 6]);
        assert!((rows.weights[1] - (15.0f64.ln_1p() / 4.0) as f32).abs() < 1e-6);
    }
}
