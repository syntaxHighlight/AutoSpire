use super::Vocabulary;
use serde_json::{Map, Value};

type Entity = Map<String, Value>;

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
    Unknown,
    Na,
}

fn masked(e: &Entity, masks: &str, key: &str) -> bool {
    e.get(masks)
        .and_then(|m| m.get(key))
        .and_then(Value::as_bool)
        == Some(false)
}

fn read<'a>(e: &'a Entity, key: &str) -> Reading<'a> {
    let raw = e.get(key);
    if masked(e, "applicable_masks", key)
        || raw.and_then(|x| x.get("applicable")) == Some(&Value::Bool(false))
    {
        return Reading::Na;
    }
    if masked(e, "known_masks", key)
        || (key == "counter" && e.get("counter_visible") == Some(&Value::Bool(false)))
        || raw.and_then(|x| x.get("known")) == Some(&Value::Bool(false))
    {
        return Reading::Unknown;
    }
    match raw {
        None => Reading::Na,
        Some(x) => match x.get("value").unwrap_or(x) {
            Value::Null => Reading::Unknown,
            value => Reading::Value(value),
        },
    }
}

fn visible(e: &Entity) -> bool {
    ["known", "revealed", "applicable"]
        .iter()
        .all(|&k| e.get(k) != Some(&Value::Bool(false)))
}

fn stat<'a>(e: &Entity, stats: &'a Entity, name: &str, field: &str) -> Reading<'a> {
    if masked(e, "applicable_masks", field) {
        return Reading::Na;
    }
    if !visible(stats) || masked(e, "known_masks", field) || !stats.contains_key(name) {
        return Reading::Unknown;
    }
    match read(stats, name) {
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

    fn symbol(&mut self, v: &Vocabulary, key: &str) -> Result<(), String> {
        let id = v
            .ids
            .get(key)
            .ok_or_else(|| format!("Unknown training symbol {key}"))?;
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

    fn category(&mut self, v: &Vocabulary, field: &str, value: &str) {
        if let Some(id) = v
            .ids
            .get(&format!("cat:{field}:{value}"))
            .or_else(|| v.ids.get(&format!("cat:{field}:?")))
        {
            self.push(*id, 1.);
        }
    }

    fn number(&mut self, v: &Vocabulary, field: &str, reading: Reading) -> Result<(), String> {
        let Some(transform) = v.transforms.get(field) else {
            return Ok(());
        };
        let x = match reading {
            Reading::Na => return self.symbol(v, &format!("state:{field}:na")),
            Reading::Unknown => return self.symbol(v, &format!("state:{field}:unknown")),
            Reading::Value(value) => value
                .as_f64()
                .ok_or_else(|| format!("Expected numeric field {field}"))?,
        };
        if x == 0. {
            return self.symbol(v, &format!("state:{field}:zero"));
        }
        let weight = match transform.as_str() {
            "linear" => x,
            "signed_log" => x.signum() * x.abs().ln_1p(),
            _ => return Err(format!("Unknown transform {transform} for {field}")),
        } as f32;
        if !weight.is_finite() {
            return Err(format!("Unrepresentable training weight for {field}"));
        }
        let id = v
            .ids
            .get(&format!("num:{field}"))
            .ok_or_else(|| format!("Unknown training number {field}"))?;
        self.push(*id, weight);
        Ok(())
    }

    fn content(&mut self, v: &Vocabulary, kind: &str, id: &str) -> Result<(), String> {
        let field = match kind {
            "map_node" => "room_type",
            "displayed_variable" => "variable",
            "rest_option" => "rest",
            "event_option" => "option",
            "reward" | "shop_item" if !id.contains('.') => kind,
            "history_rule"
            | "history_probability"
            | "tool"
            | "board_cell"
            | "reward_alternative" => kind,
            "reward" | "shop_item" => return self.symbol(v, &format!("def:{id}")),
            _ if is_source(kind) => return self.symbol(v, &format!("def:{id}")),
            _ => return Ok(()),
        };
        self.category(v, field, id);
        Ok(())
    }

    pub fn entity(&mut self, v: &Vocabulary, e: &Entity) -> Result<(), String> {
        let kind = e
            .get("entity_type")
            .and_then(Value::as_str)
            .ok_or("Missing entity_type")?;
        self.symbol(v, &format!("kind:{kind}"))?;
        let shown = visible(e);
        if shown && kind == "card" {
            self.number(v, "cost", read(e, "cost"))?;
        }
        for field in e.keys().map(String::as_str) {
            if !shown && !matches!(field, "known" | "revealed" | "x" | "y") {
                continue;
            }
            match (kind, field) {
                ("card", "cost") => (),
                (_, "content_id") => {
                    if let Reading::Value(Value::String(id)) = read(e, field) {
                        self.content(v, kind, id)?;
                    }
                }
                ("player", "character") => {
                    if let Reading::Value(Value::String(id)) = read(e, field) {
                        self.symbol(v, &format!("def:CHARACTER.{id}"))?;
                    }
                }
                ("displayed_variable", "names") | ("map_node", "encounter") => {
                    if let Reading::Value(Value::String(id)) = read(e, field) {
                        self.symbol(v, &format!("def:{id}"))?;
                    }
                }
                (_, "stats") => {
                    if let Reading::Value(Value::Object(stats)) = read(e, field) {
                        for name in stats.keys() {
                            let key = format!("stats.{name}");
                            self.number(v, &key, stat(e, stats, name, &key))?;
                        }
                    }
                }
                _ if v.categories.contains(field) => match read(e, field) {
                    Reading::Value(Value::String(s)) => self.category(v, field, s),
                    Reading::Value(Value::Bool(b)) => {
                        self.category(v, field, if *b { "true" } else { "false" })
                    }
                    Reading::Value(Value::Array(values)) => {
                        for s in values.iter().filter_map(Value::as_str) {
                            self.category(v, field, s);
                        }
                    }
                    _ => self.category(v, field, "?"),
                },
                _ if !field.contains('.') && v.transforms.contains_key(field) => {
                    self.number(v, field, read(e, field))?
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
        let Reading::Value(Value::String(source)) = read(e, "content_id") else {
            return Ok(0);
        };
        let Some(effects) = v.effects.get(source) else {
            return Ok(0);
        };
        let stats = read(e, "stats");
        for effect in effects {
            for (field, value) in effect {
                self.symbol(v, &format!("effect:{field}:{value}"))?;
            }
            if let Some(name) = effect.get("parameter") {
                let amount = match stats {
                    Reading::Value(Value::Object(values)) => {
                        stat(e, values, name, &format!("stats.{name}"))
                    }
                    _ => Reading::Unknown,
                };
                self.number(v, "effect.amount", amount)?;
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
    fn effect_parameters_follow_their_own_public_fields() {
        let mut v = vocabulary(&[
            "effect:operation:damage",
            "effect:parameter:Damage",
            "effect:operation:apply_power",
            "effect:parameter:VulnerablePower",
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
                    ("parameter".into(), "VulnerablePower".into()),
                ]
                .into(),
            ],
        );
        let mut e = json!({"entity_type":"card","content_id":"CARD.BASH","stats":{"Damage":8,"VulnerablePower":2}});
        let mut rows = Rows::default();
        assert_eq!(rows.effects(&v, e.as_object().unwrap()).unwrap(), 2);
        e["stats"] = json!({"Damage":2,"VulnerablePower":8});
        rows.effects(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.offsets, [0, 3, 6, 9, 12]);
        assert_eq!(rows.indices, [0, 1, 4, 2, 3, 4, 0, 1, 4, 2, 3, 4]);
        assert_eq!(
            rows.weights,
            [1., 1., 8., 1., 1., 2., 1., 1., 2., 1., 1., 8.]
        );
        e["known_masks"] = json!({"stats.Damage":false});
        rows.effects(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[12..], [0, 1, 5, 2, 3, 4]);
        e["stats"] = json!({"Damage":[9,1]});
        e["known_masks"] = json!({});
        rows.effects(&v, e.as_object().unwrap()).unwrap();
        assert_eq!(rows.indices[18..], [0, 1, 5, 2, 3, 5]);
        e["revealed"] = json!(false);
        assert_eq!(rows.effects(&v, e.as_object().unwrap()).unwrap(), 0);
        assert_eq!(rows.offsets.len(), 9);
    }
}
