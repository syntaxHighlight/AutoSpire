use super::schema::MEMORY_FIELDS;
use super::Vocabulary;
use crate::sim::public_cards::{
    dynamic_card_stat_kind, eval_dynamic_card_stat, DynamicCardStat, TypedCombatCard,
};
use crate::sim::typed::{
    TypedEnemy, TypedEntity, TypedHistoryProbability, TypedHistoryRule, TypedIntent,
    TypedKnownDrawPosition, TypedOrb, TypedOrbSlots, TypedPlayer, TypedPotion, TypedPower,
    TypedPreviousIntent, TypedRelic, TypedSummon,
};
use serde_json::{Map, Value};

type Entity = Map<String, Value>;
type Table<T> = std::collections::HashMap<String, T, super::SymbolHasher>;

#[derive(Clone, Copy)]
enum EffectParamKind {
    None,
    Dynamic(DynamicCardStat, Option<i64>),
    Static(Option<f64>),
}

struct CompiledCardEffect {
    symbols: Result<Vec<u32>, String>,
    param: EffectParamKind,
}

struct CompiledItemEffect {
    symbols: Result<Vec<u32>, String>,
    param: Option<(String, Option<f64>)>,
}

pub(super) struct CompiledItemFace {
    base_indices: Vec<u32>,
    base_weights: Vec<f32>,
    effects: Vec<CompiledItemEffect>,
}

pub(super) struct CompiledPowerFace {
    base_indices: Vec<u32>,
    base_weights: Vec<f32>,
    overridable_defaults: Vec<(String, f64)>,
    effects: Vec<CompiledItemEffect>,
}

pub(super) struct CompiledCardFace {
    base_indices: Vec<u32>,
    base_weights: Vec<f32>,
    dynamic_stats: Vec<(DynamicCardStat, String, Option<i64>)>,
    has_block_stat: bool,
    base_star_cost: Option<i64>,
    base_growth_scope: Option<String>,
    base_target_type: Option<String>,
    effects: Vec<CompiledCardEffect>,
}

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
    pub(super) kinds: Table<u32>,
    pub(super) definitions: Table<u32>,
    pub(super) card_defs: Table<u32>,
    pub(super) encounter_defs: Table<u32>,
    moves: std::collections::HashMap<(&'static str, &'static str), u32, super::SymbolHasher>,
    moves_by_upper: Table<Table<u32>>,
    characters: Table<u32>,
    categories: Table<Table<u32>>,
    numbers: Table<Number>,
    memory: Table<(usize, Number)>,
    stats: Table<Number>,
    effects: Table<Vec<Effect>>,
    cards: Table<[CompiledCardFace; 2]>,
    items: Table<CompiledItemFace>,
    powers: Table<CompiledPowerFace>,
}

impl Projection {
    pub(super) fn category_id(&self, v: &Vocabulary, field: &str, value: &str) -> Option<u32> {
        if !v.categories.contains(field) {
            return None;
        }
        self.categories
            .get(field)
            .and_then(|ids| ids.get(value).or_else(|| ids.get("?")))
            .copied()
    }

    pub(super) fn lookup_move(&self, class: &'static str, state: &'static str) -> Option<u32> {
        if let Some(&idx) = self.moves.get(&(class, state)) {
            return Some(idx);
        }
        if self.moves_by_upper.is_empty() {
            return None;
        }
        let mut buf = [0u8; 96];
        let upper = crate::sim::campaign::privileged::model_entry_into_buf(class, &mut buf)?;
        self.moves_by_upper.get(upper)?.get(state).copied()
    }
}

impl Vocabulary {
    pub(super) fn compile_projection(&self) -> Result<&Projection, String> {
        if let Some(p) = self.projection.get() {
            return Ok(p);
        }
        let compiled = Projection::compile(self)?;
        let _ = self.projection.set(compiled);
        Ok(self.projection.get().expect("projection just initialized"))
    }

    pub(super) fn projection(&self) -> &Projection {
        self.compile_projection()
            .expect("Vocabulary::projection compilation failed")
    }
}

impl Projection {
    fn compile(v: &Vocabulary) -> Result<Self, String> {
        let mut p = Self::default();
        for (key, &id) in &v.ids {
            if let Some(kind) = key.strip_prefix("kind:") {
                p.kinds.insert(kind.to_owned(), id);
            } else if let Some(name) = key.strip_prefix("def:") {
                p.definitions.insert(name.to_owned(), id);
                if let Some(card) = name.strip_prefix("CARD.") {
                    p.card_defs.insert(card.to_owned(), id);
                } else if let Some(enc) = name.strip_prefix("ENCOUNTER.") {
                    p.encounter_defs.insert(enc.to_owned(), id);
                } else if let Some(character) = name.strip_prefix("CHARACTER.") {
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
            } else if let Some(scope) = field.strip_prefix("memory.") {
                let index = MEMORY_FIELDS.iter().position(|&(_, _, s)| s == scope)
                    .ok_or_else(|| format!("Unknown run memory field {scope}"))?;
                p.memory.insert(scope.to_owned(), (index, number));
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
        // Precompile invariant card template features + effect templates once per Vocabulary.
        const DYNAMIC_CARD_FIELDS: &[&str] = &[
            "cost",
            "upgrade_level",
            "retain",
            "exhaust_on_next_play",
            "star_cost",
            "growth_scope",
            "target_type",
            "keywords",
            "stats",
            "enchantment",
            "enchantment_amount",
            "enchantment_status",
            "affliction",
            "affliction_amount",
            "replay_count",
            "displayed_block",
            "enchantment_block",
            "instance_plays_this_turn",
            "instance_plays_last_player_turn",
            "remaining_replays",
            "resolving_post_play",
            "zone",
            "position",
        ];
        for (card_id, forms) in &crate::sim::catalogs().cards {
            if !p.kinds.contains_key("card") || !p.definitions.contains_key(card_id) {
                continue;
            }
            let mut compiled_forms: Vec<CompiledCardFace> = Vec::with_capacity(2);
            for form in forms {
                let face = &form.face;
                let mut rows = Rows::default();
                rows.symbol(&p.kinds, "kind:", "card")?;
                let reader = Reader::new(face);
                for (field, raw) in face {
                    let f = field.as_str();
                    if DYNAMIC_CARD_FIELDS.contains(&f) {
                        continue;
                    }
                    let read = || reader.read(f, Some(raw));
                    match f {
                        "content_id" => {
                            if let Reading::Value(Value::String(id)) = read() {
                                rows.content(&p, "card", id)?;
                            }
                        }
                        "rider_effect" => {
                            if let Reading::Value(Value::String(s)) = read() {
                                rows.category(&p, "rider_effect", s);
                            }
                        }
                        _ if v.categories.contains(f) => match read() {
                            Reading::Absent | Reading::Na => (),
                            Reading::Unknown => rows.category(&p, f, "?"),
                            Reading::Value(Value::String(s)) => rows.category(&p, f, s),
                            Reading::Value(Value::Bool(b)) => {
                                rows.category(&p, f, if *b { "true" } else { "false" })
                            }
                            Reading::Value(Value::Array(values)) => {
                                for s in values.iter().filter_map(Value::as_str) {
                                    rows.category(&p, f, s);
                                }
                            }
                            Reading::Value(_) => rows.category(&p, f, "?"),
                        },
                        _ if !f.contains('.') => {
                            if let Some(number) = p.numbers.get(f) {
                                rows.number(number, read())?;
                            }
                        }
                        _ => (),
                    }
                }
                let mut dynamic_stats = Vec::new();
                let mut has_block_stat = false;
                let stats_obj = face.get("stats").and_then(Value::as_object);
                if let Some(stats) = stats_obj {
                    has_block_stat =
                        stats.contains_key("Block") || stats.contains_key("CalculatedBlock");
                    let values = Reader::new(stats);
                    for (name, value) in stats {
                        if let Some(kind) = dynamic_card_stat_kind(card_id, name) {
                            dynamic_stats.push((kind, name.clone(), value.as_i64()));
                            continue;
                        }
                        if let Some(number) = p.stats.get(name) {
                            rows.number(
                                number,
                                stat_entity(&reader, &values, name, &number.field, Some(value)),
                            )?;
                        }
                    }
                }
                let compiled_effects = p
                    .effects
                    .get(card_id)
                    .map(|effs| {
                        effs.iter()
                            .map(|eff| {
                                let param = match &eff.parameter {
                                    None => EffectParamKind::None,
                                    Some((name, _)) => {
                                        let raw = stats_obj.and_then(|s| s.get(name));
                                        if let Some(kind) = dynamic_card_stat_kind(card_id, name) {
                                            EffectParamKind::Dynamic(kind, raw.and_then(Value::as_i64))
                                        } else {
                                            EffectParamKind::Static(raw.and_then(Value::as_f64))
                                        }
                                    }
                                };
                                CompiledCardEffect {
                                    symbols: eff.symbols.clone(),
                                    param,
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                compiled_forms.push(CompiledCardFace {
                    base_indices: rows.indices,
                    base_weights: rows.weights,
                    dynamic_stats,
                    has_block_stat,
                    base_star_cost: face.get("star_cost").and_then(Value::as_i64),
                    base_growth_scope: face
                        .get("growth_scope")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    base_target_type: face
                        .get("target_type")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    effects: compiled_effects,
                });
            }
            if let Ok(arr) = <[CompiledCardFace; 2]>::try_from(compiled_forms) {
                p.cards.insert(card_id.clone(), arr);
            }
        }
        // Precompile invariant relic & potion templates + effect templates once per Vocabulary.
        for (item_id, face) in &crate::sim::catalogs().items {
            let is_relic = item_id.starts_with("RELIC.");
            let kind = if is_relic { "relic" } else { "potion" };
            if !p.kinds.contains_key(kind) || !p.definitions.contains_key(item_id) {
                continue;
            }
            let mut rows = Rows::default();
            rows.symbol(&p.kinds, "kind:", kind)?;
            rows.content(&p, kind, item_id)?;
            if is_relic {
                if v.categories.contains("effect_coverage") {
                    rows.category(&p, "effect_coverage", "opaque");
                }
            } else if v.categories.contains("target_type") {
                if let Some(tt) = face.get("target_type").and_then(Value::as_str) {
                    rows.category(&p, "target_type", tt);
                }
            }
            let dynamic_stat: Option<&str> = match item_id.as_str() {
                "RELIC.WINGED_BOOTS" => Some("Rooms"),
                "RELIC.SILVER_CRUCIBLE" => Some("Cards"),
                "RELIC.WONGOS_MYSTERY_TICKET" => Some("RemainingCombats"),
                "RELIC.EMBER_TEA" | "RELIC.TEA_OF_DISCOURTESY" | "RELIC.BONE_TEA" => {
                    Some("Combats")
                }
                _ => None,
            };
            let stats_obj = face.get("stats").and_then(Value::as_object);
            if let Some(stats) = stats_obj {
                let reader = Reader::new(face);
                let values = Reader::new(stats);
                for (name, value) in stats {
                    if dynamic_stat == Some(name.as_str()) {
                        continue;
                    }
                    if let Some(number) = p.stats.get(name) {
                        rows.number(
                            number,
                            stat_entity(&reader, &values, name, &number.field, Some(value)),
                        )?;
                    }
                }
            }
            let compiled_effects = p
                .effects
                .get(item_id)
                .map(|effs| {
                    effs.iter()
                        .map(|eff| CompiledItemEffect {
                            symbols: eff.symbols.clone(),
                            param: eff.parameter.as_ref().map(|(name, _)| {
                                let val =
                                    stats_obj.and_then(|s| s.get(name)).and_then(Value::as_f64);
                                (name.clone(), val)
                            }),
                        })
                        .collect()
                })
                .unwrap_or_default();
            p.items.insert(
                item_id.clone(),
                CompiledItemFace {
                    base_indices: rows.indices,
                    base_weights: rows.weights,
                    effects: compiled_effects,
                },
            );
        }
        // Precompile invariant power templates + effect templates once per Vocabulary.
        if let Some(powers_obj) = crate::sim::campaign::actors_public::actors_catalog()
            .get("powers")
            .and_then(Value::as_object)
        {
            if p.kinds.contains_key("power") {
                for (power_id, def) in powers_obj {
                    if !p.definitions.contains_key(power_id) {
                        continue;
                    }
                    let mut rows = Rows::default();
                    rows.symbol(&p.kinds, "kind:", "power")?;
                    rows.content(&p, "power", power_id)?;
                    let skip_stats: &[&str] = match power_id.as_str() {
                        "POWER.MONOLOGUE_POWER" | "POWER.MONOLOGUE" => &["StrengthApplied"],
                        "POWER.PANACHE_POWER" | "POWER.PANACHE"
                        | "POWER.WITHERING_PRESENCE_POWER" | "POWER.WITHERING_PRESENCE" => {
                            &["CardsLeft"]
                        }
                        "POWER.IMPALED_POWER" | "POWER.IMPALED" => &["HitCounter"],
                        "POWER.TORIC_TOUGHNESS_POWER" | "POWER.TORIC_TOUGHNESS" => &["Block"],
                        "POWER.CRIMSON_MANTLE_POWER" | "POWER.CRIMSON_MANTLE"
                        | "POWER.INFERNO_POWER" | "POWER.INFERNO" => &["SelfDamage"],
                        "POWER.SLOW_POWER" | "POWER.SLOW" => &["DisplayAmount", "SlowAmount"],
                        "POWER.THIEVERY_POWER" | "POWER.THIEVERY" => &["Gold"],
                        "POWER.ENCORE_POWER" | "POWER.ENCORE" => &["PlaysRemaining"],
                        "POWER.ENNUI_POWER" | "POWER.ENNUI" => &["Cards"],
                        _ => &[],
                    };
                    let stats_obj = def.get("stats").and_then(Value::as_object);
                    let mut overridable_defaults = Vec::new();
                    if let Some(stats) = stats_obj {
                        let empty = Map::new();
                        let reader = Reader::new(&empty);
                        let values = Reader::new(stats);
                        for (name, value) in stats {
                            if skip_stats.contains(&name.as_str()) {
                                if let Some(val) = value.as_f64() {
                                    overridable_defaults.push((name.clone(), val));
                                }
                                continue;
                            }
                            if let Some(number) = p.stats.get(name) {
                                rows.number(
                                    number,
                                    stat_entity(&reader, &values, name, &number.field, Some(value)),
                                )?;
                            }
                        }
                    }
                    let compiled_effects = p
                        .effects
                        .get(power_id)
                        .map(|effs| {
                            effs.iter()
                                .map(|eff| CompiledItemEffect {
                                    symbols: eff.symbols.clone(),
                                    param: eff.parameter.as_ref().map(|(name, _)| {
                                        let val = stats_obj
                                            .and_then(|s| s.get(name))
                                            .and_then(Value::as_f64);
                                        (name.clone(), val)
                                    }),
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    p.powers.insert(
                        power_id.clone(),
                        CompiledPowerFace {
                            base_indices: rows.indices,
                            base_weights: rows.weights,
                            overridable_defaults,
                            effects: compiled_effects,
                        },
                    );
                }
            }
        }
        // Precompile `(canonical_monster_class, state_symbol) -> u32` move lookup table
        // so `critic_rows` never heap-allocates `format!("MOVE:{}.{id}", ...)`.
        if !v.moves.is_empty() {
            for (key, &idx) in &v.moves {
                if let Some((upper_class, state)) = key
                    .strip_prefix("MOVE:")
                    .and_then(|rest| rest.split_once('.'))
                {
                    p.moves_by_upper
                        .entry(upper_class.to_owned())
                        .or_default()
                        .insert(state.to_owned(), idx);
                }
            }
            for &(class, states) in crate::sim::campaign::privileged::all_declared_moves() {
                let upper = crate::sim::campaign::privileged::model_entry(class);
                if let Some(table) = p.moves_by_upper.get(&upper) {
                    for &state in states {
                        if let Some(&idx) = table.get(state) {
                            p.moves.insert((class, state), idx);
                        }
                    }
                    if let Some(&idx) = table.get("STUNNED") {
                        p.moves.insert((class, "STUNNED"), idx);
                    }
                }
            }
        }
        Ok(p)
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

#[derive(Clone, Copy)]
enum MemoryValue {
    Value(f64),
    Unknown,
    Na,
}

// Collect in schema order so public JSON and native observations produce identical CSR rows.
pub(super) struct RunMemory<'a> {
    projection: &'a Projection,
    fields: [Option<(&'a Number, MemoryValue)>; MEMORY_FIELDS.len()],
    seen_elites: Vec<String>,
    last_elite: Option<String>,
}

impl<'a> RunMemory<'a> {
    pub(super) fn new(v: &'a Vocabulary) -> Self {
        Self {
            projection: v.projection(),
            fields: [None; MEMORY_FIELDS.len()],
            seen_elites: Vec::new(),
            last_elite: None,
        }
    }

    fn insert(&mut self, content: &str, scope: &str, value: MemoryValue) -> Result<(), String> {
        let &(index, ref number) = self.projection.memory.get(scope)
            .filter(|(i, _)| MEMORY_FIELDS[*i].1 == content)
            .ok_or_else(|| format!("Unknown run memory fact {content}/{scope}"))?;
        if self.fields[index].replace((number, value)).is_some() {
            return Err(format!("Duplicate run memory fact {content}/{scope}"));
        }
        Ok(())
    }

    pub(super) fn typed(&mut self, item: &TypedEntity) -> Result<(), String> {
        match item {
            TypedEntity::HistoryProbability(h) => {
                self.insert(h.content_id, &h.scope, MemoryValue::Value(h.probability))
            }
            TypedEntity::HistoryRule(r) => {
                let value = match (r.applicable, r.known, r.enabled) {
                    (Some(false), _, _) => MemoryValue::Na,
                    (_, Some(false), _) | (_, _, None) => MemoryValue::Unknown,
                    (_, _, Some(enabled)) => MemoryValue::Value(u8::from(enabled).into()),
                };
                self.insert("history_rule", "question_previous_shop", value)
            }
            TypedEntity::SeenElite(se) => {
                if !self.seen_elites.contains(&se.encounter_id) {
                    self.seen_elites.push(se.encounter_id.clone());
                }
                if se.is_last {
                    self.last_elite = Some(se.encounter_id.clone());
                }
                Ok(())
            }
            _ => Err("Unexpected run memory entity".into()),
        }
    }

    pub(super) fn json(&mut self, e: &Entity) -> Result<(), String> {
        let reader = Reader::new(e);
        let rule = e["entity_type"] == "history_rule";
        if rule && e.get("content_id").and_then(Value::as_str) == Some("seen_elite_this_act") {
            let Some(enc) = e.get("encounter").and_then(Value::as_str) else {
                return Err("Missing encounter on seen_elite_this_act run memory fact".into());
            };
            if !self.seen_elites.iter().any(|s| s == enc) {
                self.seen_elites.push(enc.to_owned());
            }
            if e.get("last").and_then(Value::as_bool).unwrap_or(false) {
                self.last_elite = Some(enc.to_owned());
            }
            return Ok(());
        }
        let (content, scope, field) = if rule {
            ("history_rule", "question_previous_shop", "enabled")
        } else {
            let (Reading::Value(Value::String(content)), Reading::Value(Value::String(scope))) =
                (reader.get("content_id"), reader.get("scope"))
            else {
                return Err("Missing run memory content or scope".into());
            };
            (content.as_str(), scope.as_str(), "probability")
        };
        let value = if e.get("applicable") == Some(&Value::Bool(false)) {
            MemoryValue::Na
        } else if !visible(e) {
            MemoryValue::Unknown
        } else {
            match reader.get(field) {
                Reading::Na => MemoryValue::Na,
                Reading::Absent | Reading::Unknown => MemoryValue::Unknown,
                Reading::Value(v) => {
                    let x = if rule { v.as_bool().map(u8::from).map(f64::from) } else { v.as_f64() };
                    MemoryValue::Value(x.ok_or_else(|| format!("Invalid run memory {field}"))?)
                }
            }
        };
        self.insert(content, scope, value)
    }

    pub(super) fn emit(self, rows: &mut Rows) -> Result<(), String> {
        let mut current = None;
        let has_elites = !self.seen_elites.is_empty() || self.last_elite.is_some();
        let mut emitted_elites = false;
        for (&(kind, _, _), field) in MEMORY_FIELDS.iter().zip(self.fields) {
            let Some((number, value)) = field else { continue };
            if current != Some(kind) {
                if current == Some("memory.run_state") && has_elites && !emitted_elites {
                    for enc in &self.seen_elites {
                        rows.symbol(&self.projection.definitions, "def:", enc)?;
                    }
                    if let Some(ref last) = self.last_elite {
                        rows.category(self.projection, "last_elite", last);
                    }
                    emitted_elites = true;
                }
                if current.is_some() {
                    rows.finish()?;
                }
                rows.symbol(&self.projection.kinds, "kind:", kind)?;
                current = Some(kind);
            }
            match value {
                MemoryValue::Value(x) => rows.number_value(number, x)?,
                MemoryValue::Na => rows.number(number, Reading::Na)?,
                MemoryValue::Unknown => rows.number(number, Reading::Unknown)?,
            }
        }
        if has_elites && !emitted_elites {
            if current != Some("memory.run_state") {
                if current.is_some() {
                    rows.finish()?;
                }
                rows.symbol(&self.projection.kinds, "kind:", "memory.run_state")?;
                current = Some("memory.run_state");
            }
            for enc in &self.seen_elites {
                rows.symbol(&self.projection.definitions, "def:", enc)?;
            }
            if let Some(ref last) = self.last_elite {
                rows.category(self.projection, "last_elite", last);
            }
        }
        if current.is_some() {
            rows.finish()?;
        }
        Ok(())
    }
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
    pub(super) fn push_kind(&mut self, v: &Vocabulary, kind: &str) -> Result<(), String> {
        let p = v.projection();
        let sym = *p
            .kinds
            .get(kind)
            .ok_or_else(|| format!("Unknown kind: {kind}"))?;
        self.indices.push(sym);
        self.weights.push(1.0);
        let next = self
            .offsets
            .last()
            .unwrap()
            .checked_add(1)
            .ok_or("Too many training features")?;
        self.offsets.push(next);
        Ok(())
    }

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

    pub(super) fn append_count_to_last(
        &mut self,
        v: &Vocabulary,
        count: usize,
    ) -> Result<(), String> {
        let p = v.projection();
        let Some(num) = p.numbers.get("count") else {
            return Ok(());
        };
        self.number_f64(num, Some(count as f64), false)?;
        let last = self
            .offsets
            .last_mut()
            .ok_or("Rows::append_count_to_last on empty Rows")?;
        *last = u32::try_from(self.indices.len()).map_err(|_| "Too many training features")?;
        Ok(())
    }

    pub(super) fn truncate_rows(&mut self, row_count: usize) {
        let elem_len = self.offsets[row_count] as usize;
        self.offsets.truncate(row_count + 1);
        self.indices.truncate(elem_len);
        self.weights.truncate(elem_len);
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

    fn number_value(&mut self, number: &Number, x: f64) -> Result<(), String> {
        let field = &number.field;
        let transform = &number.transform;
        if x == 0. {
            let id = number
                .zero
                .ok_or_else(|| format!("Unknown training symbol state:{field}:zero"))?;
            self.push(id, 1.);
            return Ok(());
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

    fn number(&mut self, number: &Number, reading: Reading) -> Result<(), String> {
        let field = &number.field;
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
        self.number_value(number, x)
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
            "history_rule" | "history_probability" | "reward_alternative" => kind,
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
                ("displayed_variable", "names")
                | ("map_node", "encounter")
                | ("map_summary", "encounter") => {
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
    fn number_f64(&mut self, number: &Number, val: Option<f64>, absent_is_unknown: bool) -> Result<(), String> {
        match val {
            Some(x) => self.number_value(number, x),
            None if absent_is_unknown => self.number(number, Reading::Unknown),
            None => Ok(()),
        }
    }

    pub fn pile_summary(
        &mut self,
        v: &Vocabulary,
        zone: &str,
        count: usize,
        ordered: bool,
    ) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "pile_summary")?;
        if v.categories.contains("zone") {
            self.category(p, "zone", zone);
        }
        if let Some(num) = p.numbers.get("count") {
            self.number_f64(num, Some(count as f64), false)?;
        }
        if v.categories.contains("complete") {
            self.category(p, "complete", "true");
        }
        if v.categories.contains("order_known") {
            self.category(p, "order_known", if ordered { "true" } else { "false" });
        }
        self.finish()
    }

    pub fn combat_card(&mut self, v: &Vocabulary, card: &TypedCombatCard) -> Result<(), String> {
        if card.instance.mad_science.is_some() || card.instance.enchantments.len() > 1 {
            let map = card.to_json_map()?;
            return self.entity(v, &map);
        }
        let p = v.projection();
        let Some(forms) = p.cards.get(&card.instance.id) else {
            let map = card.to_json_map()?;
            return self.entity(v, &map);
        };
        let Some(compiled) = forms
            .get(usize::from(card.instance.level > 0))
            .or_else(|| forms.first())
        else {
            let map = card.to_json_map()?;
            return self.entity(v, &map);
        };
        self.indices.extend_from_slice(&compiled.base_indices);
        self.weights.extend_from_slice(&compiled.base_weights);

        let live = &card.live;
        let inst = &card.instance;

        if let Some(num) = p.numbers.get("cost") {
            self.number_f64(num, Some(f64::from(live.cost)), false)?;
        }
        if let Some(num) = p.numbers.get("upgrade_level") {
            self.number_f64(num, Some(f64::from(inst.level)), false)?;
        }
        if v.categories.contains("retain") {
            self.category(p, "retain", if live.retain { "true" } else { "false" });
        }
        if v.categories.contains("exhaust_on_next_play") {
            self.category(
                p,
                "exhaust_on_next_play",
                if live.exhaust_on_next_play { "true" } else { "false" },
            );
        }
        if let Some(effective_star) = live.effective_star_cost(compiled.base_star_cost) {
            if let Some(num) = p.numbers.get("star_cost") {
                self.number_f64(num, Some(effective_star as f64), false)?;
            }
        }
        if let Some(eff) = live.effective_growth_scope(compiled.base_growth_scope.as_deref()) {
            if v.categories.contains("growth_scope") {
                self.category(p, "growth_scope", eff);
            }
        }
        if v.categories.contains("target_type") {
            if let Some(tt) = live.effective_target_type(compiled.base_target_type.as_deref()) {
                self.category(p, "target_type", tt);
            }
        }
        if v.categories.contains("keywords") {
            for kw in &inst.keywords {
                self.category(p, "keywords", kw);
            }
            for (active, kw) in live.extra_keywords() {
                if active && !inst.keywords.iter().any(|k| k == kw) {
                    self.category(p, "keywords", kw);
                }
            }
        }
        let mut emitted_combats = false;
        for (kind, name, base) in &compiled.dynamic_stats {
            if *kind == DynamicCardStat::Combats {
                emitted_combats = true;
            }
            if let Some(val) = eval_dynamic_card_stat(*kind, *base, inst, live.extra_damage) {
                if let Some(num) = p.stats.get(name) {
                    self.number_f64(num, Some(val as f64), false)?;
                }
            }
        }
        if !emitted_combats {
            if let Some(val) =
                eval_dynamic_card_stat(DynamicCardStat::Combats, None, inst, live.extra_damage)
            {
                if let Some(num) = p.stats.get("Combats") {
                    self.number_f64(num, Some(val as f64), false)?;
                }
            }
        }
        if let Some((ref ench_id, ench_amt)) = inst.enchantments.first() {
            self.symbol(&p.definitions, "def:", ench_id)?;
            if let Some(num) = p.numbers.get("enchantment_amount") {
                self.number_f64(num, Some(f64::from(*ench_amt)), false)?;
            }
            if v.categories.contains("enchantment_status") {
                self.category(p, "enchantment_status", live.enchantment_status());
            }
        }
        if let Some((ref aff_id, aff_amt)) = inst.affliction {
            self.symbol(&p.definitions, "def:", aff_id)?;
            if let Some(num) = p.numbers.get("affliction_amount") {
                self.number_f64(num, Some(f64::from(aff_amt)), false)?;
            }
        }
        if live.replays != 0 {
            if let Some(num) = p.numbers.get("replay_count") {
                self.number_f64(num, Some(f64::from(live.replays)), false)?;
            }
        }
        let ov = live.overlay(&inst.id, card.zone, compiled.has_block_stat, false);
        if let Some(blk) = ov.displayed_block {
            if let Some(num) = p.numbers.get("displayed_block") {
                self.number_f64(num, Some(f64::from(blk)), false)?;
            }
        }
        if let Some(blk) = ov.enchantment_block {
            if let Some(num) = p.numbers.get("enchantment_block") {
                self.number_f64(num, Some(f64::from(blk)), false)?;
            }
        }
        if let Some(this_turn) = ov.instance_plays_this_turn {
            if let Some(num) = p.numbers.get("instance_plays_this_turn") {
                self.number_f64(num, Some(this_turn as f64), false)?;
            }
        }
        if let Some(last_turn) = ov.instance_plays_last_player_turn {
            if let Some(num) = p.numbers.get("instance_plays_last_player_turn") {
                self.number_f64(num, Some(last_turn as f64), false)?;
            }
        }
        if let Some(rem) = ov.remaining_replays {
            if let Some(num) = p.numbers.get("remaining_replays") {
                self.number_f64(num, Some(f64::from(rem)), false)?;
            }
        }
        if ov.resolving_post_play && v.categories.contains("resolving_post_play") {
            self.category(p, "resolving_post_play", "false");
        }
        if v.categories.contains("zone") {
            self.category(p, "zone", card.zone);
        }
        if let Some(pos) = card.position {
            if let Some(num) = p.numbers.get("position") {
                self.number_f64(num, Some(pos as f64), false)?;
            }
        }
        self.finish()
    }

    pub fn combat_card_effects(&mut self, v: &Vocabulary, card: &TypedCombatCard) -> Result<usize, String> {
        let p = v.projection();
        let Some(forms) = p.cards.get(&card.instance.id) else {
            let map = card.to_json_map()?;
            return self.effects(v, &map);
        };
        let Some(compiled) = forms
            .get(usize::from(card.instance.level > 0))
            .or_else(|| forms.first())
        else {
            let map = card.to_json_map()?;
            return self.effects(v, &map);
        };
        if compiled.effects.is_empty() {
            return Ok(0);
        }
        let amount = p.numbers.get("effect.amount");
        for eff in &compiled.effects {
            for &id in eff.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let Some(number) = amount {
                match eff.param {
                    EffectParamKind::None => {}
                    EffectParamKind::Dynamic(kind, base) => {
                        let val = eval_dynamic_card_stat(
                            kind,
                            base,
                            &card.instance,
                            card.live.extra_damage,
                        )
                        .map(|v| v as f64);
                        self.number_f64(number, val, true)?;
                    }
                    EffectParamKind::Static(val) => {
                        self.number_f64(number, val, true)?;
                    }
                }
            }
            self.finish()?;
        }
        Ok(compiled.effects.len())
    }

    fn emit_cat(&mut self, v: &Vocabulary, p: &Projection, field: &str, value: &str) {
        if v.categories.contains(field) {
            self.category(p, field, value);
        }
    }

    fn emit_bool(&mut self, v: &Vocabulary, p: &Projection, field: &str, value: bool) {
        if v.categories.contains(field) {
            self.category(p, field, if value { "true" } else { "false" });
        }
    }

    fn emit_num(&mut self, p: &Projection, field: &str, value: f64) -> Result<(), String> {
        if let Some(num) = p.numbers.get(field) {
            self.number_value(num, value)?;
        }
        Ok(())
    }

    pub fn relic(&mut self, v: &Vocabulary, relic: &TypedRelic) -> Result<(), String> {
        let p = v.projection();
        if let Some(compiled) = p.items.get(&relic.content_id) {
            self.indices.extend_from_slice(&compiled.base_indices);
            self.weights.extend_from_slice(&compiled.base_weights);
        } else {
            self.symbol(&p.kinds, "kind:", "relic")?;
            self.content(p, "relic", &relic.content_id)?;
            self.emit_cat(v, p, "effect_coverage", "opaque");
        }
        self.emit_cat(v, p, "relic_status", relic.relic_status);
        self.emit_bool(v, p, "counter_visible", relic.counter_visible);
        if relic.is_melted {
            self.emit_bool(v, p, "is_melted", true);
        }
        if let Some(count) = relic.counter {
            self.emit_num(p, "counter", count as f64)?;
        }
        if let Some((stat_name, stat_val)) = relic.stat_override {
            if let Some(num) = p.stats.get(stat_name) {
                self.number_value(num, stat_val as f64)?;
            }
        }
        if let Some(fc) = relic.flashes_this_combat {
            self.emit_num(p, "flashes_this_combat", fc as f64)?;
        }
        if let Some(fr) = relic.flashes_this_round {
            self.emit_num(p, "flashes_this_round", fr as f64)?;
        }
        if let Some(rem) = relic.remaining {
            self.emit_num(p, "remaining", rem as f64)?;
        }
        if let Some(b) = relic.needs_attack {
            self.emit_bool(v, p, "needs_attack", b);
        }
        if let Some(b) = relic.needs_skill {
            self.emit_bool(v, p, "needs_skill", b);
        }
        if let Some(b) = relic.needs_power {
            self.emit_bool(v, p, "needs_power", b);
        }
        self.finish()
    }

    pub fn relic_effects(&mut self, v: &Vocabulary, relic: &TypedRelic) -> Result<usize, String> {
        let p = v.projection();
        let Some(compiled) = p.items.get(&relic.content_id) else {
            return Ok(0);
        };
        if compiled.effects.is_empty() {
            return Ok(0);
        }
        let amount = p.numbers.get("effect.amount");
        for eff in &compiled.effects {
            for &id in eff.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let (Some((name, base_val)), Some(number)) = (&eff.param, amount) {
                let val = match relic.stat_override {
                    Some((ov_name, ov_val)) if ov_name == name.as_str() => Some(ov_val as f64),
                    _ => *base_val,
                };
                self.number_f64(number, val, true)?;
            }
            self.finish()?;
        }
        Ok(compiled.effects.len())
    }

    pub fn potion(&mut self, v: &Vocabulary, potion: &TypedPotion) -> Result<(), String> {
        let p = v.projection();
        if let Some(compiled) = p.items.get(&potion.content_id) {
            self.indices.extend_from_slice(&compiled.base_indices);
            self.weights.extend_from_slice(&compiled.base_weights);
        } else {
            self.symbol(&p.kinds, "kind:", "potion")?;
            self.content(p, "potion", &potion.content_id)?;
        }
        self.emit_num(p, "slot", potion.slot as f64)?;
        self.finish()
    }

    pub fn potion_effects(&mut self, v: &Vocabulary, potion: &TypedPotion) -> Result<usize, String> {
        let p = v.projection();
        let Some(compiled) = p.items.get(&potion.content_id) else {
            return Ok(0);
        };
        if compiled.effects.is_empty() {
            return Ok(0);
        }
        let amount = p.numbers.get("effect.amount");
        for eff in &compiled.effects {
            for &id in eff.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let (Some((_, base_val)), Some(number)) = (&eff.param, amount) {
                self.number_f64(number, *base_val, true)?;
            }
            self.finish()?;
        }
        Ok(compiled.effects.len())
    }

    fn player(&mut self, v: &Vocabulary, pl: &TypedPlayer) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "player")?;
        self.symbol(&p.characters, "def:CHARACTER.", &pl.character)?;
        self.emit_num(p, "ascension", f64::from(pl.ascension))?;
        self.emit_num(p, "act", f64::from(pl.act))?;
        self.emit_num(p, "floor", f64::from(pl.floor))?;
        self.emit_num(p, "hp", f64::from(pl.hp))?;
        self.emit_num(p, "max_hp", f64::from(pl.max_hp))?;
        self.emit_num(p, "block", f64::from(pl.block))?;
        self.emit_num(p, "gold", f64::from(pl.gold))?;
        if let Some(x) = pl.energy {
            self.emit_num(p, "energy", f64::from(x))?;
        }
        if let Some(x) = pl.max_energy {
            self.emit_num(p, "max_energy", f64::from(x))?;
        }
        if let Some(x) = pl.stars {
            self.emit_num(p, "stars", f64::from(x))?;
        }
        if let Some(x) = pl.round {
            self.emit_num(p, "round", f64::from(x))?;
        }
        self.emit_num(p, "capacity", f64::from(pl.capacity))?;
        self.emit_bool(v, p, "free_travel", pl.free_travel);
        self.emit_bool(v, p, "unlimited_travel", pl.unlimited_travel);
        if let Some(b) = pl.lost_hp_this_turn {
            self.emit_bool(v, p, "lost_hp_this_turn", b);
        }
        if let Some(c) = &pl.counters {
            // Keep high-signal turn/arrow/melody state on the player token; general combat
            // counters live on the dedicated `combat` token so neither exceeds V8's 32-slot cap.
            for (field, val) in [
                ("melody_wah_this_turn", f64::from(c.melody_wah_this_turn)),
                ("melody_cho_this_turn", f64::from(c.melody_cho_this_turn)),
                ("melody_ki_this_turn", f64::from(c.melody_ki_this_turn)),
            ] {
                if val != 0.0 {
                    self.emit_num(p, field, val)?;
                }
            }
            self.emit_num(p, "player_turn_number", f64::from(c.player_turn_number))?;
            if let Some(x) = c.arrow_capacity {
                self.emit_num(p, "arrow_capacity", x as f64)?;
            }
            if let Some(x) = c.available_arrows {
                self.emit_num(p, "available_arrows", f64::from(x))?;
            }
        }
        if let Some(s) = &pl.noncombat_summary {
            self.emit_num(p, "deck_size", f64::from(s.deck_size))?;
            self.emit_num(p, "deck_attack_count", f64::from(s.deck_attack_count))?;
            self.emit_num(p, "deck_skill_count", f64::from(s.deck_skill_count))?;
            self.emit_num(p, "deck_power_count", f64::from(s.deck_power_count))?;
            self.emit_num(p, "deck_curse_status_count", f64::from(s.deck_curse_status_count))?;
            self.emit_num(p, "deck_mean_cost", s.deck_mean_cost)?;
            self.emit_num(p, "floors_to_boss", f64::from(s.floors_to_boss))?;
            self.emit_num(p, "reachable_elites", f64::from(s.reachable_elites))?;
            self.emit_num(p, "reachable_rests", f64::from(s.reachable_rests))?;
            self.emit_num(p, "reachable_shops", f64::from(s.reachable_shops))?;
        }
        self.finish()
    }

    pub fn combat_counters(
        &mut self,
        v: &Vocabulary,
        counters: Option<&crate::sim::typed::PlayerCombatCounters>,
    ) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "combat")?;
        if let Some(c) = counters {
            for (field, val) in [
                ("cards_played_this_turn", f64::from(c.cards_played_this_turn)),
                ("attacks_played_this_turn", f64::from(c.attacks_played_this_turn)),
                ("skills_played_this_turn", f64::from(c.skills_played_this_turn)),
                ("powers_played_this_turn", f64::from(c.powers_played_this_turn)),
                ("cards_finished_this_turn", f64::from(c.cards_finished_this_turn)),
                ("cards_drawn_this_turn", f64::from(c.cards_drawn_this_turn)),
                ("cards_discarded_this_turn", f64::from(c.cards_discarded_this_turn)),
                ("cards_exhausted_this_turn", f64::from(c.cards_exhausted_this_turn)),
                ("energy_spent_this_turn", f64::from(c.energy_spent_this_turn)),
                ("orbs_channeled_this_combat", f64::from(c.orbs_channeled_this_combat)),
                ("play_series_this_turn", f64::from(c.play_series_this_turn)),
                ("attacks_finished_this_turn", f64::from(c.attacks_finished_this_turn)),
                ("skills_finished_this_turn", f64::from(c.skills_finished_this_turn)),
                ("shivs_finished_this_turn", f64::from(c.shivs_finished_this_turn)),
                ("manual_plays_finished_this_turn", f64::from(c.manual_plays_finished_this_turn)),
                ("extra_draws_this_turn", f64::from(c.extra_draws_this_turn)),
                ("stars_gained_this_turn", f64::from(c.stars_gained_this_turn)),
                ("osty_attacks_this_turn", f64::from(c.osty_attacks_this_turn)),
                ("doom_applications_this_turn", f64::from(c.doom_applications_this_turn)),
                ("cards_finished_this_combat", f64::from(c.cards_finished_this_combat)),
                ("ethereal_cards_finished_this_combat", f64::from(c.ethereal_cards_finished_this_combat)),
                ("status_cards_drawn_this_turn", f64::from(c.status_cards_drawn_this_turn)),
                ("cards_bound_this_turn", f64::from(c.cards_bound_this_turn)),
                ("card_block_gains_this_turn", c.card_block_gains_this_turn as f64),
                ("lightning_channeled_this_combat", f64::from(c.lightning_channeled_this_combat)),
                ("cards_generated_this_combat", f64::from(c.cards_generated_this_combat)),
                ("cards_drawn_this_combat", f64::from(c.cards_drawn_this_combat)),
                ("cards_exhausted_this_combat", f64::from(c.cards_exhausted_this_combat)),
                ("hp_loss_events_this_combat", f64::from(c.hp_loss_events_this_combat)),
                ("unblocked_hits_last_player_turn", f64::from(c.unblocked_hits_last_player_turn)),
                ("unblocked_hits_this_turn", f64::from(c.unblocked_hits_this_turn)),
            ] {
                if val != 0.0 {
                    self.emit_num(p, field, val)?;
                }
            }
        }
        self.finish()
    }

    fn enemy(&mut self, v: &Vocabulary, e: &TypedEnemy) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "enemy")?;
        self.content(p, "enemy", &e.content_id)?;
        self.emit_cat(v, p, "hp_display", e.hp_display);
        if let Some(num) = p.numbers.get("hp") {
            self.number_f64(num, e.hp.map(f64::from), true)?;
        }
        if let Some(num) = p.numbers.get("max_hp") {
            self.number_f64(num, e.max_hp.map(f64::from), true)?;
        }
        self.emit_num(p, "block", f64::from(e.block))?;
        self.emit_bool(v, p, "known", e.known);
        self.emit_num(p, "position", e.position as f64)?;
        self.emit_num(p, "hits_from_player_this_turn", f64::from(e.hits_from_player_this_turn))?;
        self.emit_num(p, "hits_from_allies_this_turn", f64::from(e.hits_from_allies_this_turn))?;
        self.finish()
    }

    fn summon(&mut self, v: &Vocabulary, s: &TypedSummon) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "summon")?;
        self.content(p, "summon", &s.content_id)?;
        self.emit_cat(v, p, "hp_display", s.hp_display);
        if let Some(num) = p.numbers.get("hp") {
            self.number_f64(num, s.hp.map(f64::from), true)?;
        }
        if let Some(num) = p.numbers.get("max_hp") {
            self.number_f64(num, s.max_hp.map(f64::from), true)?;
        }
        self.emit_num(p, "block", f64::from(s.block))?;
        self.emit_bool(v, p, "known", s.known);
        self.finish()
    }

    fn power(&mut self, v: &Vocabulary, pw: &TypedPower) -> Result<(), String> {
        let p = v.projection();
        if let Some(compiled) = p.powers.get(&pw.content_id) {
            self.indices.extend_from_slice(&compiled.base_indices);
            self.weights.extend_from_slice(&compiled.base_weights);
            for (name, val) in &compiled.overridable_defaults {
                let overridden = pw
                    .stat_overrides
                    .iter()
                    .flatten()
                    .any(|(ov_name, _)| *ov_name == name.as_str());
                if !overridden {
                    if let Some(num) = p.stats.get(name) {
                        self.number_value(num, *val)?;
                    }
                }
            }
        } else {
            self.symbol(&p.kinds, "kind:", "power")?;
            self.content(p, "power", &pw.content_id)?;
        }
        for (ov_name, ov_val) in pw.stat_overrides.iter().flatten() {
            if let Some(num) = p.stats.get(*ov_name) {
                self.number_value(num, *ov_val)?;
            }
        }
        self.emit_num(p, "stacks", f64::from(pw.stacks))?;
        if let Some(c) = pw.counter {
            self.emit_num(p, "counter", f64::from(c))?;
        }
        if let Some(Some(ref card_id)) = pw.saved_card {
            self.symbol(&p.definitions, "def:", card_id)?;
        }
        if let Some(b) = pw.used {
            self.emit_bool(v, p, "used", b);
        }
        if let Some(f) = pw.facing {
            self.emit_cat(v, p, "facing", f);
        }
        if let Some(c) = pw.count {
            self.emit_num(p, "count", f64::from(c))?;
        }
        if let Some(r) = pw.remaining {
            self.emit_num(p, "remaining", f64::from(r))?;
        }
        self.finish()
    }

    fn power_effects(&mut self, v: &Vocabulary, pw: &TypedPower) -> Result<usize, String> {
        let p = v.projection();
        let Some(compiled) = p.powers.get(&pw.content_id) else {
            return Ok(0);
        };
        if compiled.effects.is_empty() {
            return Ok(0);
        }
        let amount = p.numbers.get("effect.amount");
        for eff in &compiled.effects {
            for &id in eff.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let (Some((name, base_val)), Some(number)) = (&eff.param, amount) {
                let val = pw
                    .stat_overrides
                    .iter()
                    .flatten()
                    .find(|(ov_name, _)| *ov_name == name.as_str())
                    .map(|(_, ov_val)| *ov_val)
                    .or(*base_val);
                self.number_f64(number, val, true)?;
            }
            self.finish()?;
        }
        Ok(compiled.effects.len())
    }

    fn intent(&mut self, v: &Vocabulary, i: &TypedIntent) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "intent")?;
        self.emit_cat(v, p, "intent", &i.intent);
        if let Some(d) = i.damage {
            self.emit_num(p, "damage", f64::from(d))?;
        }
        if let Some(h) = i.hits {
            self.emit_num(p, "hits", f64::from(h))?;
        }
        if let Some(td) = i.total_damage {
            self.emit_num(p, "total_damage", f64::from(td))?;
        }
        self.finish()
    }

    fn orb(&mut self, v: &Vocabulary, o: &TypedOrb) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "orb")?;
        self.content(p, "orb", o.content_id)?;
        self.emit_num(p, "position", o.position as f64)?;
        if let Some(num) = p.stats.get("passive") {
            self.number_value(num, f64::from(o.passive))?;
        }
        if let Some(num) = p.stats.get("evoke") {
            self.number_value(num, f64::from(o.evoke))?;
        }
        self.finish()
    }

    fn orb_effects(&mut self, v: &Vocabulary, o: &TypedOrb) -> Result<usize, String> {
        let p = v.projection();
        let Some(effects) = p.effects.get(o.content_id) else {
            return Ok(0);
        };
        let amount = p.numbers.get("effect.amount");
        for eff in effects {
            for &id in eff.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let (Some((name, _)), Some(number)) = (&eff.parameter, amount) {
                let val = match name.as_str() {
                    "passive" => Some(f64::from(o.passive)),
                    "evoke" => Some(f64::from(o.evoke)),
                    _ => None,
                };
                self.number_f64(number, val, true)?;
            }
            self.finish()?;
        }
        Ok(effects.len())
    }

    fn source_effects_no_stats(&mut self, v: &Vocabulary, content_id: &str) -> Result<usize, String> {
        let p = v.projection();
        let Some(effects) = p.effects.get(content_id) else {
            return Ok(0);
        };
        let amount = p.numbers.get("effect.amount");
        for eff in effects {
            for &id in eff.symbols.as_ref().map_err(Clone::clone)? {
                self.push(id, 1.);
            }
            if let (Some(_), Some(number)) = (&eff.parameter, amount) {
                self.number(number, Reading::Unknown)?;
            }
            self.finish()?;
        }
        Ok(effects.len())
    }

    fn orb_slots(&mut self, v: &Vocabulary, s: &TypedOrbSlots) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "orb_slots")?;
        self.emit_num(p, "capacity", s.capacity as f64)?;
        self.finish()
    }

    fn history_rule(&mut self, v: &Vocabulary, r: &TypedHistoryRule) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "history_rule")?;
        let shown = r.known != Some(false) && r.applicable != Some(false);
        if let Some(k) = r.known {
            self.emit_bool(v, p, "known", k);
        }
        if !shown {
            return self.finish();
        }
        if let Some(ref cid) = r.content_id {
            self.content(p, "history_rule", cid)?;
        }
        if let Some(scope) = r.scope {
            self.emit_cat(v, p, "scope", scope);
        }
        if let Some(enabled) = r.enabled {
            self.emit_bool(v, p, "enabled", enabled);
        }
        if let Some(app) = r.applicable {
            self.emit_bool(v, p, "applicable", app);
        }
        if let Some(lvl) = r.upgrade_level {
            self.emit_num(p, "upgrade_level", f64::from(lvl))?;
        }
        if let Some(ref ench) = r.enchantment {
            self.symbol(&p.definitions, "def:", ench)?;
        }
        if let Some(amt) = r.enchantment_amount {
            self.emit_num(p, "enchantment_amount", f64::from(amt))?;
        }
        if let Some(ref aff) = r.affliction {
            self.symbol(&p.definitions, "def:", aff)?;
        }
        if let Some(amt) = r.affliction_amount {
            self.emit_num(p, "affliction_amount", f64::from(amt))?;
        }
        self.finish()
    }

    fn history_probability(
        &mut self,
        v: &Vocabulary,
        hp: &TypedHistoryProbability,
    ) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "history_probability")?;
        self.content(p, "history_probability", hp.content_id)?;
        self.emit_cat(v, p, "scope", &hp.scope);
        self.emit_num(p, "probability", hp.probability)?;
        self.finish()
    }

    fn previous_intent(&mut self, v: &Vocabulary, pi: &TypedPreviousIntent) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "previous_intent")?;
        self.emit_bool(v, p, "known", pi.known);
        if !pi.known {
            return self.finish();
        }
        self.emit_bool(v, p, "applicable", pi.applicable);
        if pi.history_from_start {
            self.emit_bool(v, p, "history_from_start", true);
        }
        if let Some(slot) = pi.intent_origin_slot {
            self.emit_cat(v, p, "intent_origin_slot", slot);
        }
        if !pi.applicable {
            return self.finish();
        }
        if let Some(pos) = pi.position {
            self.emit_num(p, "position", pos as f64)?;
        }
        if let Some(ref intent) = pi.intent {
            self.emit_cat(v, p, "intent", intent);
        }
        if let Some(d) = pi.damage {
            self.emit_num(p, "damage", f64::from(d))?;
        }
        if let Some(h) = pi.hits {
            self.emit_num(p, "hits", f64::from(h))?;
        }
        if let Some(td) = pi.total_damage {
            self.emit_num(p, "total_damage", f64::from(td))?;
        }
        self.finish()
    }

    fn known_draw_position(
        &mut self,
        v: &Vocabulary,
        kd: &TypedKnownDrawPosition,
    ) -> Result<(), String> {
        let p = v.projection();
        self.symbol(&p.kinds, "kind:", "known_draw_position")?;
        self.emit_num(p, "min_position", kd.min_position as f64)?;
        self.emit_num(p, "max_position", kd.max_position as f64)?;
        self.emit_num(p, "draw_order", kd.draw_order as f64)?;
        self.emit_bool(v, p, "known", kd.known);
        if let Some(pos) = kd.position {
            self.emit_num(p, "position", pos as f64)?;
        }
        self.finish()
    }

    pub fn encode_typed_entity(
        &mut self,
        v: &Vocabulary,
        entity: &TypedEntity,
    ) -> Result<(), String> {
        match entity {
            TypedEntity::Player(pl) => self.player(v, pl),
            TypedEntity::Combat => self.push_kind(v, "combat"),
            TypedEntity::Enemy(e) => self.enemy(v, e),
            TypedEntity::Summon(s) => self.summon(v, s),
            TypedEntity::Power(pw) => self.power(v, pw),
            TypedEntity::Intent(i) => self.intent(v, i),
            TypedEntity::Orb(o) => self.orb(v, o),
            TypedEntity::OrbSlots(s) => self.orb_slots(v, s),
            TypedEntity::Relic(r) => self.relic(v, r),
            TypedEntity::Potion(pt) => self.potion(v, pt),
            TypedEntity::HistoryRule(r) => self.history_rule(v, r),
            TypedEntity::HistoryProbability(hp) => self.history_probability(v, hp),
            TypedEntity::SeenElite(_) => Err("SeenElite must be encoded via RunMemory".into()),
            TypedEntity::PreviousIntent(pi) => self.previous_intent(v, pi),
            TypedEntity::KnownDrawPosition(kd) => self.known_draw_position(v, kd),
        }
    }

    pub fn encode_typed_entity_effects(
        &mut self,
        v: &Vocabulary,
        entity: &TypedEntity,
    ) -> Result<usize, String> {
        match entity {
            TypedEntity::Relic(r) => self.relic_effects(v, r),
            TypedEntity::Potion(pt) => self.potion_effects(v, pt),
            TypedEntity::Power(pw) => self.power_effects(v, pw),
            TypedEntity::Enemy(e) => self.source_effects_no_stats(v, &e.content_id),
            TypedEntity::Summon(s) => self.source_effects_no_stats(v, &s.content_id),
            TypedEntity::Orb(o) => self.orb_effects(v, o),
            _ => Ok(0),
        }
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

    #[test]
    fn combat_card_fast_path_matches_json_for_show_off_and_dowsing_generic_var() {
        use crate::sim::campaign::cards_public::{CardInstance, LiveCard};
        use crate::sim::public_cards::TypedCombatCard;

        let mut v = Vocabulary::default();
        let keys = [
            "kind:card",
            "def:CARD.SHOW_OFF",
            "def:CARD.DOWSING",
            "def:POWER.AIM_POWER",
            "def:POWER.SHOW_OFF_POWER",
            "def:CARD.ABUNDANCE",
            "num:cost",
            "state:cost:zero",
            "num:upgrade_level",
            "state:upgrade_level:zero",
            "num:stats.AimPower",
            "state:stats.AimPower:zero",
            "num:stats.ShowOffPower",
            "state:stats.ShowOffPower:zero",
            "num:stats.Rooms",
            "state:stats.Rooms:zero",
            "num:effect.amount",
            "state:effect.amount:zero",
            "state:effect.amount:unknown",
            "effect:operation:apply_power",
            "effect:operation:transform_card",
            "cat:zone:hand",
            "cat:zone:draw_pile",
            "cat:zone:?",
            "cat:retain:true",
            "cat:retain:false",
            "cat:exhaust_on_next_play:true",
            "cat:exhaust_on_next_play:false",
        ];
        for (i, key) in keys.into_iter().enumerate() {
            v.ids.insert(key.into(), i as u32);
        }
        for cat in ["zone", "retain", "exhaust_on_next_play"] {
            v.categories.insert(cat.into());
        }
        for field in [
            "cost",
            "upgrade_level",
            "stats.AimPower",
            "stats.ShowOffPower",
            "stats.Rooms",
            "effect.amount",
        ] {
            v.transforms.insert(field.into(), "linear".into());
        }
        v.effects.insert(
            "CARD.SHOW_OFF".into(),
            vec![
                [
                    ("operation".into(), "apply_power".into()),
                    ("object".into(), "POWER.AIM_POWER".into()),
                    ("parameter".into(), "AimPower".into()),
                ]
                .into(),
                [
                    ("operation".into(), "apply_power".into()),
                    ("object".into(), "POWER.SHOW_OFF_POWER".into()),
                    ("parameter".into(), "ShowOffPower".into()),
                ]
                .into(),
            ],
        );
        v.effects.insert(
            "CARD.DOWSING".into(),
            vec![[
                ("operation".into(), "transform_card".into()),
                ("object".into(), "CARD.ABUNDANCE".into()),
                ("parameter".into(), "Rooms".into()),
            ]
            .into()],
        );

        let canonical_rows = |rows: &Rows| -> Vec<Vec<(u32, u32)>> {
            (0..rows.offsets.len() - 1)
                .map(|r| {
                    let a = rows.offsets[r] as usize;
                    let b = rows.offsets[r + 1] as usize;
                    let mut pairs: Vec<(u32, u32)> = rows.indices[a..b]
                        .iter()
                        .zip(&rows.weights[a..b])
                        .map(|(&idx, &w)| (idx, w.to_bits()))
                        .collect();
                    pairs.sort_unstable();
                    pairs
                })
                .collect()
        };

        let make_card = |id: &str, level: u8, generic: i32| TypedCombatCard {
            uid: 1,
            reference: "card:0".into(),
            zone: "hand",
            position: None,
            instance: CardInstance {
                id: id.into(),
                level,
                generic_var: Some(generic),
                ..Default::default()
            },
            live: LiveCard {
                cost: 1,
                ..Default::default()
            },
            previews: None,
            target_type: "Self",
        };

        let mut show_off_seen = Vec::new();
        for level in [0u8, 1u8] {
            for generic in [0i32, 1, 4] {
                let card = make_card("CARD.SHOW_OFF", level, generic);
                let map = card.to_json_map().unwrap();
                let mut json_rows = Rows::default();
                json_rows.entity(&v, &map).unwrap();
                json_rows.effects(&v, &map).unwrap();
                let mut fast_rows = Rows::default();
                fast_rows.combat_card(&v, &card).unwrap();
                fast_rows.combat_card_effects(&v, &card).unwrap();
                let j = canonical_rows(&json_rows);
                let f = canonical_rows(&fast_rows);
                assert_eq!(f, j, "SHOW_OFF mismatch for level={level} generic={generic}");
                show_off_seen.push(f);
            }
        }
        // generic_var changes must visibly change both entity and effect rows
        assert_ne!(show_off_seen[0][0], show_off_seen[1][0]);
        assert_ne!(show_off_seen[0][1], show_off_seen[1][1]);
        assert_ne!(show_off_seen[3][0], show_off_seen[4][0]);

        let mut dowsing_seen = Vec::new();
        for level in [0u8, 1u8] {
            for generic in [0i32, 1, 10] {
                let card = make_card("CARD.DOWSING", level, generic);
                let map = card.to_json_map().unwrap();
                let mut json_rows = Rows::default();
                json_rows.entity(&v, &map).unwrap();
                json_rows.effects(&v, &map).unwrap();
                let mut fast_rows = Rows::default();
                fast_rows.combat_card(&v, &card).unwrap();
                fast_rows.combat_card_effects(&v, &card).unwrap();
                let j = canonical_rows(&json_rows);
                let f = canonical_rows(&fast_rows);
                assert_eq!(f, j, "DOWSING mismatch for level={level} generic={generic}");
                dowsing_seen.push(f);
            }
        }
        // generic_var = 0 vs 1 changes entity and effect; generic_var = 10 clamps to 0 (state:zero)
        assert_ne!(dowsing_seen[0][0], dowsing_seen[1][0]);
        assert_ne!(dowsing_seen[0][1], dowsing_seen[1][1]);
        let zero_rooms = v.ids["state:stats.Rooms:zero"];
        let zero_amount = v.ids["state:effect.amount:zero"];
        assert!(dowsing_seen[2][0].iter().any(|&(id, _)| id == zero_rooms));
        assert!(dowsing_seen[2][1].iter().any(|&(id, _)| id == zero_amount));
        assert!(dowsing_seen[5][0].iter().any(|&(id, _)| id == zero_rooms));
        assert!(dowsing_seen[5][1].iter().any(|&(id, _)| id == zero_amount));
    }
}
