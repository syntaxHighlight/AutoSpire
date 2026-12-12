use crate::enc::blake2b::Blake2b16;
use crate::enc::fields::{encode_row, field_row_key, fields_of, EncodedRow, Field};
use crate::enc::vocab::EncAssets;
use ahash::AHashMap;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

pub struct Effect {
    pub nodes: Vec<Vec<Field>>,
    pub edges: Vec<(usize, usize, String)>,
    pub bindings: Vec<(usize, String, String)>,
    encoded: OnceLock<Arc<EncodedEffect>>,
}

impl Clone for Effect {
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            edges: self.edges.clone(),
            bindings: self.bindings.clone(),
            encoded: OnceLock::new(),
        }
    }
}

impl Effect {
    pub fn new(
        nodes: Vec<Vec<Field>>,
        edges: Vec<(usize, usize, String)>,
        bindings: Vec<(usize, String, String)>,
    ) -> Self {
        Self {
            nodes,
            edges,
            bindings,
            encoded: OnceLock::new(),
        }
    }

    pub fn encoded(&self, assets: &EncAssets) -> Arc<EncodedEffect> {
        Arc::clone(self.encoded.get_or_init(|| Arc::new(encode_effect(assets, self))))
    }

    pub fn empty(assets: &EncAssets) -> Arc<Self> {
        effect_tree(assets, None)
    }

    /// Structural content key for deduplicating `Effect` (matching `Effect.digest`).
    pub fn content_key(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.nodes.len() * 32 + self.edges.len() * 16);
        buf.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        for node in &self.nodes {
            let rk = field_row_key(node);
            buf.extend_from_slice(&(rk.len() as u32).to_le_bytes());
            buf.extend_from_slice(&rk);
        }
        buf.extend_from_slice(&(self.edges.len() as u32).to_le_bytes());
        for (s, t, r) in &self.edges {
            buf.extend_from_slice(&(*s as u32).to_le_bytes());
            buf.extend_from_slice(&(*t as u32).to_le_bytes());
            buf.extend_from_slice(&(r.len() as u32).to_le_bytes());
            buf.extend_from_slice(r.as_bytes());
        }
        buf
    }

    pub fn is_empty_sentinel(&self) -> bool {
        self.nodes.len() == 1
            && self.edges.is_empty()
            && self.bindings.is_empty()
            && self.nodes[0].iter().any(|f| f.symbol == "kind=unknown")
    }
}

pub struct EncodedEffect {
    pub nodes: Vec<EncodedRow>,
    pub edges: Vec<[i32; 3]>,
    pub digest: [u8; 16],
}

pub fn encode_effect(assets: &EncAssets, effect: &Effect) -> EncodedEffect {
    let nodes: Vec<EncodedRow> = effect.nodes.iter().map(|n| encode_row(assets, n)).collect();
    let edges: Vec<[i32; 3]> = effect
        .edges
        .iter()
        .map(|(i, j, role)| [*i as i32, *j as i32, assets.encode_relation(role)])
        .collect();
    let mut h = Blake2b16::new();
    for n in &nodes {
        h.update(&n.digest);
    }
    for e in &edges {
        h.update(&e[0].to_le_bytes());
        h.update(&e[1].to_le_bytes());
        h.update(&e[2].to_le_bytes());
    }
    EncodedEffect {
        nodes,
        edges,
        digest: h.finalize(),
    }
}

pub fn effect_tree(assets: &EncAssets, program: Option<&Value>) -> Arc<Effect> {
    let mut effect = Effect::new(Vec::new(), Vec::new(), Vec::new());
    let mut variables: HashMap<String, Vec<usize>> = HashMap::new();

    fn visit(
        assets: &EncAssets,
        obj: &Value,
        path: &str,
        parent: Option<usize>,
        scope: &HashMap<String, usize>,
        effect: &mut Effect,
        variables: &mut HashMap<String, Vec<usize>>,
    ) {
        let mut scope = scope.clone();
        if let Some(arr) = obj.as_array() {
            for (i, child) in arr.iter().enumerate() {
                visit(
                    assets,
                    child,
                    &format!("{path}[{i}]"),
                    parent,
                    &scope,
                    effect,
                    variables,
                );
            }
            return;
        }
        let owned_map;
        let map = if let Some(m) = obj.as_object() {
            m
        } else {
            let mut m = Map::new();
            m.insert("value".into(), obj.clone());
            owned_map = m;
            &owned_map
        };
        let index = effect.nodes.len();
        let is_var = map.get("kind").and_then(|v| v.as_str()) == Some("variable");
        let mut own = Map::new();
        for (k, v) in map {
            if v.is_object() || v.is_array() {
                continue;
            }
            if k == "ref" || k == "bind" || (k == "name" && is_var) {
                continue;
            }
            own.insert(k.clone(), v.clone());
        }
        if is_var {
            own.insert("variable".into(), json!(true));
        }
        own.insert("program_role".into(), json!(path));
        effect.nodes.push(fields_of(assets, &Value::Object(own)));
        if let Some(p) = parent {
            effect.edges.push((p, index, "program_child".into()));
            effect.edges.push((index, p, "program_parent".into()));
        }
        if map.get("kind").and_then(|v| v.as_str()) == Some("entity") {
            if let Some(r) = map.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let role = path.rsplit('.').next().unwrap_or(path).to_owned();
                effect.bindings.push((index, r.to_owned(), role));
            }
        }
        if let Some(b) = map.get("bind").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            scope.insert(b.to_owned(), index);
        }
        if is_var {
            if let Some(nm) = map.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                if let Some(&binder) = scope.get(nm) {
                    effect.edges.push((binder, index, "binds_variable".into()));
                    effect.edges.push((index, binder, "variable_from".into()));
                } else {
                    variables.entry(nm.to_owned()).or_default().push(index);
                }
            }
        }
        let is_set = map.get("kind").and_then(|v| v.as_str()) == Some("set");
        for (k, child) in map {
            if k == "refs" && is_set {
                if let Some(arr) = child.as_array() {
                    for r in arr {
                        if let Some(s) = r.as_str() {
                            effect.bindings.push((index, s.to_owned(), "set_member".into()));
                        }
                    }
                }
                continue;
            }
            if child.is_object() || child.is_array() {
                visit(assets, child, k, Some(index), &scope, effect, variables);
            }
        }
    }

    match program {
        Some(v) if !v.is_null() && !v.as_object().is_some_and(|m| m.is_empty()) => {
            visit(assets, v, "root", None, &HashMap::new(), &mut effect, &mut variables);
        }
        _ => {
            let fallback = json!({"kind": "unknown", "known": false});
            visit(
                assets,
                &fallback,
                "root",
                None,
                &HashMap::new(),
                &mut effect,
                &mut variables,
            );
        }
    }
    for refs in variables.values() {
        for &i in refs {
            for &j in refs {
                effect.edges.push((i, j, "same_variable".into()));
            }
        }
    }
    Arc::new(effect)
}

pub fn shared_power_rule(
    assets: &EncAssets,
    content: &str,
    empty: &Arc<Effect>,
    rule_cache: &mut AHashMap<String, Option<Arc<Effect>>>,
) -> Arc<Effect> {
    let spr_key = format!("__spr:{content}");
    if let Some(hit) = rule_cache.get(&spr_key) {
        return hit.as_ref().map(Arc::clone).unwrap_or_else(|| Arc::clone(empty));
    }
    let mut ent = Map::new();
    ent.insert("entity_type".into(), json!("power_rule"));
    ent.insert("content_id".into(), json!(content));
    let Some(base) = crate::enc::rules::program(assets, &ent, assets.shared_effects, false, rule_cache) else {
        rule_cache.insert(spr_key, None);
        return Arc::clone(empty);
    };
    let mut nodes = base.nodes.clone();
    let mut edges = base.edges.clone();
    let extra = fields_of(assets, &json!({"amount_source": "stacks"}));
    for i in 0..nodes.len() {
        if nodes[i]
            .iter()
            .any(|f| f.symbol.eq_ignore_ascii_case("variable=amount"))
        {
            nodes[i].extend(extra.iter().cloned());
            if i > 0 && nodes[i - 1].iter().any(|f| f.name == "amount") {
                edges.push((i - 1, i, "binds_variable".into()));
            }
        }
    }
    let out = Arc::new(Effect::new(nodes, edges, base.bindings.clone()));
    rule_cache.insert(spr_key, Some(Arc::clone(&out)));
    out
}

pub fn entity_program(
    assets: &EncAssets,
    entity: &Map<String, Value>,
    shared_effects: i32,
    compact: bool,
    empty: &Arc<Effect>,
    rule_cache: &mut AHashMap<String, Option<Arc<Effect>>>,
) -> Arc<Effect> {
    let program = entity
        .get("semantic_program")
        .filter(|v| !v.is_null() && !v.as_object().is_some_and(|m| m.is_empty()))
        .or_else(|| {
            entity
                .get("program")
                .filter(|v| !v.is_null() && !v.as_object().is_some_and(|m| m.is_empty()))
        });
    if program.is_none()
        && entity.get("page_key").and_then(|v| v.as_str()).is_none_or(str::is_empty)
        && entity.get("content_id").map_or(true, |v| v.is_null())
    {
        return Arc::clone(empty);
    }
    let is_opaque = program.is_none()
        || program
            .and_then(|p| p.get("op"))
            .and_then(|v| v.as_str())
            == Some("OPAQUE_RULE");
    if is_opaque {
        if let Some(text) =
            crate::enc::rules::program(assets, entity, shared_effects, compact, rule_cache)
        {
            return text;
        }
    }
    if program.is_none() {
        return Arc::clone(empty);
    }
    effect_tree(assets, program)
}

/// Fast zero-Effect extraction of entity binding refs from a raw semantic_program JSON value.
pub fn collect_program_binding_refs(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::Array(arr) => {
            for child in arr {
                collect_program_binding_refs(child, out);
            }
        }
        Value::Object(map) => {
            let kind = map.get("kind").and_then(|v| v.as_str());
            if kind == Some("entity") {
                if let Some(r) = map.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    out.push(r.to_owned());
                }
            }
            let is_set = kind == Some("set");
            for (k, child) in map {
                if k == "refs" && is_set {
                    if let Some(arr) = child.as_array() {
                        for r in arr {
                            if let Some(s) = r.as_str() {
                                out.push(s.to_owned());
                            }
                        }
                    }
                    continue;
                }
                if child.is_object() || child.is_array() {
                    collect_program_binding_refs(child, out);
                }
            }
        }
        _ => {}
    }
}

pub const REFERENCE_KEYS: &[(&str, &str, &str)] = &[
    ("source", "source_refs", "source_ref"),
    ("target", "target_refs", "target_ref"),
    ("option", "option_refs", "option_ref"),
    ("owner", "owner_refs", "owner_ref"),
];

pub fn referenced_entities(entity: &Map<String, Value>, effect: &Effect) -> Vec<String> {
    let mut refs = Vec::new();
    for &(_, many, one) in REFERENCE_KEYS {
        if let Some(arr) = entity.get(many).and_then(|v| v.as_array()) {
            for r in arr {
                if let Some(s) = r.as_str() {
                    refs.push(s.to_owned());
                }
            }
        }
        if let Some(s) = entity.get(one).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            refs.push(s.to_owned());
        }
    }
    for (_, r, _) in &effect.bindings {
        refs.push(r.clone());
    }
    refs
}
