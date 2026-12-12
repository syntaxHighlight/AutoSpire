use crate::enc::fields::fields_of;
use crate::enc::mechanisms;
use crate::enc::operations;
use crate::enc::programs::Effect;
use crate::enc::vocab::EncAssets;
use ahash::AHashMap;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const TOKEN_LIMIT: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub enum RuleToken {
    Word(String),
    Number(f64, bool), // (value, is_float)
    Variable(String, Value),
}

impl RuleToken {
    pub fn as_num(&self) -> Option<f64> {
        match self {
            RuleToken::Number(v, _) => Some(*v),
            RuleToken::Variable(_, Value::Number(n)) => n.as_f64(),
            _ => None,
        }
    }
    pub fn as_val_json(&self) -> Value {
        match self {
            RuleToken::Number(v, is_f) => {
                if *is_f {
                    json!(*v)
                } else {
                    json!(*v as i64)
                }
            }
            RuleToken::Variable(_, v) => v.clone(),
            RuleToken::Word(w) => json!(w),
        }
    }
}

pub fn template<'a>(assets: &'a EncAssets, content_id: &str) -> Option<&'a str> {
    let cid = assets.canonical_content_id(content_id);
    if let Some(t) = assets.template_map.get(cid) {
        return Some(t.as_str());
    }
    if cid.contains(".options.") {
        if let Some(relic) = cid.rsplit('.').next() {
            if let Some(tbl) = assets.loc_tables.get("relics") {
                for k in ["eventDescription", "description"] {
                    if let Some(t) = tbl.get(&format!("{relic}.{k}")) {
                        return Some(t.as_str());
                    }
                }
            }
        }
    }
    None
}

/// Zero-alloc check if `var_name` is in the localization template for `content_id`.
#[inline]
pub fn has_variable(assets: &EncAssets, content_id: &str, var_name: &str) -> bool {
    let cid = assets.canonical_content_id(content_id);
    if let Some(vars) = assets.template_vars.get(cid) {
        return vars.contains(var_name);
    }
    if cid.contains(".options.") {
        return variables(assets, content_id).contains(var_name);
    }
    false
}

/// Extract variable names matching `r"\{([A-Za-z_][A-Za-z0-9_]*)"`.
pub fn variables(assets: &EncAssets, content_id: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(text) = template(assets, content_id) else {
        return out;
    };
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'{' && i + 1 < b.len() && (b[i + 1].is_ascii_alphabetic() || b[i + 1] == b'_') {
            let start = i + 1;
            let mut end = start + 1;
            while end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') {
                end += 1;
            }
            out.insert(text[start..end].to_owned());
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// Strip `[tag]` / `[/tag]` / `[tag=val]` / `[tag val]` matching `MARKUP` regex.
fn strip_markup(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'[' {
            let mut j = i + 1;
            if j < b.len() && b[j] == b'/' {
                j += 1;
            }
            let name_start = j;
            while j < b.len() && (b[j].is_ascii_alphabetic() || b[j] == b'_') {
                j += 1;
            }
            if j > name_start {
                if j < b.len() && b[j] == b']' {
                    out.push(' ');
                    i = j + 1;
                    continue;
                }
                if j < b.len() && (b[j] == b'=' || b[j] == b' ') {
                    if let Some(close) = text[j..].find(']') {
                        out.push(' ');
                        i = j + close + 1;
                        continue;
                    }
                }
            }
        }
        // Copy one UTF-8 char
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Tokenize matching `WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[.,:%+]")`.
pub fn tokenize_words(text: &str, out: &mut Vec<RuleToken>) {
    let cleaned = strip_markup(text);
    let b = cleaned.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < b.len() && b[i].is_ascii_alphabetic() {
                i += 1;
            }
            if i + 1 < b.len() && b[i] == b'\'' && b[i + 1].is_ascii_alphabetic() {
                i += 2;
                while i < b.len() && b[i].is_ascii_alphabetic() {
                    i += 1;
                }
            }
            out.push(RuleToken::Word(cleaned[start..i].to_ascii_lowercase()));
        } else if c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let mut is_float = false;
            if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                is_float = true;
                i += 2;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let v: f64 = cleaned[start..i].parse().unwrap_or(0.0);
            out.push(RuleToken::Number(v, is_float));
        } else if matches!(c, b'.' | b',' | b':' | b'%' | b'+') {
            out.push(RuleToken::Word((c as char).to_string()));
            i += 1;
        } else {
            i += 1;
        }
    }
}

pub fn tokenize_words_key(text: &str) -> Vec<(u8, String)> {
    let mut toks = Vec::new();
    tokenize_words(text, &mut toks);
    toks.into_iter()
        .map(|t| match t {
            RuleToken::Word(w) => (0u8, w),
            RuleToken::Number(v, is_f) => (
                1u8,
                if is_f {
                    format!("{v}")
                } else {
                    format!("{}", v as i64)
                },
            ),
            RuleToken::Variable(n, _) => (2u8, n),
        })
        .collect()
}

fn closing_brace(text: &str, start: usize) -> Option<usize> {
    let b = text.as_bytes();
    let mut depth = 0i32;
    for i in start..b.len() {
        if b[i] == b'{' {
            depth += 1;
        } else if b[i] == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn split_options(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for i in 0..b.len() {
        match b[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b'|' if depth == 0 => {
                parts.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&text[start..]);
    parts
}

/// Match `CALL = re.compile(r"([A-Za-z]+)\(([^()]*)\)(?::|$)")` at start of `rest`.
fn match_call(rest: &str) -> Option<(&str, &str, &str)> {
    let b = rest.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_alphabetic() {
        i += 1;
    }
    if i == 0 || i >= b.len() || b[i] != b'(' {
        return None;
    }
    let fname = &rest[..i];
    let arg_start = i + 1;
    let mut j = arg_start;
    while j < b.len() && b[j] != b'(' && b[j] != b')' {
        j += 1;
    }
    if j >= b.len() || b[j] != b')' {
        return None;
    }
    let arg = &rest[arg_start..j];
    let after = j + 1;
    if after == b.len() {
        Some((fname, arg, ""))
    } else if b[after] == b':' {
        Some((fname, arg, &rest[after + 1..]))
    } else {
        None
    }
}

/// Match `CONDITION = re.compile(r"\s*(<=|>=|!=|<|>|=)\s*(-?\d+(?:\.\d+)?)\?")` at start of `s`.
fn match_condition(s: &str) -> Option<(&str, f64, usize)> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let op = if s[i..].starts_with("<=") {
        i += 2;
        "<="
    } else if s[i..].starts_with(">=") {
        i += 2;
        ">="
    } else if s[i..].starts_with("!=") {
        i += 2;
        "!="
    } else if s[i..].starts_with('<') {
        i += 1;
        "<"
    } else if s[i..].starts_with('>') {
        i += 1;
        ">"
    } else if s[i..].starts_with('=') {
        i += 1;
        "="
    } else {
        return None;
    };
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    let num_start = i;
    if i < b.len() && b[i] == b'-' {
        i += 1;
    }
    let dig_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == dig_start {
        return None;
    }
    if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
        i += 2;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i >= b.len() || b[i] != b'?' {
        return None;
    }
    let bound: f64 = s[num_start..i].parse().ok()?;
    Some((op, bound, i + 1))
}

fn strip_all_conditions(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        if let Some((_, _, consumed)) = match_condition(&s[i..]) {
            i += consumed;
        } else {
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn display_format(formatter: &str, v: &Value) -> Value {
    let Some(n) = v.as_f64() else {
        return v.clone();
    };
    let is_int = v.is_i64() || v.is_u64();
    match formatter {
        "abs" => {
            if is_int {
                json!(v.as_i64().unwrap().abs())
            } else {
                json!(n.abs())
            }
        }
        "inverseDiff" => {
            if is_int {
                json!(-v.as_i64().unwrap())
            } else {
                json!(-n)
            }
        }
        "percentMore" => {
            let r = ((n - 1.0) * 100.0 * 10000.0).round() / 10000.0;
            json!(r)
        }
        "percentLess" => {
            let r = ((1.0 - n) * 100.0 * 10000.0).round() / 10000.0;
            json!(r)
        }
        _ => v.clone(),
    }
}

fn render_into(
    text: &str,
    values: &HashMap<String, Value>,
    current: Option<&(String, Value)>,
    out: &mut Vec<RuleToken>,
) {
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find('{') {
        let start = pos + rel;
        tokenize_words(&text[pos..start], out);
        let Some(end) = closing_brace(text, start) else {
            return;
        };
        placeholder_into(&text[start + 1..end], values, current, out);
        pos = end + 1;
    }
    tokenize_words(&text[pos..], out);
}

fn placeholder_into(
    body: &str,
    values: &HashMap<String, Value>,
    current: Option<&(String, Value)>,
    out: &mut Vec<RuleToken>,
) {
    let (name, rest) = body.split_once(':').unwrap_or((body, ""));
    let variable: (String, Value) = if !name.is_empty() {
        let val = values
            .get(&name.to_ascii_lowercase())
            .cloned()
            .unwrap_or(Value::Null);
        (name.to_owned(), val)
    } else if let Some(cur) = current {
        cur.clone()
    } else {
        return;
    };
    let (formatter, argument, options, is_call): (Option<&str>, &str, &str, bool) =
        if let Some((f, a, o)) = match_call(rest) {
            (Some(f), a, o, true)
        } else if let Some(o) = rest.strip_prefix("plural:") {
            (Some("plural"), "", o, false)
        } else if let Some(o) = rest.strip_prefix("cond:") {
            (Some("cond"), "", o, false)
        } else if let Some(o) = rest.strip_prefix("show:") {
            (Some("show"), "", o, false)
        } else {
            (None, "", rest, false)
        };

    if options.is_empty() && formatter != Some("choose") {
        if rest.is_empty() || is_call {
            let icon = match formatter {
                Some("energyIcons") => Some("energy"),
                Some("starIcons") => Some("star"),
                _ => None,
            };
            let trimmed_arg = argument.trim();
            let literal = icon.is_some()
                && !trimmed_arg.is_empty()
                && trimmed_arg.bytes().all(|c| c.is_ascii_digit());
            if literal {
                let n: f64 = trimmed_arg.parse().unwrap_or(0.0);
                out.push(RuleToken::Number(n, false));
            } else {
                let mut val = variable.1.clone();
                if val.is_number() {
                    if let Some(f) = formatter {
                        val = display_format(f, &val);
                    }
                }
                out.push(RuleToken::Variable(variable.0, val));
            }
            if let Some(w) = icon {
                out.push(RuleToken::Word(w.to_owned()));
            }
            return;
        }
    }

    let choices = split_options(options);
    let chosen_owned: String;
    let chosen: &str = match formatter {
        Some("plural") => {
            let num = variable.1.as_f64();
            if num.is_none() || num != Some(1.0) || choices.len() == 1 {
                choices.last().copied().unwrap_or("")
            } else {
                choices[0]
            }
        }
        Some("cond") => {
            let num = variable.1.as_f64();
            let mut picked: Option<&str> = None;
            if let Some(n) = num {
                for &ch in &choices {
                    if let Some((op, bound, consumed)) = match_condition(ch) {
                        let ok = match op {
                            "<" => n < bound,
                            "<=" => n <= bound,
                            ">" => n > bound,
                            ">=" => n >= bound,
                            "=" => n == bound,
                            "!=" => n != bound,
                            _ => false,
                        };
                        if ok {
                            picked = Some(&ch[consumed..]);
                            break;
                        }
                    } else {
                        picked = Some(ch);
                        break;
                    }
                }
            }
            if let Some(p) = picked {
                p
            } else {
                chosen_owned = strip_all_conditions(choices.last().copied().unwrap_or(""));
                &chosen_owned
            }
        }
        Some("choose") => {
            let val_s = match &variable.1 {
                Value::String(s) => s.clone(),
                Value::Null => "None".to_owned(),
                Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
                other => other.to_string(),
            };
            let names: Vec<&str> = argument.split('|').collect();
            if let Some(idx) = names.iter().position(|&n| n == val_s) {
                choices.get(idx).copied().unwrap_or("")
            } else {
                choices.last().copied().unwrap_or("")
            }
        }
        _ => {
            if variable.1.as_bool() == Some(true) {
                choices.first().copied().unwrap_or("")
            } else if choices.len() > 1 {
                choices[1]
            } else {
                ""
            }
        }
    };
    render_into(chosen, values, Some(&variable), out);
}

fn shown(value: &Value) -> Value {
    if let Some(m) = value.as_object() {
        let masked = m.get("known").and_then(|v| v.as_bool()) == Some(false)
            || m.get("applicable").and_then(|v| v.as_bool()) == Some(false);
        if masked {
            Value::Null
        } else {
            m.get("value").cloned().unwrap_or(Value::Null)
        }
    } else {
        value.clone()
    }
}

fn entity_values(assets: &EncAssets, entity: &Map<String, Value>) -> HashMap<String, Value> {
    let mut values: HashMap<String, Value> = HashMap::new();
    let public_f = |name: &str| -> Value {
        if entity
            .get("known_masks")
            .and_then(|m| m.get(name))
            .and_then(|v| v.as_bool())
            == Some(false)
            || entity
                .get("applicable_masks")
                .and_then(|m| m.get(name))
                .and_then(|v| v.as_bool())
                == Some(false)
        {
            return Value::Null;
        }
        entity.get(name).map(shown).unwrap_or(Value::Null)
    };
    if let Some(stats) = entity.get("stats").and_then(|v| v.as_object()) {
        for (k, v) in stats {
            values.insert(k.to_ascii_lowercase(), shown(v));
        }
    }
    if let Some(named) = entity.get("named").and_then(|v| v.as_object()) {
        for (k, v) in named {
            values.insert(k.to_ascii_lowercase(), v.clone());
        }
    }
    values.insert(
        "ifupgraded".into(),
        json!(entity.get("upgraded").and_then(|v| v.as_bool()) == Some(true)),
    );
    values.insert("ismultiplayer".into(), json!(false));
    let ct = public_f("card_type");
    if !ct.is_null() {
        values.insert("cardtype".into(), ct);
    }
    if entity.get("content_id").and_then(|v| v.as_str()) == Some("CARD.MAD_SCIENCE") {
        let rider = public_f("rider_effect");
        if let Some(rs) = rider.as_str() {
            values.insert("hasrider".into(), json!(rs != "None"));
            for name in [
                "Violence",
                "Sapping",
                "Choking",
                "Energized",
                "Wisdom",
                "Chaos",
                "Expertise",
                "Curious",
                "Improvement",
            ] {
                values.insert(name.to_ascii_lowercase(), json!(rs == name));
            }
        } else {
            values.insert("hasrider".into(), Value::Null);
            for name in [
                "Violence",
                "Sapping",
                "Choking",
                "Energized",
                "Wisdom",
                "Chaos",
                "Expertise",
                "Curious",
                "Improvement",
            ] {
                values.insert(name.to_ascii_lowercase(), Value::Null);
            }
        }
    }
    if entity.get("entity_type").and_then(|v| v.as_str()) == Some("power") {
        values.insert(
            "onplayer".into(),
            json!(entity.get("owner_ref").and_then(|v| v.as_str()) == Some("player")),
        );
    }
    let amount_key = if entity.contains_key("stacks") {
        "stacks"
    } else {
        "counter"
    };
    let amount = public_f(amount_key);
    if !amount.is_null() {
        values.entry("amount".into()).or_insert_with(|| amount.clone());
        if entity.get("entity_type").and_then(|v| v.as_str()) == Some("pending_enchantment") {
            if let Some(cid) = entity.get("content_id").and_then(|v| v.as_str()) {
                for name in variables(assets, cid) {
                    values
                        .entry(name.to_ascii_lowercase())
                        .or_insert_with(|| amount.clone());
                }
            }
        }
    }
    values
}

pub fn program(
    assets: &EncAssets,
    entity: &Map<String, Value>,
    shared_effects: i32,
    compact: bool,
    cache: &mut AHashMap<String, Option<Arc<Effect>>>,
) -> Option<Arc<Effect>> {
    let content = entity
        .get("page_key")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| entity.get("content_id").and_then(|v| v.as_str()))?;
    template(assets, content)?;
    if shared_effects >= 3 && mechanisms::visible_id(entity, "content_id").is_none() {
        return None;
    }
    let stats_masked = shared_effects >= 3
        && (entity
            .get("known_masks")
            .and_then(|m| m.get("stats"))
            .and_then(|v| v.as_bool())
            == Some(false)
            || entity
                .get("applicable_masks")
                .and_then(|m| m.get("stats"))
                .and_then(|v| v.as_bool())
                == Some(false));
    let mut vals0 = entity_values(assets, entity);
    if stats_masked {
        if let Some(stats) = entity.get("stats").and_then(|v| v.as_object()) {
            for k in stats.keys() {
                vals0.remove(&k.to_ascii_lowercase());
            }
        }
    }
    let mut parts: Vec<(String, HashMap<String, Value>)> = vec![(content.to_owned(), vals0)];
    for key in ["enchantment", "affliction"] {
        if shared_effects >= 3 && mechanisms::visible_id(entity, key).is_none() {
            continue;
        }
        if let Some(ek) = entity.get(key).and_then(|v| v.as_str()) {
            if template(assets, ek).is_some() {
                let amt_key = format!("{key}_amount");
                let mut amount = entity.get(&amt_key).cloned().unwrap_or(Value::Null);
                if shared_effects >= 3 {
                    if entity
                        .get("known_masks")
                        .and_then(|m| m.get(&amt_key))
                        .and_then(|v| v.as_bool())
                        == Some(false)
                        || entity
                            .get("applicable_masks")
                            .and_then(|m| m.get(&amt_key))
                            .and_then(|v| v.as_bool())
                            == Some(false)
                    {
                        amount = Value::Null;
                    }
                    amount = shown(&amount);
                }
                let mut m = HashMap::new();
                for name in variables(assets, ek) {
                    m.insert(name.to_ascii_lowercase(), amount.clone());
                }
                parts.push((ek.to_owned(), m));
            }
        }
    }

    // Build deterministic cache key
    let mut ckey = format!("{shared_effects}:{compact}");
    for (c, vm) in &parts {
        ckey.push('|');
        ckey.push_str(c);
        let mut pairs: Vec<(&String, &Value)> = vm.iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        for (k, v) in pairs {
            ckey.push(';');
            ckey.push_str(k);
            ckey.push('=');
            ckey.push_str(&v.to_string());
        }
    }
    if let Some(hit) = cache.get(&ckey) {
        return hit.clone();
    }

    let built = build_program(assets, &parts, shared_effects, compact);
    if cache.len() >= 16384 {
        cache.clear();
    }
    cache.insert(ckey, built.clone());
    built
}

fn build_program(
    assets: &EncAssets,
    parts: &[(String, HashMap<String, Value>)],
    shared_effects: i32,
    compact: bool,
) -> Option<Arc<Effect>> {
    let mut tokens: Vec<RuleToken> = Vec::new();
    let mut descriptions: Vec<(&str, usize, Vec<RuleToken>)> = Vec::new();
    for (content, values) in parts {
        let mut text = template(assets, content)?;
        if compact && content.starts_with("ENCHANTMENT.") {
            if let Some((_, stem)) = content.split_once('.') {
                if let Some(full) = assets
                    .loc_tables
                    .get("enchantments")
                    .and_then(|m| m.get(&format!("{stem}.description")))
                {
                    text = full.as_str();
                }
            }
        }
        let mut rendered = Vec::new();
        render_into(text, values, None, &mut rendered);
        let avail = TOKEN_LIMIT.saturating_sub(tokens.len());
        rendered.truncate(avail);
        if shared_effects != 0 {
            descriptions.push((content.as_str(), 1 + tokens.len(), rendered.clone()));
        }
        tokens.extend(rendered);
    }
    if tokens.is_empty() {
        return None;
    }

    if compact && parts.len() == 1 {
        let words: Vec<String> = tokens
            .iter()
            .filter_map(|t| match t {
                RuleToken::Word(w) if w == "." => None,
                RuleToken::Word(w) => Some(w.clone()),
                RuleToken::Number(v, is_f) => Some(if *is_f {
                    v.to_string()
                } else {
                    (*v as i64).to_string()
                }),
                RuleToken::Variable(_, _) => Some("#".to_owned()),
            })
            .collect();
        let wrefs: Vec<&str> = words.iter().map(String::as_str).collect();
        let op = match wrefs.as_slice() {
            ["deal", "#", "damage"] => Some("DAMAGE"),
            ["gain", "#", "block"] => Some("BLOCK"),
            ["draw", "#", "cards"] | ["draw", "#", "card"] => Some("DRAW"),
            ["discard", "#", "cards"] | ["discard", "#", "card"] => Some("DISCARD"),
            _ => None,
        };
        if let Some(op_name) = op {
            let amt = tokens
                .iter()
                .find_map(|t| match t {
                    RuleToken::Variable(_, v) => Some(if v.is_number() { v.clone() } else { Value::Null }),
                    _ => None,
                })
                .unwrap_or(Value::Null);
            return Some(Arc::new(Effect::new(
                vec![fields_of(
                    assets,
                    &json!({"op": op_name, "amount": amt, "mode": "apply", "timing": "resolution"}),
                )],
                Vec::new(),
                Vec::new(),
            )));
        }
    }

    let mut effect = Effect::new(
        vec![fields_of(assets, &json!({"kind": "rule_text"}))],
        Vec::new(),
        Vec::new(),
    );
    for tok in &tokens {
        let node = match tok {
            RuleToken::Variable(name, val) => {
                if let Some(s) = val.as_str() {
                    json!({"variable": name, "content_id": s})
                } else if val.is_number() {
                    json!({"variable": name, "value": {"value": val, "known": true}})
                } else {
                    json!({"variable": name, "value": {"value": Value::Null, "known": false}})
                }
            }
            RuleToken::Word(w) => json!({"word": w}),
            RuleToken::Number(v, is_f) => {
                if *is_f {
                    json!({"number": v})
                } else {
                    json!({"number": *v as i64})
                }
            }
        };
        effect.nodes.push(fields_of(assets, &node));
    }
    let count = effect.nodes.len();
    for i in 1..count {
        effect.edges.push((0, i, "text_contains".into()));
        effect.edges.push((i, 0, "text_within".into()));
        for j in (i + 1)..count {
            match j - i {
                1 => {
                    effect.edges.push((i, j, "text_next".into()));
                    effect.edges.push((j, i, "text_previous".into()));
                }
                2 => {
                    effect.edges.push((i, j, "text_next2".into()));
                    effect.edges.push((j, i, "text_previous2".into()));
                }
                _ => {
                    effect.edges.push((i, j, "text_after".into()));
                    effect.edges.push((j, i, "text_before".into()));
                }
            }
        }
    }

    for (content, offset, rendered) in &descriptions {
        let accepted: &[String] = if shared_effects >= 3 {
            assets
                .mech_models
                .get(*content)
                .map(|v| v.as_slice())
                .unwrap_or(&[])
        } else {
            &[]
        };
        operations::annotate(assets, &mut effect, rendered, *offset, shared_effects, accepted);
        if compact && content.contains(".options.") {
            operations::event_steps(assets, &mut effect, rendered, *offset, content);
        }
        if compact && *content == "BATTLEWORN_DUMMY.pages.INITIAL" {
            for i in 1..rendered.len() {
                if matches!(&rendered[i], RuleToken::Word(w) if w == "turns") {
                    if let RuleToken::Number(v, is_f) = rendered[i - 1] {
                        let tl = if is_f { json!(v) } else { json!(v as i64) };
                        effect.nodes[0].extend(fields_of(assets, &json!({"turn_limit": tl})));
                        break;
                    }
                }
            }
        }
        if compact
            && matches!(
                *content,
                "RELIC.SWORD_OF_STONE" | "RELIC.WONGOS_MYSTERY_TICKET"
            )
        {
            let values = &parts[0].1;
            let data = if *content == "RELIC.SWORD_OF_STONE" {
                let threshold = values.get("elites").and_then(|v| v.as_f64());
                let progress = values.get("amount").and_then(|v| v.as_f64());
                let remaining = match (threshold, progress) {
                    (Some(t), Some(p)) => {
                        let r = (t - p).max(0.0);
                        if r.fract() == 0.0 {
                            json!(r as i64)
                        } else {
                            json!(r)
                        }
                    }
                    _ => Value::Null,
                };
                json!({
                    "op": "REPLACE_RELIC",
                    "trigger": "elite_victory",
                    "remaining_count": remaining,
                    "reveal": "after_trigger"
                })
            } else {
                let amt = values
                    .get("repeat")
                    .filter(|v| v.is_number())
                    .cloned()
                    .unwrap_or(Value::Null);
                let rem = values
                    .get("remainingcombats")
                    .filter(|v| v.is_number())
                    .cloned()
                    .unwrap_or(Value::Null);
                json!({
                    "op": "OBTAIN_RELIC",
                    "trigger": "combat_end",
                    "amount": amt,
                    "remaining_count": rem,
                    "reveal": "after_trigger"
                })
            };
            effect.nodes[0].extend(fields_of(assets, &data));
        }
    }

    if shared_effects >= 3 {
        let (content, values) = &parts[0];
        if let Some(app) = mechanisms::apply_power_node(assets, content, values) {
            let idx = effect.nodes.len();
            effect.nodes.push(fields_of(assets, &app));
            effect.edges.push((0, idx, "program_child".into()));
            effect.edges.push((idx, 0, "program_parent".into()));
        }
    }

    Some(Arc::new(effect))
}
