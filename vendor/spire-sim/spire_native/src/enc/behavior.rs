use crate::enc::fields::fields_of;
use crate::enc::programs::Effect;
use crate::enc::vocab::{EncAssets, ALPHA_GAME};
use ahash::AHashMap;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

const UNKNOWN_BRANCH: &str = "?";

fn behavior_tokens(text: &str) -> Vec<String> {
    // re.sub(r'(?<=[a-z0-9])(?=[A-Z])',' ',text).replace('_',' ') then WORDS.findall(lower)
    let chars: Vec<char> = text.chars().collect();
    let mut spaced = String::with_capacity(text.len() + 8);
    for (i, &c) in chars.iter().enumerate() {
        if i > 0
            && c.is_ascii_uppercase()
            && (chars[i - 1].is_ascii_lowercase() || chars[i - 1].is_ascii_digit())
        {
            spaced.push(' ');
        }
        if c == '_' {
            spaced.push(' ');
        } else {
            spaced.push(c.to_ascii_lowercase());
        }
    }
    // WORDS = r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\w\s]'
    let b = spaced.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(spaced[start..i].to_owned());
        } else if c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                i += 2;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.push(spaced[start..i].to_owned());
        } else {
            let ch = spaced[i..].chars().next().unwrap();
            if !ch.is_whitespace() {
                out.push(ch.to_string());
            }
            i += ch.len_utf8();
        }
    }
    out
}

fn initial_override(name: &str) -> Option<&'static [&'static str]> {
    match name {
        "CHOMPER" => Some(&["CLAMP_MOVE", "SCREECH_MOVE"]),
        "INKLET" => Some(&["JAB_MOVE", "WHIRLWIND_MOVE"]),
        "KIN_FOLLOWER" => Some(&["QUICK_SLASH_MOVE", "POWER_DANCE_MOVE"]),
        "WRIGGLER" => Some(&["SPAWNED_MOVE", "INIT_MOVE"]),
        "CORPSE_SLUG" => Some(&["WHIP_SLAP_MOVE", "GLOMP_MOVE", "GOOP_MOVE"]),
        "TWO_TAILED_RAT" => Some(&["SCRATCH_MOVE", "DISEASE_BITE_MOVE", "SCREECH_MOVE", "RAND"]),
        "SCROLL_OF_BITING" => Some(&["CHOMP", "CHEW", "MORE_TEETH"]),
        s if s.starts_with("DECIMILLIPEDE_SEGMENT") => {
            Some(&["WRITHE_MOVE", "BULK_MOVE", "CONSTRICT_MOVE"])
        }
        _ => None,
    }
}

fn stun_followup(name: &str) -> Option<&'static str> {
    match name {
        "LAGAVULIN_MATRIARCH" => Some("SLASH_MOVE"),
        "SLUMBERING_BEETLE" => Some("ROLL_OUT_MOVE"),
        "TUNNELER" => Some("BITE_MOVE"),
        "TERROR_EEL" => Some("TERROR_MOVE"),
        "CEREMONIAL_BEAST" => Some("BEAST_CRY_MOVE"),
        _ => None,
    }
}

fn parse_constant(val: &str, formulas: &HashMap<String, String>, deadly: Option<bool>) -> Option<i64> {
    let s = formulas.get(val).map(String::as_str).unwrap_or(val);
    if let Some(inner) = s
        .strip_prefix("AscensionHelper.GetValueIfAscension(AscensionLevel.DeadlyEnemies, ")
        .and_then(|x| x.strip_suffix(')'))
    {
        if let Some((a, b)) = inner.split_once(", ") {
            let va: i64 = a.parse().ok()?;
            let vb: i64 = b.parse().ok()?;
            if deadly.is_some() || va == vb {
                return Some(if deadly.unwrap_or(false) { va } else { vb });
            }
            return None;
        }
    }
    if !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()) {
        return s.parse().ok();
    }
    None
}

fn split_new_intents(rule: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let b = rule.as_bytes();
    let mut i = 0usize;
    while i + 6 < b.len() {
        if &rule[i..i + 6] == ", new " {
            // Check `\w+Intent(`
            let mut j = i + 6;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if rule[i + 6..j].ends_with("Intent") && j < b.len() && b[j] == b'(' {
                parts.push(&rule[start..i]);
                start = i + 2;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    parts.push(&rule[start..]);
    parts
}

fn attack_info(
    state: &Value,
    formulas: &HashMap<String, String>,
    deadly: Option<bool>,
) -> (Vec<String>, Option<i64>) {
    let mut icons = Vec::new();
    let mut hits: Option<i64> = None;
    if let Some(rules) = state["rules"].as_array() {
        for r in rules {
            let Some(rs) = r.as_str() else { continue };
            for expr in split_new_intents(rs) {
                let Some(rest) = expr.strip_prefix("new ") else {
                    continue;
                };
                let Some(open) = rest.find("Intent(") else {
                    continue;
                };
                if !rest.ends_with(')') {
                    continue;
                }
                let kind_raw = &rest[..open];
                if kind_raw.is_empty()
                    || !kind_raw
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'_')
                {
                    continue;
                }
                let args = &rest[open + "Intent(".len()..rest.len() - 1];
                let kind = match kind_raw {
                    "SingleAttack" => {
                        hits = Some(1);
                        "Attack"
                    }
                    "MultiAttack" => {
                        let last = args.rsplit(',').next().unwrap_or("").trim();
                        hits = parse_constant(last, formulas, deadly);
                        "Attack"
                    }
                    "DeathBlow" => {
                        hits = Some(1);
                        "DeathBlow"
                    }
                    "Debuff" if args.contains("true") => "DebuffStrong",
                    "Status" => "StatusCard",
                    other => other,
                };
                icons.push(kind.to_owned());
            }
        }
    }
    icons.sort();
    (icons, hits)
}

#[derive(Clone, Debug)]
enum EdgeRule {
    Fixed,
    Conditional(String),
    Random {
        cooldown: usize,
        repeat: usize,
        once: bool,
        weight: Option<f64>,
    },
}

fn parse_random_rule(rule: &str) -> Option<(usize, usize, bool, Option<f64>)> {
    // (?:(\d+) )?(?:MoveRepeatType\.(CannotRepeat|CanRepeatForever|UseOnlyOnce)|(\d+))(?: (?:\(\) => )?(\d+(?:\.\d+)?)f)?
    let mut rest = rule.trim();
    let mut dynamic = false;
    if let Some((prefix, _)) = rest.split_once(" () => ") {
        // Check if suffix is a pure `<num>f`
        let suf = &rest[prefix.len() + " () => ".len()..];
        let is_simple_f = suf.ends_with('f') && suf[..suf.len() - 1].parse::<f64>().is_ok();
        if !is_simple_f {
            rest = prefix;
            dynamic = true;
        }
    }
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.is_empty() {
        return None;
    }
    let mut idx = 0usize;
    let mut cooldown = 0usize;
    let mut repeat = 0usize;
    let mut once = false;

    // Optional leading cooldown if next token is MoveRepeatType.* or another integer
    if parts.len() >= 2
        && parts[0].bytes().all(|c| c.is_ascii_digit())
        && (parts[1].starts_with("MoveRepeatType.")
            || parts[1].bytes().all(|c| c.is_ascii_digit()))
    {
        cooldown = parts[0].parse().ok()?;
        idx = 1;
    }
    if idx >= parts.len() {
        return None;
    }
    if let Some(mrt) = parts[idx].strip_prefix("MoveRepeatType.") {
        match mrt {
            "CannotRepeat" => repeat = 1,
            "CanRepeatForever" => repeat = 0,
            "UseOnlyOnce" => once = true,
            _ => return None,
        }
        idx += 1;
    } else if parts[idx].bytes().all(|c| c.is_ascii_digit()) {
        repeat = parts[idx].parse().ok()?;
        idx += 1;
    } else {
        return None;
    }

    let mut weight = if dynamic { None } else { Some(1.0) };
    if idx < parts.len() {
        // Skip `() =>`
        if idx + 2 < parts.len() && parts[idx] == "()" && parts[idx + 1] == "=>" {
            idx += 2;
        }
        if idx < parts.len() && parts[idx].ends_with('f') {
            let num_s = &parts[idx][..parts[idx].len() - 1];
            weight = Some(num_s.parse::<f64>().ok()?);
        }
    }
    Some((cooldown, repeat, once, weight))
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Position {
    move_name: String,
    recent: Vec<String>,
    used_once: BTreeSet<String>,
    from_start: bool,
    completed: usize,
}

impl Position {
    fn new_empty(from_start: bool) -> Self {
        Self {
            move_name: String::new(),
            recent: Vec::new(),
            used_once: BTreeSet::new(),
            from_start,
            completed: 0,
        }
    }
}

struct MoveGraph {
    name: String,
    moves: HashMap<String, (Vec<String>, Option<i64>)>,
    count_moves: Vec<&'static str>,
    threshold: usize,
    edges: HashMap<String, Vec<(String, EdgeRule)>>,
    once: HashSet<String>,
    lookback: usize,
    initial: Vec<String>,
}

impl MoveGraph {
    fn build(content: &str, entry: Option<&Value>, deadly: Option<bool>) -> Self {
        let name = content.strip_prefix("MONSTER.").unwrap_or(content).to_owned();
        let mut formulas: HashMap<String, String> = HashMap::new();
        if let Some(fmap) = entry.and_then(|e| e.get("formulas")).and_then(|v| v.as_object()) {
            for (k, v) in fmap {
                if let Some(s) = v.as_str() {
                    formulas.insert(k.clone(), s.to_owned());
                }
            }
        }
        if name == "BYRDONIS" {
            formulas.insert("PeckRepeat".into(), "3".into());
        }
        let mut moves = HashMap::new();
        let mut edges: HashMap<String, Vec<(String, EdgeRule)>> = HashMap::new();
        if let Some(states) = entry.and_then(|e| e.get("states")).and_then(|v| v.as_array()) {
            for s in states {
                let sid = s["id"].as_str().unwrap_or("").to_owned();
                edges.entry(sid.clone()).or_default();
                if s["kind"].as_str() == Some("move") {
                    moves.insert(sid, attack_info(s, &formulas, deadly));
                }
            }
        }
        let (count_moves, threshold): (Vec<&'static str>, usize) = match name.as_str() {
            "TEST_SUBJECT" => (vec!["RESPAWN_MOVE"], 2),
            "KNOWLEDGE_DEMON" => (vec!["CURSE_OF_KNOWLEDGE_MOVE"], 3),
            "TWO_TAILED_RAT" => (vec!["SCRATCH_MOVE", "DISEASE_BITE_MOVE", "SCREECH_MOVE"], 2),
            _ => (Vec::new(), 0),
        };
        let initial: Vec<String> = if let Some(ov) = initial_override(&name) {
            ov.iter().map(|s| (*s).to_owned()).collect()
        } else {
            entry
                .and_then(|e| e.get("initial"))
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut once = HashSet::new();
        let mut lookback = 1usize;
        if let Some(earr) = entry.and_then(|e| e.get("edges")).and_then(|v| v.as_array()) {
            for edge in earr {
                let src = edge["source"].as_str().unwrap_or("");
                let tgt = edge["target"].as_str().unwrap_or("");
                let kind = edge["kind"].as_str().unwrap_or("");
                let rule_str = edge["rule"].as_str().unwrap_or("");
                if name == "INKLET" && kind == "fixed" && src != "JAB_MOVE" && tgt == "RAND" {
                    continue;
                }
                let er = match kind {
                    "random" => {
                        if let Some((cd, rep, o, w)) = parse_random_rule(rule_str) {
                            if o {
                                once.insert(tgt.to_owned());
                            }
                            lookback = lookback.max(cd).max(rep);
                            EdgeRule::Random {
                                cooldown: cd,
                                repeat: rep,
                                once: o,
                                weight: w,
                            }
                        } else {
                            EdgeRule::Fixed
                        }
                    }
                    "conditional" => EdgeRule::Conditional(rule_str.to_owned()),
                    _ => EdgeRule::Fixed,
                };
                edges
                    .entry(src.to_owned())
                    .or_default()
                    .push((tgt.to_owned(), er));
            }
        }
        Self {
            name,
            moves,
            count_moves,
            threshold,
            edges,
            once,
            lookback,
            initial,
        }
    }

    fn after_move(&self, pos: &Position) -> usize {
        let inc = usize::from(self.count_moves.iter().any(|&m| m == pos.move_name));
        (pos.completed + inc).min(self.threshold)
    }

    fn record(&self, pos: &Position, mv: &str) -> Position {
        let mut recent = pos.recent.clone();
        recent.push(mv.to_owned());
        if recent.len() > self.lookback {
            let drop_n = recent.len() - self.lookback;
            recent.drain(0..drop_n);
        }
        let mut used_once = pos.used_once.clone();
        if self.once.contains(mv) {
            used_once.insert(mv.to_owned());
        }
        Position {
            move_name: mv.to_owned(),
            recent,
            used_once,
            from_start: pos.from_start,
            completed: self.after_move(pos),
        }
    }

    fn matches(&self, mv: &str, icons: &[String]) -> bool {
        let Some((expected, hits)) = self.moves.get(mv) else {
            return false;
        };
        let mut got: Vec<&str> = icons
            .iter()
            .map(|i| i.split(':').next().unwrap_or(i.as_str()))
            .collect();
        got.sort_unstable();
        if got.len() != expected.len() || !got.iter().zip(expected.iter()).all(|(a, b)| a == b) {
            return false;
        }
        if let Some(h) = hits {
            for icon in icons {
                if let Some((kind, _)) = icon.split_once(':') {
                    if *icon != format!("{kind}:{h}") {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn advance(
        &self,
        state: &str,
        place: &Position,
        slot: Option<&str>,
        seen: &HashSet<String>,
    ) -> HashMap<String, Option<f64>> {
        if seen.contains(state) {
            let mut m = HashMap::new();
            m.insert(UNKNOWN_BRANCH.to_owned(), None);
            return m;
        }
        let Some(elist) = self.edges.get(state) else {
            let mut m = HashMap::new();
            m.insert(UNKNOWN_BRANCH.to_owned(), None);
            return m;
        };
        let mut options: Vec<(HashMap<String, Option<f64>>, Option<f64>)> = Vec::new();
        for (target, er) in elist {
            let mut weight = Some(1.0f64);
            let mut cond_true = false;
            match er {
                EdgeRule::Fixed => {}
                EdgeRule::Conditional(rule) => {
                    let cond = rule.strip_prefix("() => ").unwrap_or(rule);
                    let mut truth: Option<bool> = None;
                    if cond == "true" || cond == "false" {
                        truth = Some(cond == "true");
                    }
                    if let Some(inner) = cond
                        .strip_prefix("base.Creature.SlotName == \"")
                        .and_then(|s| s.strip_suffix('"'))
                    {
                        if let Some(sl) = slot.filter(|s| !s.is_empty()) {
                            truth = Some(sl == inner);
                        }
                    }
                    if cond.starts_with("Respawns ") || cond.starts_with("_curseOfKnowledgeCounter ") {
                        let cnt = self.after_move(place);
                        if place.from_start || cnt >= self.threshold {
                            truth = Some(if cond.contains('<') {
                                cnt < self.threshold
                            } else {
                                cnt >= self.threshold
                            });
                        }
                    }
                    if truth == Some(false) {
                        continue;
                    }
                    cond_true = truth == Some(true);
                    weight = if cond_true { Some(1.0) } else { None };
                }
                EdgeRule::Random {
                    cooldown,
                    repeat,
                    once,
                    weight: rw,
                } => {
                    let mut w = *rw;
                    let suffix = &place.recent;
                    if self.name == "TWO_TAILED_RAT"
                        && ((place.from_start && self.after_move(place) < self.threshold)
                            || place.used_once.contains("CALL_FOR_BACKUP_MOVE"))
                    {
                        w = Some(if *once { 0.0 } else { 1.0 });
                    }
                    let cd_hit = *cooldown > 0
                        && suffix
                            .iter()
                            .rev()
                            .take(*cooldown)
                            .any(|m| m == target);
                    if cd_hit || (*once && place.used_once.contains(target)) {
                        continue;
                    }
                    if *repeat > 0
                        && suffix.len() >= *repeat
                        && suffix.iter().rev().take(*repeat).all(|m| m == target)
                    {
                        continue;
                    }
                    if !place.from_start
                        && (*once
                            || suffix.len() < *cooldown
                            || (suffix.len() < *repeat && suffix.iter().all(|m| m == target)))
                    {
                        w = None;
                    }
                    weight = w;
                }
            }
            if weight != Some(0.0) {
                let nested = if self.moves.contains_key(target) {
                    let mut m = HashMap::new();
                    m.insert(target.clone(), Some(1.0));
                    m
                } else {
                    let mut next_seen = seen.clone();
                    next_seen.insert(state.to_owned());
                    self.advance(target, place, slot, &next_seen)
                };
                options.push((nested, weight));
            }
            if cond_true {
                break;
            }
        }
        if options.is_empty() {
            let mut m = HashMap::new();
            m.insert(UNKNOWN_BRANCH.to_owned(), None);
            return m;
        }
        if options.len() == 1 {
            return options.into_iter().next().unwrap().0;
        }
        let total: Option<f64> = if options.iter().all(|(_, w)| w.is_some()) {
            Some(options.iter().map(|(_, w)| w.unwrap()).sum())
        } else {
            None
        };
        let mut result: HashMap<String, Option<f64>> = HashMap::new();
        for (moves, w) in options {
            for (mv, ch) in moves {
                let contrib = match (total, w, ch) {
                    (Some(t), Some(wv), Some(cv)) if t != 0.0 => Some(wv * cv / t),
                    _ => None,
                };
                add_prob(&mut result, mv, contrib);
            }
        }
        normalize_str_map(result)
    }

    fn next(&self, place: &Position, slot: Option<&str>) -> HashMap<String, Option<f64>> {
        if let Some(rest) = place.move_name.strip_prefix("resume:") {
            let mut m = HashMap::new();
            m.insert(rest.to_owned(), Some(1.0));
            return m;
        }
        if place.move_name == UNKNOWN_BRANCH {
            let mut m = HashMap::new();
            m.insert(UNKNOWN_BRANCH.to_owned(), None);
            return m;
        }
        self.advance(&place.move_name, place, slot, &HashSet::new())
    }
}

fn add_prob<K: Eq + std::hash::Hash>(table: &mut HashMap<K, Option<f64>>, key: K, chance: Option<f64>) {
    match table.get(&key).copied() {
        None => {
            table.insert(key, chance);
        }
        Some(old) => {
            let merged = match (old, chance) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            };
            table.insert(key, merged);
        }
    }
}

fn normalize_str_map(mut table: HashMap<String, Option<f64>>) -> HashMap<String, Option<f64>> {
    if table.len() == 1 && !table.contains_key(UNKNOWN_BRANCH) {
        for v in table.values_mut() {
            *v = Some(1.0);
        }
        return table;
    }
    if table.values().any(|v| v.is_none()) {
        for v in table.values_mut() {
            *v = None;
        }
        return table;
    }
    let total: f64 = table.values().filter_map(|v| *v).sum();
    if total == 0.0 {
        return HashMap::new();
    }
    for v in table.values_mut() {
        if let Some(p) = v {
            *p /= total;
        }
    }
    table
}

fn normalize_pos_map(mut table: HashMap<Position, Option<f64>>) -> HashMap<Position, Option<f64>> {
    if table.len() == 1 {
        let only_unknown = table.keys().next().unwrap().move_name == UNKNOWN_BRANCH;
        if !only_unknown {
            for v in table.values_mut() {
                *v = Some(1.0);
            }
            return table;
        }
    }
    if table.values().any(|v| v.is_none()) {
        for v in table.values_mut() {
            *v = None;
        }
        return table;
    }
    let total: f64 = table.values().filter_map(|v| *v).sum();
    if total == 0.0 {
        return HashMap::new();
    }
    for v in table.values_mut() {
        if let Some(p) = v {
            *p /= total;
        }
    }
    table
}

fn next_positions(
    graph: &MoveGraph,
    places: &HashMap<Position, Option<f64>>,
    slot: Option<&str>,
) -> HashMap<Position, Option<f64>> {
    let mut reached = HashMap::new();
    for (place, &prior) in places {
        if place.move_name.is_empty() {
            continue;
        }
        for (mv, chance) in graph.next(place, slot) {
            let p = match (prior, chance) {
                (Some(a), Some(b)) => Some(a * b),
                _ => None,
            };
            add_prob(&mut reached, graph.record(place, &mv), p);
        }
    }
    normalize_pos_map(reached)
}

fn candidates(
    graph: &MoveGraph,
    places: &HashMap<Position, Option<f64>>,
    icons: &[String],
    slot: Option<&str>,
    resync: bool,
) -> HashMap<Position, Option<f64>> {
    let mut found = HashMap::new();
    for (place, &prior) in places {
        let moves = if !place.move_name.is_empty() {
            graph.next(place, slot)
        } else if place.from_start && !graph.initial.is_empty() {
            let mut m = HashMap::new();
            let single = graph.initial.len() == 1;
            for init in &graph.initial {
                let choices = if graph.moves.contains_key(init) {
                    let mut c = HashMap::new();
                    c.insert(init.clone(), Some(1.0));
                    c
                } else {
                    graph.advance(init, place, slot, &HashSet::new())
                };
                for (mv, ch) in choices {
                    add_prob(&mut m, mv, if single { ch } else { None });
                }
            }
            m
        } else {
            graph
                .moves
                .keys()
                .map(|k| (k.clone(), None))
                .collect()
        };
        for (mv, ch) in moves {
            if graph.moves.contains_key(&mv) && graph.matches(&mv, icons) {
                let p = match (prior, ch) {
                    (Some(a), Some(b)) => Some(a * b),
                    _ => None,
                };
                add_prob(&mut found, graph.record(place, &mv), p);
            }
        }
    }
    if found.is_empty() && resync {
        let empty = Position::new_empty(false);
        for mv in graph.moves.keys() {
            if graph.matches(mv, icons) {
                found.insert(graph.record(&empty, mv), None);
            }
        }
    }
    normalize_pos_map(found)
}

fn after_interrupt(
    graph: &MoveGraph,
    places: &HashMap<Position, Option<f64>>,
    icons: &[String],
    slot: Option<&str>,
    stun_sources: &[String],
) -> HashMap<Position, Option<f64>> {
    let replacements: Vec<&String> = graph
        .moves
        .keys()
        .filter(|m| graph.matches(m, icons))
        .collect();
    let mut result = HashMap::new();
    let fallback_vec = vec![Position::new_empty(false)];
    let iter_places: Vec<&Position> = if places.is_empty() {
        fallback_vec.iter().collect()
    } else {
        places.keys().collect()
    };
    let is_stun = icons.len() == 1 && icons[0] == "Stun";
    let is_revival = icons.len() == 1
        && icons[0] == "Heal"
        && matches!(graph.name.as_str(), "EYE_WITH_TEETH" | "PARAFRIGHT");
    let has_shriek = stun_sources.iter().any(|s| s == "POWER.SHRIEK_POWER");

    for place in iter_places {
        if stun_sources.is_empty() {
            for mv in &replacements {
                result.insert(
                    Position {
                        move_name: (*mv).clone(),
                        recent: place.recent.clone(),
                        used_once: place.used_once.clone(),
                        from_start: place.from_start,
                        completed: place.completed,
                    },
                    None,
                );
            }
        }
        if is_stun || is_revival {
            let mut follow: HashSet<String> = if let Some(last) = place.recent.last() {
                let mut s = HashSet::new();
                s.insert(last.clone());
                s
            } else {
                graph.moves.keys().cloned().collect()
            };
            if stun_sources.is_empty() && !is_revival {
                if let Some(sf) = stun_followup(&graph.name) {
                    follow.insert(sf.to_owned());
                }
            }
            if graph.name == "THIEVING_HOPPER" {
                for k in graph.next(place, slot).into_keys() {
                    follow.insert(k);
                }
            }
            if has_shriek {
                if stun_sources.len() == 1 {
                    follow.clear();
                }
                follow.insert("TERROR_MOVE".to_owned());
            }
            for mv in follow {
                if graph.moves.contains_key(&mv) {
                    result.insert(
                        Position {
                            move_name: format!("resume:{mv}"),
                            recent: place.recent.clone(),
                            used_once: place.used_once.clone(),
                            from_start: place.from_start,
                            completed: place.completed,
                        },
                        None,
                    );
                }
            }
        }
    }
    normalize_pos_map(result)
}

fn forecast(
    assets: &EncAssets,
    content: Option<&str>,
    observed: &[String],
    from_start: bool,
    slot: Option<&str>,
    deadly: Option<bool>,
    tracked_changes: bool,
    alpha: bool,
    stun_sources: &[String],
    cache: &mut AHashMap<String, Vec<Arc<Effect>>>,
) -> Vec<Arc<Effect>> {
    let ckey = format!(
        "{:?}|{:?}|{}|{:?}|{:?}|{}|{}|{:?}",
        content, observed, from_start, slot, deadly, tracked_changes, alpha, stun_sources
    );
    if let Some(hit) = cache.get(&ckey) {
        return hit.clone();
    }
    let cid = content.unwrap_or("");
    let entry = assets.monsters.get(cid);
    let graph = MoveGraph::build(cid, entry, deadly);
    let mut places: HashMap<Position, Option<f64>> = HashMap::new();
    places.insert(Position::new_empty(from_start), Some(1.0));

    for (turn_index, turn) in observed.iter().enumerate() {
        let sources: &[String] = if turn_index + 1 == observed.len() {
            stun_sources
        } else {
            &[]
        };
        let displays: Vec<Vec<String>> = turn
            .split('>')
            .map(|part| {
                part.split(',')
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .collect();
        let first = &displays[0];
        if first.is_empty() {
            places.clear();
            continue;
        }
        let is_single_stun_or_rev = displays.len() == 1
            && ((first.len() == 1 && first[0] == "Stun")
                || (first.len() == 1
                    && first[0] == "Heal"
                    && matches!(graph.name.as_str(), "EYE_WITH_TEETH" | "PARAFRIGHT")));
        if is_single_stun_or_rev {
            let natural = candidates(&graph, &places, first, slot, false);
            if from_start && tracked_changes && !natural.is_empty() && sources.is_empty() {
                places = natural;
            } else {
                let mut incoming = next_positions(&graph, &places, slot);
                if incoming.is_empty() {
                    let empty = Position::new_empty(false);
                    for m in graph.moves.keys() {
                        incoming.insert(graph.record(&empty, m), None);
                    }
                }
                let mut merged = after_interrupt(&graph, &incoming, first, slot, sources);
                if sources.is_empty() {
                    for (k, v) in natural {
                        merged.entry(k).or_insert(v);
                    }
                }
                places = normalize_pos_map(merged);
            }
        } else {
            places = candidates(&graph, &places, first, slot, true);
        }
        for (idx, new_icons) in displays.iter().enumerate().skip(1) {
            let s = if idx == displays.len() - 1 {
                sources
            } else {
                &[]
            };
            places = after_interrupt(&graph, &places, new_icons, slot, s);
        }
    }

    let horizons: &[usize] = if alpha { &[0, 1, 2] } else { &[1, 2] };
    let mut results = Vec::with_capacity(horizons.len());
    let coverage_complete = entry
        .and_then(|e| e.get("coverage"))
        .and_then(|v| v.as_str())
        == Some("complete");

    for &horizon in horizons {
        if horizon > 0 {
            places = next_positions(&graph, &places, slot);
        }
        let mut totals: HashMap<String, Option<f64>> = HashMap::new();
        for (place, &chance) in &places {
            add_prob(&mut totals, place.move_name.clone(), chance);
        }
        if horizon == 0 && !observed.is_empty() && !coverage_complete {
            let last = observed.last().unwrap();
            let tail = last.rsplit('>').next().unwrap_or(last);
            let icons: Vec<String> = tail.split(',').map(str::to_owned).collect();
            let matches: HashSet<String> = graph
                .moves
                .keys()
                .filter(|m| graph.matches(m, &icons))
                .cloned()
                .collect();
            if matches.iter().any(|m| !totals.contains_key(m)) {
                for m in matches {
                    totals.insert(m, None);
                }
                for v in totals.values_mut() {
                    *v = None;
                }
            }
        }
        if horizon == 0 && alpha && !observed.is_empty() {
            let last = observed.last().unwrap();
            let tail = last.rsplit('>').next().unwrap_or(last);
            let icons: Vec<&str> = tail.split(',').collect();
            if icons == ["Stun"] {
                totals.retain(|k, _| !k.starts_with("resume:"));
                if !stun_sources.is_empty() {
                    totals.clear();
                    totals.insert("STUNNED".to_owned(), Some(1.0));
                } else {
                    totals.insert("STUNNED".to_owned(), None);
                    for v in totals.values_mut() {
                        *v = None;
                    }
                }
            }
        }
        let norm: BTreeMap<String, Option<f64>> = normalize_str_map(totals).into_iter().collect();
        let mut rows = Vec::new();
        for (mv, chance) in norm {
            let ch_val = chance.map(|p| json!(p)).unwrap_or(Value::Null);
            if mv == UNKNOWN_BRANCH {
                rows.push(fields_of(
                    assets,
                    &json!({"intent": "Unknown", "move_probability": Value::Null}),
                ));
                continue;
            }
            if mv.starts_with("resume:") {
                rows.push(fields_of(
                    assets,
                    &json!({"intent": "Stun", "move_probability": ch_val}),
                ));
                continue;
            }
            if mv == "STUNNED" && !graph.moves.contains_key(&mv) {
                rows.push(fields_of(
                    assets,
                    &json!({
                        "intent": "Stun",
                        "content_id": format!("MOVE:{}.STUNNED", graph.name),
                        "move_probability": ch_val
                    }),
                ));
                continue;
            }
            let (icons, hits) = &graph.moves[&mv];
            let intent_arr: Vec<String> = if icons.is_empty() {
                vec!["Unknown".to_owned()]
            } else {
                icons.clone()
            };
            let mut row_map = Map::new();
            row_map.insert("intent".into(), json!(intent_arr));
            row_map.insert("attempt".into(), json!(behavior_tokens(&mv)));
            row_map.insert("move_probability".into(), ch_val);
            row_map.insert(
                "hits".into(),
                hits.map(|h| json!(h)).unwrap_or(Value::Null),
            );
            row_map.insert("damage".into(), Value::Null);
            if alpha {
                row_map.insert(
                    "content_id".into(),
                    json!(format!("MOVE:{}.{mv}", graph.name)),
                );
            }
            rows.push(fields_of(assets, &Value::Object(row_map)));
        }
        if rows.is_empty() {
            rows.push(fields_of(
                assets,
                &json!({"intent": "Unknown", "move_probability": Value::Null}),
            ));
        }
        results.push(Arc::new(Effect::new(rows, Vec::new(), Vec::new())));
    }

    if cache.len() >= 2048 {
        cache.clear();
    }
    cache.insert(ckey, results.clone());
    results
}

fn visible<'a>(row: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    if row
        .get("known_masks")
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_bool())
        == Some(false)
        || row
            .get("applicable_masks")
            .and_then(|m| m.get(key))
            .and_then(|v| v.as_bool())
            == Some(false)
    {
        return None;
    }
    let val = row.get(key)?;
    if let Some(m) = val.as_object() {
        let k = m.get("known").and_then(|v| v.as_bool()).unwrap_or(true);
        let a = m.get("applicable").and_then(|v| v.as_bool()).unwrap_or(true);
        if k && a {
            m.get("value")
        } else {
            None
        }
    } else {
        Some(val)
    }
}

fn icon_str(row: &Map<String, Value>) -> String {
    let icon = visible(row, "intent").and_then(|v| v.as_str());
    let hits = visible(row, "hits").and_then(|v| v.as_i64());
    let Some(ic) = icon else {
        return "Unknown".to_owned();
    };
    if matches!(ic, "Attack" | "DeathBlow") {
        if let Some(h) = hits {
            return format!("{ic}:{h}");
        }
    }
    ic.to_owned()
}

pub fn horizon_entities(
    assets: &EncAssets,
    entities: Vec<Map<String, Value>>,
    alpha: bool,
    forecast_cache: &mut AHashMap<String, Vec<Arc<Effect>>>,
) -> (Vec<Map<String, Value>>, HashMap<usize, Arc<Effect>>) {
    let foes: Vec<Map<String, Value>> = entities
        .iter()
        .filter(|e| {
            e.get("entity_type").and_then(|v| v.as_str()) == Some("enemy")
                && e.get("ref").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
        })
        .cloned()
        .collect();
    if foes.is_empty() {
        return (entities, HashMap::new());
    }
    let owners: HashSet<String> = foes
        .iter()
        .map(|e| e["ref"].as_str().unwrap().to_owned())
        .collect();
    let player = entities
        .iter()
        .find(|e| e.get("entity_type").and_then(|v| v.as_str()) == Some("player"));
    let deadly = player
        .and_then(|p| visible(p, "ascension"))
        .and_then(|v| v.as_i64())
        .map(|a| a >= 9);

    let mut now: HashMap<String, Vec<Map<String, Value>>> = HashMap::new();
    let mut prior: HashMap<String, Vec<Map<String, Value>>> = HashMap::new();
    let mut output: Vec<Map<String, Value>> = Vec::with_capacity(entities.len() + foes.len() * 3);

    for entity in entities {
        let kind = entity.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        let owner = entity.get("owner_ref").and_then(|v| v.as_str()).unwrap_or("");
        if matches!(kind, "intent" | "previous_intent") && owners.contains(owner) {
            let has_ref = entity.get("ref").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty());
            if kind == "intent" {
                now.entry(owner.to_owned()).or_default().push(entity.clone());
            } else {
                prior.entry(owner.to_owned()).or_default().push(entity.clone());
            }
            if !has_ref {
                continue;
            }
        }
        output.push(entity);
    }

    let mut programs: HashMap<usize, Arc<Effect>> = HashMap::new();
    let empty_vec: Vec<Map<String, Value>> = Vec::new();
    for enemy in &foes {
        let rf = enemy["ref"].as_str().unwrap();
        let current = now.get(rf).unwrap_or(&empty_vec);
        let previous = prior.get(rf).unwrap_or(&empty_vec);
        let prefix = previous
            .iter()
            .find(|r| r.contains_key("history_from_start") || r.contains_key("intent_history"));
        let mut past: Vec<String> = prefix
            .and_then(|p| visible(p, "intent_history"))
            .and_then(|v| v.as_array())
            .filter(|a| a.iter().all(|x| x.is_string()))
            .map(|a| a.iter().map(|x| x.as_str().unwrap().to_owned()).collect())
            .unwrap_or_default();
        if past.is_empty() && previous.iter().any(|r| r.get("intent").is_some_and(|v| !v.is_null())) {
            let joined: Vec<String> = previous
                .iter()
                .filter(|r| r.get("intent").is_some_and(|v| !v.is_null()))
                .map(icon_str)
                .collect();
            past.push(joined.join(","));
        }
        let turn: String = current.iter().map(icon_str).collect::<Vec<_>>().join(",");
        let replaced = previous.iter().find_map(|r| {
            visible(r, "replaced_intent")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        });
        let mut history = past;
        history.push(if let Some(rep) = replaced {
            format!("{rep}>{turn}")
        } else {
            turn
        });
        let start = if let Some(p) = prefix {
            visible(p, "history_from_start").and_then(|v| v.as_bool()) == Some(true)
        } else {
            previous.iter().any(|r| {
                r.get("known").and_then(|v| v.as_bool()) == Some(true)
                    && r.get("applicable").and_then(|v| v.as_bool()) == Some(false)
            })
        };
        let slot = previous.iter().find_map(|r| {
            visible(r, "intent_origin_slot")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
        });
        let current_values: Vec<Map<String, Value>> = current
            .iter()
            .map(|r| {
                let mut m = Map::new();
                for k in [
                    "intent",
                    "hits",
                    "damage",
                    "total_damage",
                    "known_masks",
                    "applicable_masks",
                ] {
                    if let Some(v) = r.get(k) {
                        m.insert(k.into(), v.clone());
                    }
                }
                m
            })
            .collect();
        let mut mem_nodes: Vec<_> = if current_values.is_empty() {
            vec![fields_of(assets, &json!({"intent": "Unknown"}))]
        } else {
            current_values
                .iter()
                .map(|m| fields_of(assets, &Value::Object(m.clone())))
                .collect()
        };
        let content = visible(enemy, "content_id").and_then(|v| v.as_str());
        let sources: Vec<String> = previous
            .iter()
            .find_map(|r| {
                r.get("stun_sources")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect()
                    })
            })
            .unwrap_or_default();
        let mut future = forecast(
            assets,
            content,
            &history,
            start,
            slot.as_deref(),
            deadly,
            prefix.is_some(),
            alpha,
            &sources,
            forecast_cache,
        );
        let mem_eff = if alpha {
            let possible = future.remove(0);
            mem_nodes.extend(possible.nodes.iter().cloned());
            for s in &sources {
                mem_nodes.push(fields_of(
                    assets,
                    &json!({"content_id": s, "kind": "stun_source"}),
                ));
            }
            Arc::new(Effect::new(mem_nodes, Vec::new(), Vec::new()))
        } else {
            Arc::new(Effect::new(mem_nodes, Vec::new(), Vec::new()))
        };
        let mut all_effs = Vec::with_capacity(1 + future.len());
        all_effs.push(mem_eff);
        all_effs.extend(future);
        for (i, eff) in all_effs.into_iter().enumerate() {
            let known = eff.nodes.iter().any(|row| {
                row.iter().any(|f| {
                    f.name == "intent" && f.number[1] != 0.0 && f.symbol != "intent=Unknown"
                })
            });
            let cov = if known {
                if i > 0 { "partial" } else { "complete" }
            } else {
                "unknown"
            };
            let mut ent = Map::new();
            ent.insert("entity_type".into(), json!("intent_summary"));
            ent.insert("owner_ref".into(), json!(rf));
            ent.insert("horizon".into(), json!(i));
            ent.insert("effect_coverage".into(), json!(cov));
            if i == 0 {
                let mut sp = json!({
                    "op": "OPAQUE_RULE",
                    "observed": current_values.iter().map(|m| Value::Object(m.clone())).collect::<Vec<_>>(),
                    "history": history,
                    "start": start,
                    "slot": slot,
                    "tracked_changes": prefix.is_some()
                });
                if !sources.is_empty() {
                    sp["stun_sources"] = json!(sources);
                }
                ent.insert("semantic_program".into(), sp);
            }
            let out_idx = output.len();
            programs.insert(out_idx, eff);
            output.push(ent);
        }
    }
    let _ = ALPHA_GAME;
    (output, programs)
}
