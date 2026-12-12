pub mod engine;
pub mod phase_entities;
pub mod public_cards;
pub mod public_items;
pub mod public_memory;
pub mod selection;
pub mod training_actions;

use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

pub const GAME: &str = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d";
pub const ADAPTER: &str = "acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205";

pub struct CardTemplate {
    pub face: Map<String, Value>,
    pub stats_key_order: Vec<String>,
}

pub struct Catalogs {
    /// card_id -> [unupgraded, upgraded]
    pub cards: HashMap<String, [CardTemplate; 2]>,
    /// item_id -> face object
    pub items: HashMap<String, Map<String, Value>>,
    /// item_id -> ordered stats key list
    pub item_stats_order: HashMap<String, Vec<String>>,
    /// public-events.json root
    pub events: Value,
    pub event_baselines: HashMap<String, Vec<(String, Value)>>,
    pub event_templates: HashMap<String, Vec<String>>,
    pub event_names: HashMap<String, String>,
    pub event_name_values: Vec<String>,
    pub event_relic_strings: HashMap<String, Vec<(String, Value)>>,
}

fn parse_nested_key_orders(raw_json: &str, section: &str, inner_key: Option<&str>) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    let needle = format!("\"{section}\":{{");
    let Some(pos) = raw_json.find(&needle) else {
        return out;
    };
    let b = raw_json.as_bytes();
    let len = b.len();
    let mut i = pos + needle.len();
    fn skip_ws(b: &[u8], mut i: usize) -> usize {
        while i < b.len() && b[i].is_ascii_whitespace() { i += 1; }
        i
    }
    fn read_str(b: &[u8], i: usize) -> Option<(String, usize)> {
        if i >= b.len() || b[i] != b'"' { return None; }
        let mut j = i + 1;
        let mut s = String::new();
        while j < b.len() {
            let c = b[j];
            if c == b'\\' && j + 1 < b.len() { s.push(b[j + 1] as char); j += 2; }
            else if c == b'"' { return Some((s, j + 1)); }
            else { s.push(c as char); j += 1; }
        }
        None
    }
    fn skip_val(b: &[u8], mut i: usize) -> usize {
        i = skip_ws(b, i);
        if i >= b.len() { return i; }
        match b[i] {
            b'"' => read_str(b, i).map_or(b.len(), |(_, n)| n),
            b'{' | b'[' => {
                let mut depth = 0i32;
                let mut in_str = false;
                while i < b.len() {
                    let c = b[i];
                    if in_str {
                        if c == b'\\' { i += 2; continue; }
                        if c == b'"' { in_str = false; }
                    } else {
                        match c {
                            b'"' => in_str = true,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => { depth -= 1; if depth == 0 { return i + 1; } }
                            _ => {}
                        }
                    }
                    i += 1;
                }
                b.len()
            }
            _ => {
                while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') { i += 1; }
                i
            }
        }
    }
    fn read_obj_keys(b: &[u8], mut i: usize) -> (Vec<String>, usize) {
        let mut keys = Vec::new();
        i = skip_ws(b, i);
        if i >= b.len() || b[i] != b'{' { return (keys, skip_val(b, i)); }
        i += 1;
        loop {
            i = skip_ws(b, i);
            if i >= b.len() || b[i] == b'}' { return (keys, (i + 1).min(b.len())); }
            let Some((k, next)) = read_str(b, i) else { return (keys, b.len()); };
            keys.push(k);
            i = skip_ws(b, next);
            if i < b.len() && b[i] == b':' { i += 1; }
            i = skip_val(b, i);
            i = skip_ws(b, i);
            if i < b.len() && b[i] == b',' { i += 1; }
        }
    }
    loop {
        i = skip_ws(b, i);
        if i >= len || b[i] == b'}' { break; }
        let Some((k, next)) = read_str(b, i) else { break; };
        i = skip_ws(b, next);
        if i < len && b[i] == b':' { i += 1; }
        i = skip_ws(b, i);
        if let Some(target_inner) = inner_key {
            let mut found = Vec::new();
            if i < len && b[i] == b'{' {
                i += 1;
                loop {
                    i = skip_ws(b, i);
                    if i >= len || b[i] == b'}' { i = (i + 1).min(len); break; }
                    let Some((fk, n2)) = read_str(b, i) else { i = len; break; };
                    i = skip_ws(b, n2);
                    if i < len && b[i] == b':' { i += 1; }
                    if fk == target_inner {
                        let (sk, n3) = read_obj_keys(b, i);
                        found = sk;
                        i = n3;
                    } else {
                        i = skip_val(b, i);
                    }
                    i = skip_ws(b, i);
                    if i < len && b[i] == b',' { i += 1; }
                }
            } else {
                i = skip_val(b, i);
            }
            out.insert(k, found);
        } else {
            let (sk, n2) = read_obj_keys(b, i);
            out.insert(k, sk);
            i = n2;
        }
        i = skip_ws(b, i);
        if i < len && b[i] == b',' { i += 1; }
    }
    out
}

/// Extract ordered JSON object keys at a specific depth by scanning raw JSON bytes
/// so `stats` key order matches Python's insertion order byte-for-byte.
fn parse_stats_orders(raw_cards_json: &str) -> HashMap<String, [Vec<String>; 2]> {
    let mut out = HashMap::new();
    // Simple targeted scanner: each card entry looks like `"CARD.X":[{...,"stats":{...},...},{...,"stats":{...},...}]`
    let bytes = raw_cards_json.as_bytes();
    let len = bytes.len();
    // Find `"cards":{`
    let Some(pos) = raw_cards_json.find("\"cards\":{") else {
        return out;
    };
    let mut i = pos + "\"cards\":{".len();

    fn skip_ws(b: &[u8], mut i: usize) -> usize {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    }
    fn read_str(b: &[u8], i: usize) -> Option<(String, usize)> {
        if i >= b.len() || b[i] != b'"' {
            return None;
        }
        let mut j = i + 1;
        let mut s = String::new();
        while j < b.len() {
            let c = b[j];
            if c == b'\\' && j + 1 < b.len() {
                s.push(b[j + 1] as char);
                j += 2;
            } else if c == b'"' {
                return Some((s, j + 1));
            } else {
                s.push(c as char);
                j += 1;
            }
        }
        None
    }
    fn skip_val(b: &[u8], mut i: usize) -> usize {
        i = skip_ws(b, i);
        if i >= b.len() {
            return i;
        }
        match b[i] {
            b'"' => read_str(b, i).map_or(b.len(), |(_, n)| n),
            b'{' | b'[' => {
                let mut depth = 0i32;
                let mut in_str = false;
                while i < b.len() {
                    let c = b[i];
                    if in_str {
                        if c == b'\\' {
                            i += 2;
                            continue;
                        } else if c == b'"' {
                            in_str = false;
                        }
                    } else {
                        match c {
                            b'"' => in_str = true,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth -= 1;
                                if depth == 0 {
                                    return i + 1;
                                }
                            }
                            _ => {}
                        }
                    }
                    i += 1;
                }
                b.len()
            }
            _ => {
                while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                    i += 1;
                }
                i
            }
        }
    }
    fn read_obj_keys(b: &[u8], mut i: usize) -> (Vec<String>, usize) {
        let mut keys = Vec::new();
        i = skip_ws(b, i);
        if i >= b.len() || b[i] != b'{' {
            return (keys, skip_val(b, i));
        }
        i += 1;
        loop {
            i = skip_ws(b, i);
            if i >= b.len() || b[i] == b'}' {
                return (keys, (i + 1).min(b.len()));
            }
            let Some((k, next)) = read_str(b, i) else {
                return (keys, b.len());
            };
            keys.push(k);
            i = skip_ws(b, next);
            if i < b.len() && b[i] == b':' {
                i += 1;
            }
            i = skip_val(b, i);
            i = skip_ws(b, i);
            if i < b.len() && b[i] == b',' {
                i += 1;
            }
        }
    }
    fn scan_card_form(b: &[u8], mut i: usize) -> (Vec<String>, usize) {
        let mut stats_keys = Vec::new();
        i = skip_ws(b, i);
        if i >= b.len() || b[i] != b'{' {
            return (stats_keys, skip_val(b, i));
        }
        i += 1;
        loop {
            i = skip_ws(b, i);
            if i >= b.len() || b[i] == b'}' {
                return (stats_keys, (i + 1).min(b.len()));
            }
            let Some((k, next)) = read_str(b, i) else {
                return (stats_keys, b.len());
            };
            i = skip_ws(b, next);
            if i < b.len() && b[i] == b':' {
                i += 1;
            }
            if k == "stats" {
                let (sk, n2) = read_obj_keys(b, i);
                stats_keys = sk;
                i = n2;
            } else {
                i = skip_val(b, i);
            }
            i = skip_ws(b, i);
            if i < b.len() && b[i] == b',' {
                i += 1;
            }
        }
    }

    loop {
        i = skip_ws(bytes, i);
        if i >= len || bytes[i] == b'}' {
            break;
        }
        let Some((cid, next)) = read_str(bytes, i) else {
            break;
        };
        i = skip_ws(bytes, next);
        if i < len && bytes[i] == b':' {
            i += 1;
        }
        i = skip_ws(bytes, i);
        if i < len && bytes[i] == b'[' {
            i += 1;
            let (s0, n0) = scan_card_form(bytes, i);
            i = skip_ws(bytes, n0);
            if i < len && bytes[i] == b',' {
                i += 1;
            }
            let (s1, n1) = scan_card_form(bytes, i);
            i = skip_ws(bytes, n1);
            if i < len && bytes[i] == b']' {
                i += 1;
            }
            out.insert(cid, [s0, s1]);
        } else {
            i = skip_val(bytes, i);
        }
        i = skip_ws(bytes, i);
        if i < len && bytes[i] == b',' {
            i += 1;
        }
    }
    out
}

pub fn catalogs() -> &'static Catalogs {
    static CATALOGS: OnceLock<Catalogs> = OnceLock::new();
    CATALOGS.get_or_init(|| {
        let raw_cards = include_str!(
            "../../../versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.public-cards.json"
        );
        let raw_items = include_str!(
            "../../../versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.public-items.json"
        );
        let raw_events = include_str!(
            "../../../versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.public-events.json"
        );
        let mut stats_orders = parse_stats_orders(raw_cards);
        let cards_val: Value = serde_json::from_str(raw_cards).expect("public-cards.json");
        let mut cards = HashMap::new();
        for (cid, forms) in cards_val["cards"].as_object().expect("cards map") {
            let arr = forms.as_array().expect("card forms");
            let [o0, o1] = stats_orders
                .remove(cid)
                .unwrap_or_else(|| [Vec::new(), Vec::new()]);
            let t0 = CardTemplate {
                face: arr[0].as_object().expect("form0").clone(),
                stats_key_order: o0,
            };
            let t1 = CardTemplate {
                face: arr.get(1).unwrap_or(&arr[0]).as_object().expect("form1").clone(),
                stats_key_order: o1,
            };
            cards.insert(cid.clone(), [t0, t1]);
        }

        let item_stats_order = parse_nested_key_orders(raw_items, "items", Some("stats"));
        let baseline_orders = parse_nested_key_orders(raw_events, "baselines", None);
        let relic_str_orders = parse_nested_key_orders(raw_events, "relic_strings", None);

        let items_val: Value = serde_json::from_str(raw_items).expect("public-items.json");
        let mut items = HashMap::new();
        for (iid, face) in items_val["items"].as_object().expect("items map") {
            items.insert(iid.clone(), face.as_object().expect("item obj").clone());
        }

        let events: Value = serde_json::from_str(raw_events).expect("public-events.json");
        let order_pairs = |obj: &Map<String, Value>, order: Option<&Vec<String>>| -> Vec<(String, Value)> {
            let mut out = Vec::with_capacity(obj.len());
            if let Some(ord) = order {
                for k in ord {
                    if let Some(v) = obj.get(k) {
                        out.push((k.clone(), v.clone()));
                    }
                }
            }
            for (k, v) in obj {
                if !out.iter().any(|(ek, _)| ek == k) {
                    out.push((k.clone(), v.clone()));
                }
            }
            out
        };
        let mut event_baselines = HashMap::new();
        if let Some(m) = events["baselines"].as_object() {
            for (k, v) in m {
                if let Some(obj) = v.as_object() {
                    event_baselines.insert(k.clone(), order_pairs(obj, baseline_orders.get(k)));
                }
            }
        }
        let mut event_templates = HashMap::new();
        if let Some(m) = events["templates"].as_object() {
            for (k, v) in m {
                if let Some(arr) = v.as_array() {
                    event_templates.insert(
                        k.clone(),
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect(),
                    );
                }
            }
        }
        let mut event_names = HashMap::new();
        let mut event_name_values = Vec::new();
        if let Some(m) = events["names"].as_object() {
            for (k, v) in m {
                if let Some(s) = v.as_str() {
                    event_names.insert(k.clone(), s.to_owned());
                    event_name_values.push(s.to_owned());
                }
            }
        }
        let mut event_relic_strings = HashMap::new();
        if let Some(m) = events["relic_strings"].as_object() {
            for (k, v) in m {
                if let Some(obj) = v.as_object() {
                    event_relic_strings.insert(k.clone(), order_pairs(obj, relic_str_orders.get(k)));
                }
            }
        }

        Catalogs {
            cards,
            items,
            item_stats_order,
            events,
            event_baselines,
            event_templates,
            event_names,
            event_name_values,
            event_relic_strings,
        }
    })
}
