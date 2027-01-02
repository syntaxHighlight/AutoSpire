pub mod campaign;
pub(crate) mod consequence;
pub mod engine;
pub mod map_dp;
pub mod phase_entities;
pub mod public_cards;
pub mod public_items;
pub mod public_memory;
pub mod selection;
pub mod training_actions;
pub mod typed;

use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

pub const GAME: &str = "370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d";
pub const ADAPTER: &str = "acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205";
pub(crate) const MAX_HAND_SIZE: usize = 10;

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
    pub event_baselines: HashMap<String, Vec<(String, Value)>>,
    pub event_templates: HashMap<String, Vec<String>>,
    pub event_names: HashMap<String, String>,
    pub event_name_values: Vec<String>,
    pub event_relic_strings: HashMap<String, Vec<(String, Value)>>,
}

#[derive(serde::Deserialize)]
struct CatalogKeyOrders {
    card_stats: HashMap<String, [Vec<String>; 2]>,
    item_stats: HashMap<String, Vec<String>>,
    event_baselines: HashMap<String, Vec<String>>,
    event_relic_strings: HashMap<String, Vec<String>>,
}

pub fn catalogs() -> &'static Catalogs {
    static CATALOGS: OnceLock<Catalogs> = OnceLock::new();
    CATALOGS.get_or_init(|| {
        let raw_cards = include_str!(
            "../../../versions/370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.public-cards.json"
        );
        let raw_items = include_str!(
            "../../../versions/370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.public-items.json"
        );
        let raw_events = include_str!(
            "../../../versions/370a9fc5e3067839d4007b17d976cdb27a4f6ae9f9aa6714471c1ca5db77f76d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.public-events.json"
        );
        let mut orders: CatalogKeyOrders = serde_json::from_str(include_str!(
            "../../../versions/catalog-key-orders.json"
        ))
        .expect("catalog-key-orders.json");
        let cards_val: Value = serde_json::from_str(raw_cards).expect("public-cards.json");
        let mut cards = HashMap::new();
        for (cid, forms) in cards_val["cards"].as_object().expect("cards map") {
            let arr = forms.as_array().expect("card forms");
            let [o0, o1] = orders
                .card_stats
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

        let item_stats_order = orders.item_stats;
        let baseline_orders = orders.event_baselines;
        let relic_str_orders = orders.event_relic_strings;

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
            event_baselines,
            event_templates,
            event_names,
            event_name_values,
            event_relic_strings,
        }
    })
}
