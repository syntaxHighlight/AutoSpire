use crate::enc::vocab::EncAssets;
use serde_json::{json, Map, Value};

pub const APPLY_TAG: &str = "operation.apply_power";
pub const PLAY_TAG: &str = "trigger.on_use_or_play";

pub fn is_model_entity(kind: &str) -> bool {
    matches!(
        kind,
        "card"
            | "enemy"
            | "monster"
            | "summon"
            | "event"
            | "potion"
            | "power"
            | "relic"
            | "orb"
            | "enchantment"
            | "affliction"
            | "shop_item"
            | "reward"
    )
}

pub fn visible_id<'a>(entity: &'a Map<String, Value>, field: &str) -> Option<&'a str> {
    let value = entity.get(field)?.as_str()?;
    if entity.get("known").and_then(|v| v.as_bool()) == Some(false)
        || entity.get("revealed").and_then(|v| v.as_bool()) == Some(false)
        || entity.get("applicable").and_then(|v| v.as_bool()) == Some(false)
    {
        return None;
    }
    if entity
        .get("known_masks")
        .and_then(|m| m.get(field))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return None;
    }
    if entity
        .get("applicable_masks")
        .and_then(|m| m.get(field))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return None;
    }
    Some(value)
}

pub fn add_labels(assets: &EncAssets, entity: &mut Map<String, Value>) {
    let mut kind = entity
        .get("entity_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if kind == "entity_component" {
        kind = entity
            .get("component_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
    }
    if !is_model_entity(kind) {
        return;
    }
    let keys: &[&str] = if kind == "card" {
        &["content_id", "enchantment", "affliction"]
    } else {
        &["content_id"]
    };
    let mut to_insert: Vec<(String, Value)> = Vec::new();
    for &key in keys {
        if let Some(vid) = visible_id(entity, key) {
            if let Some(tags) = assets.mech_models.get(vid).filter(|t| !t.is_empty()) {
                let field = if key == "content_id" {
                    "mechanism".to_owned()
                } else {
                    format!("{key}.mechanism")
                };
                to_insert.push((field, json!(tags)));
            }
        }
    }
    for (k, v) in to_insert {
        entity.insert(k, v);
    }
}

pub fn apply_power_node(
    assets: &EncAssets,
    content: &str,
    values: &std::collections::HashMap<String, Value>,
) -> Option<Value> {
    let binding = assets.mech_applications.get(content)?;
    let amount = if let Some(var) = &binding.variable {
        let raw = values.get(&var.to_lowercase());
        match raw {
            Some(Value::Number(n)) => {
                if binding.integer {
                    json!(n.as_f64().unwrap_or(0.0) as i64)
                } else {
                    Value::Number(n.clone())
                }
            }
            _ => Value::Null,
        }
    } else {
        binding.amount.clone().unwrap_or(Value::Null)
    };
    Some(json!({
        "op": "APPLY_POWER",
        "mode": "apply",
        "timing": "resolution",
        "target_type": "Self",
        "content_id": binding.power,
        "amount": amount,
        "mechanism": [APPLY_TAG, PLAY_TAG]
    }))
}

pub fn clause_label(node: &mut Map<String, Value>, accepted: &[String]) {
    let op = node.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let mode = node.get("mode").and_then(|v| v.as_str()).unwrap_or("");
    let tag: Option<String> = if mode == "apply" {
        Some(match op {
            "DRAW" => "operation.draw_cards".to_owned(),
            "BLOCK" => "operation.gain_block".to_owned(),
            "DAMAGE" => "operation.deal_damage".to_owned(),
            "DISCARD" => "operation.move_cards".to_owned(),
            "SHOOT_ARROW" => "operation.shoot_arrow".to_owned(),
            "DISLODGE_ARROW" => "operation.dislodge_arrow".to_owned(),
            _ => format!("operation.{}", op.to_lowercase()),
        })
    } else if mode == "trigger" {
        match op {
            "DRAW" => Some("trigger.card_drawn".to_owned()),
            "BLOCK" => Some("trigger.block".to_owned()),
            "DAMAGE" => Some("trigger.hp_or_damage".to_owned()),
            "DISCARD" => Some("trigger.card_moved_or_created".to_owned()),
            "SHOOT_ARROW" => Some("trigger.shoot_arrow".to_owned()),
            "DISLODGE_ARROW" => Some("trigger.dislodge_arrow".to_owned()),
            _ => None,
        }
    } else if mode == "prohibit" && op == "DRAW" {
        Some("operation.prevent_draw".to_owned())
    } else if mode == "prohibit"
        && op == "DISCARD"
        && node.get("quantity").and_then(|v| v.as_str()) == Some("hand")
        && node.get("timing").and_then(|v| v.as_str()) == Some("turn_end")
    {
        Some("operation.retain_hand".to_owned())
    } else {
        None
    };
    if let Some(t) = tag {
        if accepted.iter().any(|a| a == &t) {
            node.insert("mechanism".into(), json!(t));
        }
    }
}

pub fn card_family_matches(entities: &[Map<String, Value>]) -> Vec<(usize, usize)> {
    let mut sources: Vec<(usize, &str)> = Vec::new();
    for (i, e) in entities.iter().enumerate() {
        let et = e.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        if !is_model_entity(et) {
            continue;
        }
        if let Some(cid) = visible_id(e, "content_id") {
            if matches!(
                cid,
                "RELIC.STRIKE_DUMMY" | "POWER.FASTEN_POWER" | "CARD.FASTEN" | "RELIC.GHOST_SEED"
            ) {
                sources.push((i, cid));
            }
        }
    }
    if sources.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (j, card) in entities.iter().enumerate() {
        if card.get("entity_type").and_then(|v| v.as_str()) != Some("card") {
            continue;
        }
        if visible_id(card, "content_id").is_none() {
            continue;
        }
        let Some(fams) = card
            .get("card_family")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
        else {
            continue;
        };
        let rarity = card.get("rarity").and_then(|v| v.as_str());
        for &(i, content) in &sources {
            if content == "RELIC.GHOST_SEED" && rarity != Some("Basic") {
                continue;
            }
            let matched = match content {
                "RELIC.STRIKE_DUMMY" => fams.iter().any(|t| t.as_str() == Some("Strike")),
                "POWER.FASTEN_POWER" | "CARD.FASTEN" => {
                    fams.iter().any(|t| t.as_str() == Some("Defend"))
                }
                "RELIC.GHOST_SEED" => fams
                    .iter()
                    .any(|t| matches!(t.as_str(), Some("Strike" | "Defend"))),
                _ => false,
            };
            if matched {
                out.push((i, j));
            }
        }
    }
    out
}
