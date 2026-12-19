use crate::enc::rules;
use crate::enc::vocab::EncAssets;
use serde_json::{json, Map, Value};

pub fn is_entity_field(k: &str) -> bool {
    matches!(
        k,
        "entity_type"
            | "content_id"
            | "zone"
            | "character"
            | "phase"
            | "act"
            | "floor"
            | "hp"
            | "max_hp"
            | "block"
            | "gold"
            | "energy"
            | "max_energy"
            | "stars"
            | "turn"
            | "round"
            | "lost_hp_this_turn"
            | "cost"
            | "base_cost"
            | "star_cost"
            | "base_star_cost"
            | "x_cost"
            | "upgraded"
            | "upgrade_level"
            | "card_type"
            | "rarity"
            | "enchantment"
            | "affliction"
            | "stacks"
            | "count"
            | "capacity"
            | "slot"
            | "position"
            | "min_position"
            | "max_position"
            | "draw_order"
            | "unlimited_travel"
            | "marker_source"
            | "heal"
            | "intent_history"
            | "history_from_start"
            | "intent_origin_slot"
            | "stun_sources"
            | "replaced_intent"
            | "page_key"
            | "travel_cost"
            | "hit_scope"
            | "facing"
            | "growth_scope"
            | "enchantment_status"
            | "replay_count"
            | "remaining_replays"
            | "reduce_only"
            | "known"
            | "applicable"
            | "exhausted"
            | "used"
            | "remaining"
            | "charges"
            | "target_type"
            | "intent"
            | "damage"
            | "hits"
            | "total_damage"
            | "current"
            | "visited"
            | "selectable"
            | "complete"
            | "revealed"
            | "operation"
            | "destination"
            | "scope"
            | "effect_coverage"
            | "quantity"
            | "max_slots"
            | "order_known"
            | "valid_until"
            | "event_type"
            | "stage"
            | "mode"
            | "min_total"
            | "max_total"
            | "selected_count"
            | "remaining_required"
            | "remaining_steps"
            | "can_finish"
            | "can_skip"
            | "can_cancel"
            | "order_matters"
            | "repetition_allowed"
            | "x"
            | "y"
            | "col"
            | "row"
            | "price"
            | "sold_out"
            | "enchantment_amount"
            | "affliction_amount"
            | "visibility"
            | "remaining_uses"
            | "step_index"
            | "elapsed_turns"
            | "trigger_period"
            | "remaining_turns"
            | "incoming_damage"
            | "nominal_block_margin"
            | "energy_margin"
            | "gold_margin"
            | "stars_margin"
            | "enabled"
            | "current_star_cost"
            | "source"
            | "amount"
            | "rider_effect"
            | "retain"
            | "stars_x"
            | "exhaust_on_next_play"
            | "counter"
            | "free_travel"
            | "ascension"
            | "encounter"
            | "hp_display"
            | "quest_marker"
            | "needs_attack"
            | "needs_skill"
            | "needs_power"
            | "cards_played_this_turn"
            | "attacks_played_this_turn"
            | "skills_played_this_turn"
            | "powers_played_this_turn"
            | "cards_finished_this_turn"
            | "cards_drawn_this_turn"
            | "cards_discarded_this_turn"
            | "cards_exhausted_this_turn"
            | "energy_spent_this_turn"
            | "orbs_channeled_this_combat"
            | "melody_wah_this_turn"
            | "melody_cho_this_turn"
            | "melody_ki_this_turn"
            | "available_arrows"
            | "arrow_capacity"
            | "play_series_this_turn"
            | "attacks_finished_this_turn"
            | "skills_finished_this_turn"
            | "shivs_finished_this_turn"
            | "manual_plays_finished_this_turn"
            | "extra_draws_this_turn"
            | "stars_gained_this_turn"
            | "osty_attacks_this_turn"
            | "doom_applications_this_turn"
            | "cards_finished_this_combat"
            | "ethereal_cards_finished_this_combat"
            | "status_cards_drawn_this_turn"
            | "cards_bound_this_turn"
            | "card_block_gains_this_turn"
            | "lightning_channeled_this_combat"
            | "cards_generated_this_combat"
            | "cards_drawn_this_combat"
            | "cards_exhausted_this_combat"
            | "hp_loss_events_this_combat"
            | "unblocked_hits_last_player_turn"
            | "unblocked_hits_this_turn"
            | "player_turn_number"
            | "instance_plays_this_turn"
            | "instance_plays_last_player_turn"
            | "hits_from_player_this_turn"
            | "hits_from_allies_this_turn"
            | "flashes_this_combat"
            | "flashes_this_round"
            | "counter_visible"
            | "relic_status"
            | "is_melted"
            | "probability"
            | "names"
            | "melodies"
            | "card_family"
            | "displayed_block"
            | "turn_end_in_hand"
            | "enchantment_block"
            | "resolving_post_play"
            | "remaining_auto_plays"
    )
}

pub fn is_container(k: &str) -> bool {
    matches!(
        k,
        "stats"
            | "keywords"
            | "modifiers"
            | "powers"
            | "intents"
            | "public_previews"
            | "public_costs"
            | "known_masks"
            | "applicable_masks"
            | "after_upgrade"
            | "saved_card"
            | "fields"
            | "properties"
            | "numeric"
    )
}

pub fn is_reference_field(k: &str) -> bool {
    matches!(
        k,
        "ref"
            | "source_ref"
            | "owner_ref"
            | "source_refs"
            | "target_refs"
            | "option_refs"
            | "selected_refs"
    )
}

pub fn is_stat_field(k: &str) -> bool {
    matches!(
        k,
        "damage"
            | "block"
            | "draw"
            | "cards"
            | "energy"
            | "stars"
            | "hp"
            | "maxhp"
            | "heal"
            | "strength"
            | "dexterity"
            | "vulnerable"
            | "weak"
            | "frail"
            | "poison"
            | "exhaust"
            | "discard"
            | "summon"
            | "repeat"
            | "times"
            | "amount"
            | "count"
            | "turns"
            | "cost"
            | "max_select"
            | "min_select"
            | "passive"
            | "evoke"
            | "hploss"
            | "strengthpower"
            | "dexteritypower"
            | "weakpower"
            | "vulnerablepower"
            | "calculationbase"
            | "sappingweak"
            | "sappingvulnerable"
            | "violencehits"
            | "chokingdamage"
            | "energizedenergy"
            | "wisdomcards"
            | "expertisestrength"
            | "expertisedexterity"
            | "curiousreduction"
    )
}

fn is_binding_role(k: &str) -> bool {
    matches!(
        k,
        "actor"
            | "recipient"
            | "subject"
            | "source"
            | "target"
            | "owner"
            | "destination"
            | "option"
            | "payer"
            | "beneficiary"
            | "card"
            | "potion"
            | "relic"
            | "enemy"
            | "player"
            | "self"
            | "other"
    )
}

fn is_program_allowed(k: &str) -> bool {
    is_binding_role(k)
        || matches!(
            k,
            "kind"
                | "op"
                | "args"
                | "bindings"
                | "role"
                | "timing"
                | "reason"
                | "children"
                | "steps"
                | "body"
                | "condition"
                | "then"
                | "else"
                | "cases"
                | "repeat"
                | "probability"
                | "count"
                | "amount"
                | "value"
                | "known"
                | "applicable"
                | "unit"
                | "content_id"
                | "object_kind"
                | "field"
                | "read_at"
                | "domain"
                | "distribution"
                | "alternatives"
                | "weights"
                | "min"
                | "max"
                | "ordered"
                | "order_matters"
                | "replacement"
                | "options"
                | "choice"
                | "trigger"
                | "duration"
                | "left"
                | "right"
                | "operand"
                | "cost"
                | "consequence"
                | "selector"
                | "scope"
                | "name"
                | "entity"
                | "ref"
                | "program"
                | "on_use_program"
                | "definition_id"
                | "acquisition_method"
                | "bind"
                | "board"
                | "bound_roles"
                | "cancelable"
                | "cause"
                | "center"
                | "clip_to_board"
                | "collection"
                | "completion"
                | "completion_rules"
                | "context"
                | "context_ref"
                | "continuation"
                | "controller"
                | "coverage"
                | "damage_flags"
                | "decision_kind"
                | "definition_ref"
                | "delta"
                | "enchantment"
                | "evaluate_at"
                | "event"
                | "filters"
                | "generator"
                | "groups"
                | "identity"
                | "insufficient_rule"
                | "iteration"
                | "limit"
                | "mode"
                | "operation"
                | "per_event"
                | "predicate"
                | "prospective_effect"
                | "public_generator_rule"
                | "public_preview"
                | "public_rule"
                | "radius"
                | "rarity"
                | "requested_count"
                | "resource"
                | "result_identity"
                | "reveal_at"
                | "reveal_semantics_ref"
                | "selected_member"
                | "selected_refs"
                | "selection_effect_ref"
                | "shape"
                | "stacks"
                | "target_type"
                | "times"
                | "usage"
                | "uses_cost"
                | "refs"
        )
}

fn clean_program(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut result = Map::new();
            for (k, v) in map {
                if is_program_allowed(k) {
                    result.insert(k.clone(), clean_program(v));
                }
            }
            if result.get("known").and_then(|v| v.as_bool()) == Some(false) {
                result.retain(|k, _| matches!(k.as_str(), "kind" | "known" | "applicable" | "unit"));
            }
            Value::Object(result)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(clean_program).collect()),
        _ => value.clone(),
    }
}

fn public_value(item: &Value) -> Value {
    match item {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if is_entity_field(k) || matches!(k.as_str(), "value" | "unit") {
                    out.insert(k.clone(), public_value(v));
                }
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(public_value).collect()),
        _ => item.clone(),
    }
}

fn mask_hidden_health(entity: &mut Map<String, Value>) {
    if entity.get("content_id").and_then(|v| v.as_str()) == Some("MONSTER.WATERFALL_GIANT")
        && entity.get("hp_display").and_then(|v| v.as_str()).is_none_or(str::is_empty)
        && entity.get("max_hp").and_then(|v| v.as_i64()) == Some(999_999_999)
    {
        entity.insert("hp_display".into(), json!("InfiniteWithoutNumbers"));
    }
    if entity.get("hp_display").and_then(|v| v.as_str()) == Some("InfiniteWithoutNumbers") {
        entity.insert("hp".into(), Value::Null);
        entity.insert("max_hp".into(), Value::Null);
    }
}

fn is_public_shape(k: &str) -> bool {
    matches!(
        k,
        "ref"
            | "entity_type"
            | "zone"
            | "x"
            | "y"
            | "row"
            | "col"
            | "position"
            | "count"
            | "capacity"
            | "known"
            | "applicable"
            | "revealed"
    )
}

fn is_prev_intent_shape(k: &str) -> bool {
    is_public_shape(k)
        || matches!(
            k,
            "owner_ref"
                | "intent_origin_slot"
                | "stun_sources"
                | "replaced_intent"
                | "intent_history"
                | "history_from_start"
        )
}

pub fn clean_entity(
    assets: &EncAssets,
    value: &Map<String, Value>,
    action: bool,
    alpha: bool,
) -> Map<String, Value> {
    let mut result = Map::new();
    for (key, item) in value {
        let allowed = if action {
            is_entity_field(key)
                || is_container(key)
                || is_reference_field(key)
                || matches!(
                    key.as_str(),
                    "verb" | "decoder_slot_ref" | "candidate_ref" | "semantic_program" | "program"
                )
        } else {
            is_entity_field(key)
                || is_container(key)
                || is_reference_field(key)
                || matches!(key.as_str(), "semantic_program" | "program" | "cards")
        };
        if !allowed {
            continue;
        }
        if matches!(key.as_str(), "semantic_program" | "program") {
            result.insert(key.clone(), clean_program(item));
        } else if key == "cards" {
            if let Some(arr) = item.as_array() {
                result.insert(
                    key.clone(),
                    Value::Array(
                        arr.iter()
                            .filter_map(|x| x.as_object())
                            .map(|m| Value::Object(clean_entity(assets, m, false, alpha)))
                            .collect(),
                    ),
                );
            }
        } else if key == "stats" {
            if let Some(smap) = item.as_object() {
                let cid = value.get("content_id").and_then(|v| v.as_str());
                let extra_beating = alpha && cid == Some("RELIC.BEATING_REMNANT");
                let mut stats = Map::new();
                for (sk, sv) in smap {
                    let norm = sk.to_lowercase().replace('_', "");
                    if cid.is_some_and(|c| rules::has_variable(assets, c, sk.as_str()))
                        || is_stat_field(&norm)
                        || (extra_beating && sk == "MaxHpLoss")
                    {
                        stats.insert(sk.clone(), public_value(sv));
                    }
                }
                if !stats.is_empty() {
                    result.insert(key.clone(), Value::Object(stats));
                }
            }
        } else if key == "after_upgrade" {
            if let Some(sub) = item.as_object() {
                let mut merged = sub.clone();
                let had_cid = sub.contains_key("content_id");
                if !had_cid {
                    if let Some(cid) = value.get("content_id") {
                        merged.insert("content_id".into(), cid.clone());
                    }
                }
                let mut preview = clean_entity(assets, &merged, false, alpha);
                if !had_cid {
                    preview.remove("content_id");
                }
                result.insert(key.clone(), Value::Object(preview));
            }
        } else if is_container(key) {
            match item {
                Value::Object(sub) => {
                    let is_mask = matches!(key.as_str(), "known_masks" | "applicable_masks");
                    let mut out = Map::new();
                    for (sk, sv) in sub {
                        if is_entity_field(sk)
                            || is_binding_role(sk)
                            || is_stat_field(&sk.to_lowercase())
                            || (is_mask && sk == "stats")
                        {
                            out.insert(sk.clone(), public_value(sv));
                        }
                    }
                    result.insert(key.clone(), Value::Object(out));
                }
                Value::Array(arr) => {
                    result.insert(
                        key.clone(),
                        Value::Array(
                            arr.iter()
                                .map(|x| {
                                    if let Some(m) = x.as_object() {
                                        Value::Object(clean_entity(assets, m, false, alpha))
                                    } else {
                                        x.clone()
                                    }
                                })
                                .collect(),
                        ),
                    );
                }
                _ => {
                    result.insert(key.clone(), public_value(item));
                }
            }
        } else {
            result.insert(key.clone(), public_value(item));
        }
    }

    let etype = result
        .get("entity_type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    if etype == "enemy" || etype == "summon" {
        mask_hidden_health(&mut result);
    }
    if matches!(
        result.get("zone").and_then(|v| v.as_str()),
        Some("draw_pile" | "discard_pile" | "exhaust_pile")
    ) {
        result.remove("position");
        result.remove("slot");
        result.remove("row");
        result.remove("col");
    }
    if result.get("revealed").and_then(|v| v.as_bool()) == Some(false)
        || result.get("known").and_then(|v| v.as_bool()) == Some(false)
    {
        if etype == "previous_intent" {
            result.retain(|k, _| is_prev_intent_shape(k));
        } else {
            result.retain(|k, _| is_public_shape(k));
        }
    }
    result
}

pub struct CleanPublic {
    pub phase: String,
    pub entities: Vec<Map<String, Value>>,
    pub memory: Vec<Map<String, Value>>,
    pub relations: Vec<(String, String, String)>,
    pub selection_context: Option<Map<String, Value>>,
    pub event_context: Option<Map<String, Value>>,
    pub decoder_bank: Option<Vec<Map<String, Value>>>,
}

pub fn clean_public(assets: &EncAssets, public: &Value, alpha: bool) -> CleanPublic {
    let phase = public["phase"]
        .as_str()
        .unwrap_or("unknown")
        .to_owned();
    let entities = public["entities"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_object())
                .map(|m| clean_entity(assets, m, false, alpha))
                .collect()
        })
        .unwrap_or_default();
    let memory = public["memory"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_object())
                .map(|m| clean_entity(assets, m, false, alpha))
                .collect()
        })
        .unwrap_or_default();
    let relations = public["relations"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    let s = v["source"].as_str()?.to_owned();
                    let t = v["target"].as_str()?.to_owned();
                    let r = v["role"].as_str()?.to_owned();
                    Some((s, t, r))
                })
                .collect()
        })
        .unwrap_or_default();
    let selection_context = public
        .get("selection_context")
        .and_then(|v| v.as_object())
        .filter(|m| !m.is_empty())
        .map(|m| clean_entity(assets, m, false, alpha));
    let event_context = public
        .get("event_context")
        .and_then(|v| v.as_object())
        .filter(|m| !m.is_empty())
        .map(|m| clean_entity(assets, m, false, alpha));
    let decoder_bank = public
        .get("decoder_bank")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_object())
                .map(|m| clean_entity(assets, m, true, alpha))
                .collect()
        });
    CleanPublic {
        phase,
        entities,
        memory,
        relations,
        selection_context,
        event_context,
        decoder_bank,
    }
}
