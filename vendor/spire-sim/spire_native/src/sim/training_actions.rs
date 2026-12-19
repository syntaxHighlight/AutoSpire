use crate::sim::phase_entities::offered_face;
use crate::sim::public_cards::{selection_sort_key, CombatPilesSnapshot, DeckSnapshot};
use crate::sim::selection::selection_context;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub struct ActionIndex {
    pub hand: HashMap<usize, Value>,
    pub enemies: HashMap<usize, String>,
    pub potion_target: HashMap<i64, String>,
    pub groups: HashMap<(i64, i64), String>,
    pub map_points: HashMap<(i64, i64), String>,
    pub selection_by_option: HashMap<usize, String>,
    pub selection_by_deck: HashMap<usize, String>,
    pub selection_bank: Option<Vec<String>>,
    pub selection_cancelable: Option<bool>,
}

impl ActionIndex {
    pub fn from_projection(
        frame: &Value,
        inputs: &Value,
        deck_snapshot: Option<&DeckSnapshot>,
        combat_snapshot: Option<&CombatPilesSnapshot>,
    ) -> Result<Self, String> {
        let mut index = Self::default();
        let combat = frame.get("combat").filter(|v| !v.is_null());
        let deck_len = frame
            .get("deck")
            .and_then(|v| v.as_array())
            .map_or(0, Vec::len);

        if let Some(hand) = inputs.get("hand").and_then(|v| v.as_array()) {
            for row in hand {
                if let Some(pos) = row["position"].as_u64() {
                    index.hand.insert(pos as usize, row.clone());
                }
            }
        }
        if let Some(er) = inputs.get("enemy_refs").and_then(|v| v.as_array()) {
            for (i, r) in er.iter().enumerate() {
                if let Some(s) = r.as_str() {
                    index.enemies.insert(i, s.to_owned());
                }
            }
        }
        if let Some(pt) = inputs.get("potion_targets").and_then(|v| v.as_array()) {
            for item in pt {
                if let (Some(slot), Some(tt)) =
                    (item["slot"].as_i64(), item["target_type"].as_str())
                {
                    index.potion_target.insert(slot, tt.to_owned());
                }
            }
        }
        if let Some(c) = combat {
            if let Some(enemies) = c.get("enemies").and_then(|v| v.as_array()) {
                for (pos, enemy) in enemies.iter().enumerate() {
                    if let Some(r) = enemy.get("ref").and_then(|v| v.as_str()) {
                        index.enemies.insert(pos, r.to_owned());
                    }
                }
            }
            if let Some(pt) = c.get("potion_targets").and_then(|v| v.as_array()) {
                for item in pt {
                    if let (Some(slot), Some(tt)) =
                        (item["slot"].as_i64(), item["target_type"].as_str())
                    {
                        index.potion_target.insert(slot, tt.to_owned());
                    }
                }
            }
        }

        index.bind_remaining(
            frame,
            inputs.get("selection"),
            deck_len,
            deck_snapshot,
            combat_snapshot,
        )?;
        Ok(index)
    }

    fn bind_remaining(
        &mut self,
        frame: &Value,
        selection: Option<&Value>,
        deck_len: usize,
        deck_snapshot: Option<&DeckSnapshot>,
        combat_snapshot: Option<&CombatPilesSnapshot>,
    ) -> Result<(), String> {
        let index = self;
        if let Some(sel) = selection.filter(|v| !v.is_null()) {
            if let (Some(options), Some(cs)) = (
                sel.get("instances").and_then(|v| v.as_array()),
                combat_snapshot,
            ) {
                let faces: HashMap<&str, &Map<String, Value>> = cs
                    .entities
                    .iter()
                    .filter_map(|e| {
                        let m = e.as_object()?;
                        let r = m.get("ref")?.as_str()?;
                        Some((r, m))
                    })
                    .collect();
                let mut entries: Vec<(String, usize, Option<String>)> = Vec::new();
                let mut ok = true;
                for (i, option) in options.iter().enumerate() {
                    let uid = option["uid"].as_u64().unwrap_or(0);
                    let r = cs.uid_refs.get(&uid).cloned();
                    let sk = if let Some(ref rf) = r {
                        selection_sort_key(faces[rf.as_str()])
                    } else {
                        if option["source"].as_str() != Some("None") {
                            ok = false;
                            break;
                        }
                        let cid = option["id"].as_str().unwrap_or("");
                        let upg = option["upgraded"].as_bool().unwrap_or(false);
                        if options.iter().any(|o| {
                            o["id"].as_str() == Some(cid)
                                && o["upgraded"].as_bool().unwrap_or(false) != upg
                        }) {
                            let full = offered_face(option, "selection", String::new())?;
                            selection_sort_key(&full)
                        } else {
                            let mut synthetic = Map::new();
                            synthetic.insert("content_id".into(), json!(cid));
                            synthetic.insert("upgraded".into(), json!(upg));
                            selection_sort_key(&synthetic)
                        }
                    };
                    entries.push((sk, i, r));
                }
                if ok {
                    entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                    let mut next_ref = deck_len + cs.uid_refs.len();
                    let mut bank = Vec::with_capacity(entries.len());
                    for (_, i, r_opt) in entries {
                        let rf = match r_opt {
                            Some(s) => s,
                            None => {
                                let s = format!("card:{next_ref}");
                                next_ref += 1;
                                s
                            }
                        };
                        index.selection_by_option.insert(i, rf.clone());
                        bank.push(rf);
                    }
                    index.selection_bank = Some(bank);
                    index.selection_cancelable = sel["cancelable"].as_bool();
                }
            } else if let (Some(ordinals), Some(ds)) = (
                sel.get("deck_options").and_then(|v| v.as_array()),
                deck_snapshot,
            ) {
                let faces: HashMap<&str, &Map<String, Value>> = ds
                    .entities
                    .iter()
                    .filter_map(|e| {
                        let m = e.as_object()?;
                        let r = m.get("ref")?.as_str()?;
                        Some((r, m))
                    })
                    .collect();
                let mut chosen: Vec<(usize, String)> = Vec::with_capacity(ordinals.len());
                for (opt_idx, v) in ordinals.iter().enumerate() {
                    let ord = v.as_u64().ok_or("Invalid deck ordinal")? as usize;
                    let rf = ds
                        .deck_refs
                        .get(ord)
                        .ok_or("Deck ordinal out of range")?
                        .clone();
                    index.selection_by_option.insert(opt_idx, rf.clone());
                    index.selection_by_deck.insert(ord, rf.clone());
                    chosen.push((opt_idx, rf));
                }
                let mut bank_pairs: Vec<(String, usize, String)> = chosen
                    .into_iter()
                    .map(|(opt_idx, rf)| {
                        let sk = selection_sort_key(faces[rf.as_str()]);
                        (sk, opt_idx, rf)
                    })
                    .collect();
                // Python sort is stable on sort_key
                bank_pairs.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                index.selection_bank = Some(bank_pairs.into_iter().map(|(_, _, r)| r).collect());
                index.selection_cancelable = sel["cancelable"].as_bool();
            } else if let Some(offered) = sel.get("new_cards").and_then(|v| v.as_array()) {
                let mut keys: HashMap<&str, &Value> = HashMap::new();
                let mut fast_ok = true;
                for pair in offered {
                    let Some(arr) = pair.as_array() else {
                        fast_ok = false;
                        break;
                    };
                    let face = &arr[1];
                    let cid = face["id"].as_str().unwrap_or("");
                    if let Some(&existing) = keys.get(cid) {
                        if existing != face {
                            fast_ok = false;
                            break;
                        }
                    } else {
                        keys.insert(cid, face);
                    }
                }
                let mut ordered: Vec<(String, usize, usize)> = Vec::with_capacity(offered.len());
                for (pos, pair) in offered.iter().enumerate() {
                    let arr = pair.as_array().ok_or("Invalid new_cards entry")?;
                    let idx = arr[0].as_u64().ok_or("Invalid new_cards index")? as usize;
                    let sk = if fast_ok {
                        arr[1]["id"].as_str().unwrap_or("").to_owned()
                    } else {
                        let full = offered_face(&arr[1], "selection", String::new())?;
                        selection_sort_key(&full)
                    };
                    ordered.push((sk, pos, idx));
                }
                ordered.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                let mut bank = Vec::with_capacity(ordered.len());
                for (n, (_, _, i)) in ordered.into_iter().enumerate() {
                    let rf = format!("card:{}", deck_len + n);
                    index.selection_by_option.insert(i, rf.clone());
                    bank.push(rf);
                }
                index.selection_bank = Some(bank);
                index.selection_cancelable = sel["cancelable"].as_bool();
            } else if let Some(by_opt) = sel.get("by_option") {
                if let Some(arr) = by_opt.as_array() {
                    for (i, v) in arr.iter().enumerate() {
                        if let Some(s) = v.as_str() {
                            index.selection_by_option.insert(i, s.to_owned());
                        }
                    }
                } else if let Some(obj) = by_opt.as_object() {
                    for (k, v) in obj {
                        if let (Ok(i), Some(s)) = (k.parse::<usize>(), v.as_str()) {
                            index.selection_by_option.insert(i, s.to_owned());
                        }
                    }
                }
                if let Some(by_deck) = sel.get("by_deck").and_then(|v| v.as_object()) {
                    for (k, v) in by_deck {
                        if let (Ok(i), Some(s)) = (k.parse::<usize>(), v.as_str()) {
                            index.selection_by_deck.insert(i, s.to_owned());
                        }
                    }
                }
                if let Some(bank) = sel.get("bank").and_then(|v| v.as_array()) {
                    index.selection_bank = Some(
                        bank.iter()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect(),
                    );
                }
                index.selection_cancelable = sel["cancelable"].as_bool();
            }
        }

        if frame["phase"].as_str() == Some("rewards") && frame["combat"].is_null() {
            let mut next_card = deck_len;
            if let Some(legal) = frame.get("legal").and_then(|v| v.as_array()) {
                for a in legal {
                    if let Some(obj) = a.as_object() {
                        if let (Some(r), Some(c)) = (
                            obj.get("reward").and_then(|v| v.as_i64()),
                            obj.get("card").and_then(|v| v.as_i64()),
                        ) {
                            index.groups.insert((r, c), format!("card:{next_card}"));
                            next_card += 1;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub verb: String,
    pub slot: String,
    pub source: Option<String>,
    pub target: Option<String>,
    pub previews: Option<Vec<Value>>,
    pub hits: Option<Value>,
}

impl Candidate {
    // The diagnostic interface and forced-command evidence retain the full
    // action, including RandomEnemy's hit count moved out of the previews.
    pub fn diagnostic(&self) -> Value {
        let mut action = json!({
            "verb": self.verb,
            "decoder_slot_ref": self.slot,
            "source_refs": self.source.as_slice(),
            "target_refs": self.target.as_slice(),
            "effect_coverage": "opaque"
        });
        if let Some(previews) = &self.previews {
            action["public_previews"] = Value::Array(previews.clone());
        }
        if let Some(hits) = &self.hits {
            action["hits"] = hits.clone();
        }
        action
    }
}

fn candidate(
    verb: &str,
    slot: String,
    source: Option<String>,
    target: Option<String>,
) -> Candidate {
    Candidate {
        verb: verb.into(),
        slot,
        source,
        target,
        previews: None,
        hits: None,
    }
}

fn play(
    source: String,
    target: Option<String>,
    attack: bool,
    random: bool,
    previews: Option<&[Value]>,
) -> Result<Candidate, String> {
    let slot = format!("play:{source}:{}", target.as_deref().unwrap_or("none"));
    let mut row = candidate("PLAY_CARD", slot, Some(source), target);
    if attack {
        let original = previews.ok_or_else(|| {
            format!(
                "Missing live attack preview for {}",
                row.source.as_deref().unwrap()
            )
        })?;
        let mut selected = Vec::new();
        for preview in original {
            if let Some(tgt) = &row.target {
                if !preview["target_refs"]
                    .as_array()
                    .is_some_and(|a| a.len() == 1 && a[0] == *tgt)
                {
                    continue;
                }
            }
            let mut p = preview.clone();
            if random {
                if let Some(hits) = p
                    .as_object_mut()
                    .unwrap()
                    .remove("hits")
                    .filter(|v| !v.is_null())
                {
                    row.hits = Some(hits);
                }
            }
            selected.push(p);
        }
        row.previews = Some(selected);
    }
    Ok(row)
}

fn from_action(
    action: &Value,
    position: usize,
    frame: &Value,
    index: &ActionIndex,
    deck_len: usize,
) -> Result<Candidate, String> {
    let phase = frame["phase"].as_str().unwrap_or("");
    if action.as_str() == Some("sacrifice_card_reward") {
        let rf = "reward:alternative:SACRIFICE".to_owned();
        return Ok(candidate(
            "CHOOSE_REWARD_ALTERNATIVE",
            rf.clone(),
            Some(rf),
            None,
        ));
    }
    if action.as_str() == Some("take_relic") {
        let rf = "reward:relic".to_owned();
        return Ok(candidate("TAKE_REWARD", format!("take:{rf}"), Some(rf), None));
    }
    if phase == "card_reward" {
        if let Some(obj) = action.as_object() {
            if let Some(rc) = obj.get("reward_card") {
                if let Some(i) = rc.as_u64() {
                    let rf = format!("card:{}", deck_len + i as usize);
                    return Ok(candidate(
                        "TAKE_CARD_REWARD",
                        format!("take:{rf}"),
                        Some(rf),
                        None,
                    ));
                }
                let rf = "reward:alternative:Skip".to_owned();
                return Ok(candidate(
                    "CHOOSE_REWARD_ALTERNATIVE",
                    rf.clone(),
                    Some(rf),
                    None,
                ));
            }
        }
    }
    if let Some(s) = action.as_str() {
        if s == "buy_removal" {
            let rf = format!("shop:{position}");
            return Ok(candidate("BUY_ITEM", format!("buy:{rf}"), Some(rf), None));
        }
        let (verb, slot) = match s {
            "end_turn" => ("END_TURN", "end_turn"),
            "confirm" => ("FINISH_SELECTION", "stop"),
            "cancel" => ("CANCEL", "cancel"),
            "collect_treasure" => ("OPEN_CHEST", "open"),
            "leave_rewards" => ("LEAVE_REWARDS", "leave_rewards"),
            "leave_room" | "leave_shop" | "skip_relic" => ("LEAVE_ROOM", "leave"),
            _ => return Err(format!("Unmapped control {s:?}")),
        };
        return Ok(candidate(verb, slot.to_owned(), None, None));
    }
    let obj = action
        .as_object()
        .ok_or_else(|| format!("Unexpected action shape {action}"))?;
    if let Some(play_pos) = obj.get("play").and_then(|v| v.as_u64()) {
        let card = index
            .hand
            .get(&(play_pos as usize))
            .ok_or_else(|| format!("Missing hand card for {play_pos}"))?;
        let target = if let Some(t) = obj.get("target").and_then(|v| v.as_u64()) {
            Some(
                index
                    .enemies
                    .get(&(t as usize))
                    .ok_or_else(|| format!("Missing enemy ref for {t}"))?
                    .clone(),
            )
        } else {
            None
        };
        let source = card["ref"].as_str().ok_or("Missing card ref")?.to_owned();
        let attack = card["card_type"]
            .as_str()
            .ok_or_else(|| format!("Missing card type for {source}"))?
            == "Attack";
        let random = attack
            && card["target_type"]
                .as_str()
                .ok_or_else(|| format!("Missing target type for {source}"))?
                == "RandomEnemy";
        return play(
            source,
            target,
            attack,
            random,
            card["public_previews"].as_array().map(Vec::as_slice),
        );
    }
    if let Some(b) = obj.get("bundle").and_then(|v| v.as_i64()) {
        let rf = format!("bundle:{b}");
        return Ok(candidate("SELECT_BUNDLE", rf.clone(), Some(rf), None));
    }
    if let Some(div) = obj.get("divine").and_then(|v| v.as_array()) {
        let tool = div[0].as_str().unwrap_or("");
        if !matches!(tool, "Small" | "Big") {
            return Err(format!("Unknown divination tool {tool:?}"));
        }
        let x = div[1].as_i64().unwrap_or(0);
        let y = div[2].as_i64().unwrap_or(0);
        let source = format!("tool:{tool}");
        let target = format!("cell:{x}:{y}");
        return Ok(candidate(
            "DIVINE_CELL",
            format!("{tool}:{target}"),
            Some(source),
            Some(target),
        ));
    }
    if let Some(col) = obj.get("move").and_then(|v| v.as_i64()) {
        let target_row = obj
            .get("row")
            .and_then(|v| v.as_i64())
            .unwrap_or_else(|| frame["floor"].as_i64().unwrap_or(0));
        let rf = index
            .map_points
            .get(&(col, target_row))
            .cloned()
            .unwrap_or_else(|| format!("map:{col}:{target_row}"));
        return Ok(candidate(
            "MOVE_TO_NODE",
            format!("move:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("event") {
        let rf = format!("option:{position}");
        return Ok(candidate(
            "CHOOSE_EVENT_OPTION",
            format!("event:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("rest") {
        let rf = format!("rest:{position}");
        return Ok(candidate("CHOOSE_REST_OPTION", rf.clone(), Some(rf), None));
    }
    if let Some(slot) = obj.get("discard_potion").and_then(|v| v.as_i64()) {
        let rf = format!("potion:{slot}");
        return Ok(candidate(
            "DISCARD_POTION",
            format!("discard:{rf}"),
            Some(rf),
            None,
        ));
    }
    if let Some(swap) = obj.get("swap_potion") {
        if swap.is_null() {
            return Ok(candidate("LEAVE_REWARDS", "leave_rewards".into(), None, None));
        }
        if let Some(slot) = swap.as_i64() {
            let rf = format!("potion:{slot}");
            return Ok(candidate(
                "DISCARD_POTION",
                format!("discard:{rf}"),
                Some(rf),
                None,
            ));
        }
    }
    if let Some(slot) = obj.get("use_potion").and_then(|v| v.as_i64()) {
        let rf = format!("potion:{slot}");
        let mut target = None;
        if let Some(t) = obj.get("target").and_then(|v| v.as_u64()) {
            target = Some(
                index
                    .enemies
                    .get(&(t as usize))
                    .ok_or_else(|| format!("Missing potion target enemy ref for {t}"))?
                    .clone(),
            );
        } else if phase == "combat" {
            let mode = index
                .potion_target
                .get(&slot)
                .ok_or_else(|| format!("Missing potion target mode for {slot}"))?;
            if matches!(mode.as_str(), "Self" | "SelfOnly") {
                target = Some("player".to_owned());
            } else if !matches!(
                mode.as_str(),
                "AnyEnemy" | "AllEnemies" | "None" | "RandomEnemy"
            ) {
                return Err(format!("Unsupported combat potion target mode {mode:?}"));
            }
        }
        let dslot = format!("use:{rf}:{}", target.as_deref().unwrap_or("none"));
        return Ok(candidate("USE_POTION", dslot, Some(rf), target));
    }
    if let Some(group) = obj.get("reward").and_then(|v| v.as_i64()) {
        let mut rf = format!("reward:{group}");
        if let Some(alt) = obj.get("alternative").and_then(|v| v.as_str()) {
            rf.push_str(":alternative:");
            rf.push_str(alt);
            return Ok(candidate(
                "CHOOSE_REWARD_ALTERNATIVE",
                rf.clone(),
                Some(rf),
                None,
            ));
        }
        if let Some(c) = obj.get("card").and_then(|v| v.as_i64()) {
            let card = index
                .groups
                .get(&(group, c))
                .ok_or_else(|| format!("Missing reward card ref for ({group}, {c})"))?
                .clone();
            return Ok(candidate(
                "TAKE_CARD_REWARD",
                format!("take:{rf}:{card}"),
                Some(card),
                None,
            ));
        }
        return Ok(candidate(
            "TAKE_REWARD",
            format!("take:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("chest_relic") {
        let rf = format!("treasure:{position}");
        return Ok(candidate(
            "TAKE_TREASURE_RELIC",
            format!("take:{rf}"),
            Some(rf),
            None,
        ));
    }
    if obj.contains_key("item")
        || obj.contains_key("buy_card")
        || obj.contains_key("buy_potion")
        || obj.contains_key("buy_relic")
    {
        let rf = format!("shop:{position}");
        return Ok(candidate("BUY_ITEM", format!("buy:{rf}"), Some(rf), None));
    }
    let rf = if let Some(di) = obj.get("deck_index").and_then(|v| v.as_u64()) {
        index
            .selection_by_deck
            .get(&(di as usize))
            .ok_or_else(|| format!("Missing selected deck instance for {di}"))?
            .clone()
    } else {
        let opt = ["choose", "grant", "smith", "reward_card"]
            .into_iter()
            .find_map(|k| obj.get(k).and_then(|v| v.as_u64()))
            .ok_or_else(|| format!("Unmapped candidate {action}"))? as usize;
        index
            .selection_by_option
            .get(&opt)
            .ok_or_else(|| format!("Missing selection option ref for {opt}"))?
            .clone()
    };
    Ok(candidate("SELECT_ONE", rf.clone(), Some(rf), None))
}

pub struct DecisionSections {
    pub candidates: Vec<Value>,
    pub decoder_bank: Value,
    pub selection_context: Value,
}

pub fn decision_sections(
    frame: &Value,
    inputs: &Value,
    deck_snapshot: Option<&DeckSnapshot>,
    combat_snapshot: Option<&CombatPilesSnapshot>,
) -> Result<(DecisionSections, ActionIndex), String> {
    let index = ActionIndex::from_projection(frame, inputs, deck_snapshot, combat_snapshot)?;
    if frame["phase"].as_str() == Some("terminal") {
        return Ok((
            DecisionSections {
                candidates: Vec::new(),
                decoder_bank: Value::Null,
                selection_context: Value::Null,
            },
            index,
        ));
    }
    let legal = frame["legal"].as_array().ok_or("Missing legal actions")?;
    let mut rows = Vec::with_capacity(legal.len());
    let mut seen_slots = HashSet::new();
    for (i, a) in legal.iter().enumerate() {
        let mut row = from_action(
            a,
            i,
            frame,
            &index,
            frame["deck"].as_array().map_or(0, Vec::len),
        )?
        .diagnostic();
        let slot = row["decoder_slot_ref"].as_str().unwrap_or("").to_owned();
        if !seen_slots.insert(slot) {
            return Err("Ambiguous decoder slots".into());
        }
        row["candidate_ref"] = json!(format!("c{i}"));
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("Independent decision has no legal actions".into());
    }
    let bank = if frame["phase"].as_str() == Some("card_select") {
        let sb = index
            .selection_bank
            .as_ref()
            .ok_or("Missing complete independently ordered selection decoder bank")?;
        let cancelable = index.selection_cancelable.ok_or("Missing cancelability")?;
        let mut b: Vec<Value> = sb
            .iter()
            .map(|r| candidate("SELECT_ONE", r.clone(), Some(r.clone()), None).diagnostic())
            .collect();
        b.push(candidate("FINISH_SELECTION", "stop".into(), None, None).diagnostic());
        if cancelable {
            b.push(candidate("CANCEL", "cancel".into(), None, None).diagnostic());
        }
        let mut bank_slots: HashSet<String> = b
            .iter()
            .filter_map(|c| c.get("decoder_slot_ref").and_then(|v| v.as_str()).map(str::to_owned))
            .collect();
        for row in &rows {
            if let Some(slot) = row.get("decoder_slot_ref").and_then(|v| v.as_str()) {
                if bank_slots.insert(slot.to_owned()) {
                    let mut entry = row.clone();
                    if let Some(obj) = entry.as_object_mut() {
                        obj.remove("candidate_ref");
                    }
                    b.push(entry);
                }
            }
        }
        Value::Array(b)
    } else {
        Value::Null
    };
    let sel_ctx = selection_context(frame, &index, inputs)?;
    Ok((
        DecisionSections {
            candidates: rows,
            decoder_bank: bank,
            selection_context: sel_ctx,
        },
        index,
    ))
}

pub(crate) fn training_candidates(
    decision: &spire_campaign::training::Decision,
    deck: &DeckSnapshot,
    piles: &CombatPilesSnapshot,
) -> Result<(Vec<Candidate>, Value, ActionIndex), String> {
    use spire_campaign::training::Legal;
    use sts2_core::cards::{CardType, TargetType};

    let mut index = ActionIndex::default();
    let bindings = &decision.bindings;
    let deck_len = deck.deck_refs.len();
    index.bind_remaining(
        &decision.room_facts,
        bindings.selection.as_ref(),
        deck_len,
        Some(deck),
        Some(piles),
    )?;
    let mut rows = Vec::with_capacity(decision.legal.len());
    let enemy = |i: usize| {
        bindings
            .enemy_refs
            .get(i)
            .cloned()
            .ok_or_else(|| format!("Missing enemy ref for {i}"))
    };
    for (position, action) in decision.legal.iter().enumerate() {
        let row = match *action {
            Legal::Play(i, target) => {
                let card = bindings
                    .hand
                    .get(i)
                    .ok_or_else(|| format!("Missing hand card for {i}"))?;
                play(
                    card.reference.clone(),
                    target.map(enemy).transpose()?,
                    card.card_type == CardType::Attack,
                    card.target_type == TargetType::Random,
                    // The ordered hand leads the pile snapshot. It owns the
                    // previews moved from the corresponding hand bindings.
                    piles.entities[i]["public_previews"]
                        .as_array()
                        .map(Vec::as_slice),
                )?
            }
            Legal::EndTurn => candidate("END_TURN", "end_turn".into(), None, None),
            Legal::Potion(slot, target) => {
                let source = format!("potion:{slot}");
                let mut destination = target.map(enemy).transpose()?;
                if destination.is_none() && decision.phase == "combat" {
                    let mode = bindings
                        .potion_targets
                        .iter()
                        .find(|(s, _)| usize::from(*s) == slot)
                        .ok_or_else(|| format!("Missing potion target mode for {slot}"))?
                        .1;
                    if mode == "Self" {
                        destination = Some("player".into());
                    }
                }
                candidate(
                    "USE_POTION",
                    format!("use:{source}:{}", destination.as_deref().unwrap_or("none")),
                    Some(source),
                    destination,
                )
            }
            Legal::Discard(slot) => {
                let source = format!("potion:{slot}");
                candidate(
                    "DISCARD_POTION",
                    format!("discard:{source}"),
                    Some(source),
                    None,
                )
            }
            Legal::Travel(col, floor) => {
                let source = format!("map:{col}:{floor}");
                candidate("MOVE_TO_NODE", format!("move:{source}"), Some(source), None)
            }
            Legal::Select(i) | Legal::Deck(i) => {
                let source = if matches!(action, Legal::Select(_)) {
                    index.selection_by_option.get(&i)
                } else {
                    index.selection_by_deck.get(&i)
                }
                .ok_or_else(|| format!("Missing selection reference for {action:?}"))?;
                candidate("SELECT_ONE", source.clone(), Some(source.clone()), None)
            }
            Legal::Confirm => candidate("FINISH_SELECTION", "stop".into(), None, None),
            Legal::Room => from_action(
                &decision.room_facts["legal"][position],
                position,
                &decision.room_facts,
                &index,
                deck_len,
            )?,
        };
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("Independent decision has no legal actions".into());
    }
    if rows.len() == 1 {
        return Ok((rows, Value::Null, index));
    }
    let mut slots = ahash::AHashSet::with_capacity(rows.len());
    if !rows.iter().all(|row| slots.insert(&row.slot)) {
        return Err("Ambiguous decoder slots".into());
    }
    let selection = if decision.phase == "card_select" {
        crate::sim::selection::context(
            &index,
            bindings
                .selection
                .as_ref()
                .ok_or("Missing buffered selector or its decoder bank")?,
            rows.iter().any(|row| row.verb == "FINISH_SELECTION"),
            rows.iter().any(|row| row.verb == "CANCEL"),
        )?
    } else {
        Value::Null
    };
    Ok((rows, selection, index))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::rollout_state::controller_for;

    #[test]
    fn from_action_maps_swap_potion_take_relic_and_sacrifice_in_card_select() {
        let index = ActionIndex::default();
        let rewards_frame = json!({"phase": "rewards", "deck": []});
        let decline = from_action(&json!({"swap_potion": null}), 0, &rewards_frame, &index, 0).unwrap();
        assert_eq!(decline.verb, "LEAVE_REWARDS");
        let swap = from_action(&json!({"swap_potion": 2}), 1, &rewards_frame, &index, 0).unwrap();
        assert_eq!(swap.verb, "DISCARD_POTION");
        assert_eq!(swap.source.as_deref(), Some("potion:2"));

        let cr_frame = json!({"phase": "card_reward", "deck": []});
        let tr = from_action(&json!("take_relic"), 0, &cr_frame, &index, 0).unwrap();
        assert_eq!(tr.verb, "TAKE_REWARD");
        assert_eq!(tr.source.as_deref(), Some("reward:relic"));

        let cs_frame = json!({"phase": "card_select", "deck": []});
        let sac = from_action(&json!("sacrifice_card_reward"), 0, &cs_frame, &index, 0).unwrap();
        assert_eq!(sac.verb, "CHOOSE_REWARD_ALTERNATIVE");
        assert_eq!(sac.source.as_deref(), Some("reward:alternative:SACRIFICE"));
    }

    #[test]
    fn treasure_controller_yields_on_usable_potion_or_multiple_relics() {
        let single_with_discard = vec![
            json!({"verb": "TAKE_TREASURE_RELIC", "candidate_ref": "c0"}),
            json!({"verb": "DISCARD_POTION", "candidate_ref": "c1"}),
        ];
        assert_eq!(controller_for("treasure", &single_with_discard), Some("treasure_controller"));

        let with_use_potion = vec![
            json!({"verb": "TAKE_TREASURE_RELIC", "candidate_ref": "c0"}),
            json!({"verb": "USE_POTION", "candidate_ref": "c1"}),
        ];
        assert_eq!(controller_for("treasure", &with_use_potion), None);

        let multi_relic = vec![
            json!({"verb": "TAKE_TREASURE_RELIC", "candidate_ref": "c0"}),
            json!({"verb": "TAKE_TREASURE_RELIC", "candidate_ref": "c1"}),
        ];
        assert_eq!(controller_for("treasure", &multi_relic), None);
    }
}
