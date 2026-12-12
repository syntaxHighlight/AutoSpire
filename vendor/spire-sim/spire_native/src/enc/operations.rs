use crate::enc::fields::fields_of;
use crate::enc::mechanisms;
use crate::enc::programs::Effect;
use crate::enc::rules::RuleToken;
use crate::enc::vocab::EncAssets;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

#[derive(Clone, Debug)]
struct MatchInfo {
    op: &'static str,
    verb_idx: usize,      // word index relative to slice start
    verb_word: String,
    match_end: usize,     // word count consumed by match
    negative: bool,
    amount: Option<(usize, String)>, // (word_idx, token)
    rest: Option<String>,
    recipient: Option<String>,
}

fn strip_subject(w: &[&str]) -> usize {
    if w.len() >= 2 {
        match (w[0], w[1]) {
            ("the", "enemy") | ("all", "players") | ("another", "player")
            | ("other", "players") | ("the", "target") => return 2,
            _ => {}
        }
    }
    if !w.is_empty() && matches!(w[0], "you" | "he" | "it" | "osty") {
        return 1;
    }
    0
}

fn strip_negation(w: &[&str]) -> (usize, bool) {
    if w.len() >= 3 && w[0] == "can" && w[1] == "no" && w[2] == "longer" {
        return (3, true);
    }
    if w.len() >= 2 {
        match (w[0], w[1]) {
            ("may", "not") | ("no", "longer") | ("do", "not") => return (2, true),
            _ => {}
        }
    }
    if !w.is_empty() && matches!(w[0], "cannot" | "can't") {
        return (1, true);
    }
    (0, false)
}

fn is_amount(s: &str) -> bool {
    matches!(s, "@" | "a" | "an" | "one")
}

fn match_card_object(w: &[&str], base: usize) -> Option<(usize, Option<(usize, String)>, Option<String>)> {
    if w.is_empty() {
        return None;
    }
    // Option 1: (?P<amount>@|an?|one|this) (?:additional |ethereal |non attack )?(?:cards?|skills?|attacks?|status)
    if matches!(w[0], "@" | "a" | "an" | "one" | "this") {
        let mut j = 1;
        if j + 1 < w.len() && w[j] == "non" && w[j + 1] == "attack" {
            j += 2;
        } else if j < w.len() && matches!(w[j], "additional" | "ethereal") {
            j += 1;
        }
        if j < w.len()
            && matches!(
                w[j],
                "card" | "cards" | "skill" | "skills" | "attack" | "attacks" | "status"
            )
        {
            return Some((j + 1, Some((base, w[0].to_owned())), None));
        }
    }
    // Option 2: (?P<rest>your hand|any number of cards|that many(?: cards)?|all cards|cards until|additional cards|any more cards)
    if w.len() >= 4 && w[0] == "any" && w[1] == "number" && w[2] == "of" && w[3] == "cards" {
        return Some((4, None, Some("any number of cards".into())));
    }
    if w.len() >= 3 && w[0] == "that" && w[1] == "many" && w[2] == "cards" {
        return Some((3, None, Some("that many cards".into())));
    }
    if w.len() >= 3 && w[0] == "any" && w[1] == "more" && w[2] == "cards" {
        return Some((3, None, Some("any more cards".into())));
    }
    if w.len() >= 2 {
        match (w[0], w[1]) {
            ("your", "hand") => return Some((2, None, Some("your hand".into()))),
            ("that", "many") => return Some((2, None, Some("that many".into()))),
            ("all", "cards") => return Some((2, None, Some("all cards".into()))),
            ("cards", "until") => return Some((2, None, Some("cards until".into()))),
            ("additional", "cards") => return Some((2, None, Some("additional cards".into()))),
            _ => {}
        }
    }
    None
}

fn match_damage_object(w: &[&str], base: usize) -> Option<(usize, Option<(usize, String)>)> {
    let mut j = 0;
    let mut amt = None;
    if j < w.len() && is_amount(w[j]) {
        amt = Some((base + j, w[j].to_owned()));
        j += 1;
    }
    if j < w.len() && w[j] == "unblocked" {
        j += 1;
    }
    if j < w.len() && w[j] == "attack" {
        j += 1;
    }
    if j < w.len() && w[j] == "damage" {
        Some((j + 1, amt))
    } else {
        None
    }
}

fn match_phrase_list(
    w: &[&str],
    is_predicate: bool,
    version: i32,
    accepted: &[String],
) -> Option<MatchInfo> {
    let sub = strip_subject(w);
    let (neg_len, neg) = strip_negation(&w[sub..]);
    let vpos = sub + neg_len;

    // 1. _PHRASES
    if vpos < w.len() {
        let vw = w[vpos];
        let after = &w[vpos + 1..];
        let abase = vpos + 1;
        if matches!(vw, "draw" | "draws") {
            if let Some((len, amt, rest)) = match_card_object(after, abase) {
                return Some(MatchInfo {
                    op: "DRAW",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + len,
                    negative: neg,
                    amount: amt,
                    rest,
                    recipient: None,
                });
            }
        }
        if matches!(vw, "discard" | "discards") {
            if let Some((len, amt, rest)) = match_card_object(after, abase) {
                return Some(MatchInfo {
                    op: "DISCARD",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + len,
                    negative: neg,
                    amount: amt,
                    rest,
                    recipient: None,
                });
            }
        }
        if matches!(vw, "deal" | "deals") {
            if let Some((len, amt)) = match_damage_object(after, abase) {
                return Some(MatchInfo {
                    op: "DAMAGE",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + len,
                    negative: neg,
                    amount: amt,
                    rest: None,
                    recipient: None,
                });
            }
        }
        if matches!(vw, "gain" | "gains") {
            // (?:another )?(?:amount )?block
            let mut j = 0;
            if j < after.len() && after[j] == "another" {
                j += 1;
            }
            let mut amt = None;
            if j < after.len() && is_amount(after[j]) {
                amt = Some((abase + j, after[j].to_owned()));
                j += 1;
            }
            if j < after.len() && after[j] == "block" {
                return Some(MatchInfo {
                    op: "BLOCK",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + j + 1,
                    negative: neg,
                    amount: amt,
                    rest: None,
                    recipient: None,
                });
            }
            // half that much block
            if after.len() >= 4
                && after[0] == "half"
                && after[1] == "that"
                && after[2] == "much"
                && after[3] == "block"
            {
                return Some(MatchInfo {
                    op: "BLOCK",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + 4,
                    negative: neg,
                    amount: None,
                    rest: Some("half that much".into()),
                    recipient: None,
                });
            }
        }
        if matches!(vw, "give" | "gives")
            && after.len() >= 3
            && after[0] == "another"
            && after[1] == "player"
        {
            let mut j = 2;
            let mut amt = None;
            if j < after.len() && is_amount(after[j]) {
                amt = Some((abase + j, after[j].to_owned()));
                j += 1;
            }
            if j < after.len() && after[j] == "block" {
                return Some(MatchInfo {
                    op: "BLOCK",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + j + 1,
                    negative: neg,
                    amount: amt,
                    rest: None,
                    recipient: None,
                });
            }
        }
        if matches!(vw, "shoot" | "shoots")
            && after.len() >= 2
            && is_amount(after[0])
            && matches!(after[1], "arrow" | "arrows")
        {
            return Some(MatchInfo {
                op: "SHOOT_ARROW",
                verb_idx: vpos,
                verb_word: vw.to_owned(),
                match_end: abase + 2,
                negative: neg,
                amount: Some((abase, after[0].to_owned())),
                rest: None,
                recipient: None,
            });
        }
        if matches!(vw, "dislodge" | "dislodges") {
            if after.len() >= 2
                && is_amount(after[0])
                && matches!(after[1], "arrow" | "arrows")
            {
                return Some(MatchInfo {
                    op: "DISLODGE_ARROW",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase + 2,
                    negative: neg,
                    amount: Some((abase, after[0].to_owned())),
                    rest: None,
                    recipient: None,
                });
            } else {
                return Some(MatchInfo {
                    op: "DISLODGE_ARROW",
                    verb_idx: vpos,
                    verb_word: vw.to_owned(),
                    match_end: abase,
                    negative: neg,
                    amount: None,
                    rest: None,
                    recipient: None,
                });
            }
        }
    }

    // 2. Extra predicates if is_predicate
    if is_predicate {
        // _CARD_EVENT + (drawn|draw|discarded|discard)
        if w.len() >= 3 && is_amount(w[0]) && matches!(w[1], "card" | "cards") {
            let mut j = 2;
            if j < w.len() && matches!(w[j], "is" | "are" | "you") {
                j += 1;
            }
            if j < w.len() && matches!(w[j], "drawn" | "draw") {
                return Some(MatchInfo {
                    op: "DRAW",
                    verb_idx: j,
                    verb_word: w[j].to_owned(),
                    match_end: j + 1,
                    negative: false,
                    amount: Some((0, w[0].to_owned())),
                    rest: None,
                    recipient: None,
                });
            }
            if j < w.len() && matches!(w[j], "discarded" | "discard") {
                return Some(MatchInfo {
                    op: "DISCARD",
                    verb_idx: j,
                    verb_word: w[j].to_owned(),
                    match_end: j + 1,
                    negative: false,
                    amount: Some((0, w[0].to_owned())),
                    rest: None,
                    recipient: None,
                });
            }
        }
        // (an attack|attacks|their attacks) deals? _DAMAGE_OBJECT
        let atk_prefix = if w.len() >= 2 && w[0] == "an" && w[1] == "attack" {
            Some(2)
        } else if w.len() >= 2 && w[0] == "their" && w[1] == "attacks" {
            Some(2)
        } else if !w.is_empty() && w[0] == "attacks" {
            Some(1)
        } else {
            None
        };
        if let Some(ap) = atk_prefix {
            if ap < w.len() && matches!(w[ap], "deal" | "deals") {
                if let Some((len, amt)) = match_damage_object(&w[ap + 1..], ap + 1) {
                    return Some(MatchInfo {
                        op: "DAMAGE",
                        verb_idx: ap,
                        verb_word: w[ap].to_owned(),
                        match_end: ap + 1 + len,
                        negative: false,
                        amount: amt,
                        rest: None,
                        recipient: None,
                    });
                }
            }
        }
        // SHOOT_ARROW predicate: optional "an? arrows?"
        if vpos < w.len() && matches!(w[vpos], "shoot" | "shoots") {
            let after = &w[vpos + 1..];
            let end = if after.len() >= 2
                && matches!(after[0], "a" | "an")
                && matches!(after[1], "arrow" | "arrows")
            {
                vpos + 3
            } else {
                vpos + 1
            };
            return Some(MatchInfo {
                op: "SHOOT_ARROW",
                verb_idx: vpos,
                verb_word: w[vpos].to_owned(),
                match_end: end,
                negative: neg,
                amount: None,
                rest: None,
                recipient: None,
            });
        }
    }

    // 3. _PARAPHRASES (version >= 2)
    if version >= 2 {
        // (you|they)? take _DAMAGE_OBJECT
        let (rec, tpos) = if !w.is_empty() && matches!(w[0], "you" | "they") {
            (Some(w[0].to_owned()), 1)
        } else {
            (None, 0)
        };
        if tpos < w.len() && w[tpos] == "take" {
            if let Some((len, amt)) = match_damage_object(&w[tpos + 1..], tpos + 1) {
                return Some(MatchInfo {
                    op: "DAMAGE",
                    verb_idx: tpos,
                    verb_word: "take".into(),
                    match_end: tpos + 1 + len,
                    negative: false,
                    amount: amt,
                    rest: None,
                    recipient: rec,
                });
            }
        }
        if !is_predicate {
            // double your block$
            if w == ["double", "your", "block"] {
                return Some(MatchInfo {
                    op: "BLOCK",
                    verb_idx: 0,
                    verb_word: "double".into(),
                    match_end: 3,
                    negative: false,
                    amount: None,
                    rest: None,
                    recipient: None,
                });
            }
            // retain your hand (?= this turn|for (the next )?@ turns?|on the first turn of combat)$
            if w.len() >= 3 && w[0] == "retain" && w[1] == "your" && w[2] == "hand" {
                let tail = &w[3..];
                let ok = tail == ["this", "turn"]
                    || tail == ["on", "the", "first", "turn", "of", "combat"]
                    || (tail.len() == 3
                        && tail[0] == "for"
                        && tail[1] == "@"
                        && matches!(tail[2], "turn" | "turns"))
                    || (tail.len() == 5
                        && tail[0] == "for"
                        && tail[1] == "the"
                        && tail[2] == "next"
                        && tail[3] == "@"
                        && matches!(tail[4], "turn" | "turns"));
                if ok {
                    return Some(MatchInfo {
                        op: "DISCARD",
                        verb_idx: 0,
                        verb_word: "retain".into(),
                        match_end: 3,
                        negative: false,
                        amount: None,
                        rest: None,
                        recipient: None,
                    });
                }
            }
        }
    }

    // 4. _RESOURCE_PHRASES (only when !is_predicate and accepted is non-empty)
    if !is_predicate && !accepted.is_empty() {
        let rpos = usize::from(!w.is_empty() && w[0] == "you");
        if rpos + 2 < w.len() && is_amount(w[rpos + 1]) {
            let vw = w[rpos];
            let unit1 = w[rpos + 2];
            let unit2 = w.get(rpos + 3).copied();
            let resources: &[(&str, &str, &[&str])] = &[
                ("GAIN_ENERGY", "gain", &["energy"]),
                ("LOSE_ENERGY", "lose", &["energy"]),
                ("GAIN_STARS", "gain", &["star"]),
                ("LOSE_STARS", "lose", &["star"]),
                ("HEAL_HP", "heal", &["hp"]),
                ("LOSE_HP", "lose", &["hp"]),
                ("GAIN_MAX_HP", "gain", &["max", "hp"]),
                ("LOSE_MAX_HP", "lose", &["max", "hp"]),
                ("GAIN_GOLD", "gain", &["gold"]),
                ("LOSE_GOLD", "lose", &["gold"]),
            ];
            for &(op, verb, unit) in resources {
                let tag = format!("operation.{}", op.to_lowercase());
                if !accepted.iter().any(|a| a == &tag) {
                    continue;
                }
                if vw != verb {
                    continue;
                }
                let matched = if unit.len() == 1 {
                    unit1 == unit[0]
                } else {
                    unit1 == unit[0] && unit2 == Some(unit[1])
                };
                if matched {
                    return Some(MatchInfo {
                        op,
                        verb_idx: rpos,
                        verb_word: vw.to_owned(),
                        match_end: rpos + 2 + unit.len(),
                        negative: false,
                        amount: Some((rpos + 1, w[rpos + 1].to_owned())),
                        rest: None,
                        recipient: None,
                    });
                }
            }
        }
    }
    None
}

fn guard_kind(text: &str) -> Option<(&'static str, Option<&'static str>)> {
    if text.starts_with("if ") || text.starts_with("unless ") || text == "otherwise" {
        return Some(("effect_condition", None));
    }
    match text {
        "next turn" => return Some(("effect_trigger", Some("next_turn"))),
        "at the start of your next turn" => return Some(("effect_trigger", Some("next_turn_start"))),
        "at the start of your turn" => return Some(("effect_trigger", Some("turn_start"))),
        "at the end of your turn" => return Some(("effect_trigger", Some("turn_end"))),
        "this turn" => return Some(("effect_trigger", Some("this_turn"))),
        _ => {}
    }
    if text.starts_with("whenever ")
        || text.starts_with("when ")
        || text.starts_with("after ")
        || text.starts_with("the first time ")
        || text.starts_with("every ")
        || text.starts_with("for every ")
    {
        return Some(("effect_trigger", Some("event")));
    }
    if text.starts_with("at the start of ") || text.starts_with("at the end of ") {
        return Some(("effect_trigger", Some("scheduled")));
    }
    None
}

type Guard = (usize, usize, &'static str, Option<&'static str>);

fn trailing_guard(words: &[&str], start: usize, end: usize) -> (usize, Vec<Guard>) {
    for i in (start + 1)..end {
        if !matches!(
            words[i],
            "if" | "unless" | "when" | "whenever" | "after" | "at" | "next" | "this"
        ) {
            continue;
        }
        let text = words[i..end].join(" ");
        if text == "this turn"
            && !words[start..i]
                .iter()
                .any(|&w| matches!(w, "cannot" | "not" | "can't" | "longer"))
        {
            continue;
        }
        if let Some((role, time)) = guard_kind(&text) {
            return (i, vec![(i, end, role, time)]);
        }
    }
    (end, Vec::new())
}

fn quantity_name(rest: &str) -> Option<&'static str> {
    match rest {
        "your hand" => Some("hand"),
        "any number of cards" => Some("chosen"),
        "that many" | "that many cards" => Some("previous_count"),
        "all cards" => Some("all_matching"),
        "cards until" => Some("until"),
        "half that much" => Some("half_previous"),
        _ => None,
    }
}

struct DescCtx<'a> {
    assets: &'a EncAssets,
    effect: &'a mut Effect,
    tokens: &'a [RuleToken],
    words: Vec<String>,
    offset: usize,
    version: i32,
    accepted: &'a [String],
}

impl<'a> DescCtx<'a> {
    fn number_val(&self, idx: usize) -> Value {
        match &self.tokens[idx] {
            RuleToken::Number(v, is_f) => {
                if *is_f {
                    json!(*v)
                } else {
                    json!(*v as i64)
                }
            }
            RuleToken::Variable(_, v) if v.is_number() => v.clone(),
            _ => Value::Null,
        }
    }

    fn attach(&mut self, anchor: usize, mut node: Map<String, Value>, guards: &[Guard]) {
        if guards.iter().any(|g| g.2 == "effect_condition") {
            node.insert("conditional".into(), json!(true));
        }
        let mode = node.get("mode").and_then(|v| v.as_str()).unwrap_or("");
        if !matches!(mode, "condition" | "trigger") && !node.contains_key("timing") {
            let timing = guards
                .iter()
                .rev()
                .find_map(|g| g.3)
                .unwrap_or("resolution");
            node.insert("timing".into(), json!(timing));
        }
        if !self.accepted.is_empty() {
            mechanisms::clause_label(&mut node, self.accepted);
        }
        self.effect.nodes[anchor].extend(fields_of(self.assets, &Value::Object(node)));
        for &(left, right, role, _) in guards {
            for i in left..right {
                self.effect
                    .edges
                    .push((anchor, self.offset + i, role.to_owned()));
            }
        }
    }

    fn emit(
        &mut self,
        start: usize,
        end: usize,
        guards: &[Guard],
        mode: &str,
        previous_damage: Option<usize>,
    ) -> Option<usize> {
        let wrefs: Vec<&str> = self.words[start..end].iter().map(String::as_str).collect();
        let is_pred = matches!(mode, "trigger" | "condition");
        let m = match_phrase_list(&wrefs, is_pred, self.version, self.accepted);
        let Some(m) = m else {
            if let Some(prev) = previous_damage {
                if wrefs == ["hits", "twice"]
                    || wrefs == ["hits", "@", "time"]
                    || wrefs == ["hits", "@", "times"]
                {
                    let hits = if wrefs == ["hits", "twice"] {
                        json!(2)
                    } else {
                        self.number_val(start + 1)
                    };
                    let mut fields = Map::new();
                    fields.insert("op".into(), json!("DAMAGE"));
                    fields.insert("mode".into(), json!("modify_hits"));
                    fields.insert("hits".into(), hits);
                    self.attach(self.offset + start, fields, guards);
                    self.effect
                        .edges
                        .push((prev, self.offset + start, "effect_modifier".into()));
                }
            }
            return None;
        };

        let verb = start + m.verb_idx;
        let mut node = Map::new();
        node.insert("op".into(), json!(m.op));
        node.insert("mode".into(), json!(mode));
        if m.negative {
            if mode == "apply" {
                node.insert("mode".into(), json!("prohibit"));
            } else {
                node.insert("negated".into(), json!(true));
            }
        }
        if let Some((aidx, ref atok)) = m.amount {
            if atok == "@" {
                node.insert("amount".into(), self.number_val(start + aidx));
            } else {
                node.insert("amount".into(), json!(1));
            }
        }
        if let Some(ref rest) = m.rest {
            if let Some(q) = quantity_name(rest) {
                node.insert("quantity".into(), json!(q));
            }
        }
        let tail_slice = &wrefs[m.match_end..];
        let tail = tail_slice.join(" ");
        if tail.contains("for each ") {
            node.insert("quantity".into(), json!("per"));
        } else if tail.starts_with("equal to ") {
            node.insert("quantity".into(), json!("equal_to"));
        }
        if tail.ends_with("for @ turn") || tail.ends_with("for @ turns") {
            node.insert("duration".into(), self.number_val(end - 2));
        }

        let mut guards_owned: Vec<Guard> = guards.to_vec();
        if self.version >= 2 {
            if m.verb_word == "take" {
                if m.recipient.as_deref() == Some("they") {
                    let has_to_enemy = guards_owned.iter().any(|&(l, r, _, _)| {
                        r >= l + 3
                            && self.words[r - 3] == "to"
                            && self.words[r - 2] == "an"
                            && self.words[r - 1] == "enemy"
                    });
                    if !has_to_enemy {
                        return None;
                    }
                    node.insert("target_type".into(), json!("TriggerTarget"));
                } else {
                    node.insert("target_type".into(), json!("Self"));
                }
            }
            if m.verb_word == "double"
                || (m.op == "BLOCK" && tail == "equal to your current block")
            {
                node.insert("quantity".into(), json!("current_block"));
                if m.verb_word == "double"
                    || guards_owned.iter().any(|g| g.3 == Some("next_turn"))
                {
                    node.insert("quantity_timing".into(), json!("resolution"));
                }
            }
            if m.verb_word == "retain" {
                if tail == "on the first turn of combat" {
                    guards_owned.push((start + 3, end, "effect_condition", None));
                }
                node.insert("mode".into(), json!("prohibit"));
                node.insert("quantity".into(), json!("hand"));
                node.insert("timing".into(), json!("turn_end"));
                let dur = if tail.starts_with("for ") {
                    self.number_val(end - 2)
                } else {
                    json!(1)
                };
                node.insert("duration".into(), dur);
            }
        }

        if m.op == "DAMAGE" {
            if tail.contains("to all enemies") {
                node.insert("target_type".into(), json!("AllEnemies"));
            } else if tail.contains("to a random enemy") {
                node.insert("target_type".into(), json!("RandomEnemy"));
            }
            if tail_slice.contains(&"twice") {
                node.insert("hits".into(), json!(2));
            } else if tail.ends_with("@ time") || tail.ends_with("@ times") {
                node.insert("hits".into(), self.number_val(end - 2));
            } else if tail.ends_with("x times") {
                node.insert("hits".into(), json!("X"));
            }
        }

        let is_apply_dmg = m.op == "DAMAGE"
            && node.get("mode").and_then(|v| v.as_str()) == Some("apply");
        let anchor = self.offset + verb;
        self.attach(anchor, node, &guards_owned);
        let tail_start = start + m.match_end;
        let role = if m.rest.as_deref() == Some("cards until") {
            "effect_until"
        } else {
            "effect_modifier"
        };
        for i in tail_start..end {
            self.effect
                .edges
                .push((anchor, self.offset + i, role.to_owned()));
        }
        if role == "effect_until" {
            self.emit(tail_start, end, &[], "condition", None);
        }
        if is_apply_dmg {
            Some(anchor)
        } else {
            None
        }
    }

    fn predicate(&mut self, start: usize, end: usize, role: &str) {
        let prefixes: &[&[&str]] = &[
            &["the", "first", "time"],
            &["for", "every"],
            &["every"],
            &["whenever"],
            &["when"],
            &["after"],
            &["if"],
            &["unless"],
        ];
        for &p in prefixes {
            if start + p.len() <= end
                && self.words[start..start + p.len()]
                    .iter()
                    .zip(p.iter())
                    .all(|(a, b)| a == b)
            {
                let m = if role == "effect_condition" {
                    "condition"
                } else {
                    "trigger"
                };
                self.emit(start + p.len(), end, &[], m, None);
                break;
            }
        }
    }

    fn sentence(
        &mut self,
        mut start: usize,
        end: usize,
        previous_damage: Option<usize>,
    ) -> Option<usize> {
        let mut guards: Vec<Guard> = Vec::new();
        while let Some(rel) = self.words[start..end].iter().position(|w| w == ",") {
            let comma = start + rel;
            let prefix = self.words[start..comma].join(" ");
            let Some((role, time)) = guard_kind(&prefix) else {
                break;
            };
            self.predicate(start, comma, role);
            guards.push((start, comma, role, time));
            start = comma + 1;
        }

        let mut damage = None;
        while start < end {
            if matches!(self.words[start].as_str(), "then" | "and") {
                start += 1;
                continue;
            }
            if start + 4 <= end
                && self.words[start] == "shoot"
                && self.words[start + 1] == "an"
                && self.words[start + 2] == "arrow"
                && self.words[start + 3] == "to"
            {
                self.emit(start, start + 3, &guards, "apply", previous_damage);
                guards.push((start, start + 3, "effect_condition", None));
                start += 4;
                continue;
            }
            let stop = (start..end)
                .find(|&i| matches!(self.words[i].as_str(), "," | "and"))
                .unwrap_or(end);
            if stop < end
                && self.words[stop] == ","
                && self.words.get(stop + 1).map(String::as_str) != Some("then")
                && self.words.get(stop + 1).map(String::as_str) != Some("and")
            {
                let wrefs: Vec<&str> = self.words[start..stop].iter().map(String::as_str).collect();
                if match_phrase_list(&wrefs, false, self.version, self.accepted).is_none() {
                    return damage;
                }
            }
            let wrefs_all: Vec<&str> = self.words.iter().map(String::as_str).collect();
            let (suffix, trailing) = trailing_guard(&wrefs_all, start, stop);
            for &(left, right, role, _) in &trailing {
                self.predicate(left, right, role);
            }
            let mut combined = guards.clone();
            combined.extend(trailing);
            if let Some(anchor) = self.emit(start, suffix, &combined, "apply", previous_damage) {
                damage = Some(anchor);
            }
            start = stop + 1;
        }
        damage
    }
}

pub fn annotate(
    assets: &EncAssets,
    effect: &mut Effect,
    tokens: &[RuleToken],
    offset: usize,
    version: i32,
    accepted: &[String],
) {
    let words: Vec<String> = tokens
        .iter()
        .map(|t| match t {
            RuleToken::Word(w) => w.clone(),
            RuleToken::Variable(_, Value::String(_)) => "~".to_owned(),
            _ => "@".to_owned(),
        })
        .collect();
    let n = words.len();
    let mut ctx = DescCtx {
        assets,
        effect,
        tokens,
        words,
        offset,
        version,
        accepted,
    };
    let mut start = 0usize;
    let mut previous_damage = None;
    for i in 0..=n {
        if i == n || ctx.words[i] == "." {
            if start < i {
                previous_damage = ctx.sentence(start, i, previous_damage);
            }
            start = i + 1;
        }
    }
}

fn displayed_amount(tokens: &[RuleToken]) -> Value {
    let Some(first) = tokens.first() else {
        return Value::Null;
    };
    match first {
        RuleToken::Word(w) => {
            if matches!(w.as_str(), "a" | "an" | "one" | "the") {
                json!(1)
            } else {
                Value::Null
            }
        }
        RuleToken::Number(v, is_f) => {
            if *is_f {
                json!(*v)
            } else {
                json!(*v as i64)
            }
        }
        RuleToken::Variable(_, v) if v.is_number() => v.clone(),
        _ => Value::Null,
    }
}

fn tok_key(t: &RuleToken) -> (u8, String) {
    match t {
        RuleToken::Word(w) => (0, w.clone()),
        RuleToken::Number(v, is_f) => (
            1,
            if *is_f {
                format!("{v}")
            } else {
                format!("{}", *v as i64)
            },
        ),
        RuleToken::Variable(n, _) => (2, n.clone()),
    }
}

fn event_step(
    assets: &EncAssets,
    tokens: &[RuleToken],
    after_fight: bool,
) -> Option<(usize, Map<String, Value>)> {
    let words: Vec<&str> = tokens
        .iter()
        .map(|t| match t {
            RuleToken::Word(w) => w.as_str(),
            _ => "@",
        })
        .collect();
    let mut verb = words[0];
    let mut anchor = 0usize;
    let choose = verb == "choose";
    if choose {
        if let Some(pos) = words.iter().position(|&w| w == "to") {
            anchor = pos + 1;
            if anchor >= words.len() {
                return None;
            }
            verb = words[anchor];
        }
    }
    let count_at = if choose { 1 } else { anchor + 1 };
    let mut amount = displayed_amount(&tokens[count_at.min(tokens.len())..]);
    let mut named: Option<String> = tokens.iter().find_map(|t| match t {
        RuleToken::Variable(_, Value::String(s)) => Some(s.clone()),
        _ => None,
    });
    if named.is_none() && count_at <= tokens.len() {
        let mut item = &tokens[count_at..];
        if verb == "add" {
            if let Some(p) = item
                .iter()
                .position(|t| matches!(t, RuleToken::Word(w) if w == "to"))
            {
                item = &item[..p];
            }
        } else if verb == "transform" {
            if let Some(p) = item
                .iter()
                .position(|t| matches!(t, RuleToken::Word(w) if w == "into"))
            {
                item = &item[p + 1..];
            }
        } else if verb == "enchant" {
            if let Some(p) = item
                .iter()
                .position(|t| matches!(t, RuleToken::Word(w) if w == "with"))
            {
                item = &item[p + 1..];
            }
        }
        let k: Vec<(u8, String)> = item.iter().map(tok_key).collect();
        named = assets.event_item_titles.get(&k).and_then(|v| v.clone());
        if named.is_none() && !item.is_empty() {
            if matches!(&item[0], RuleToken::Word(w) if matches!(w.as_str(), "the" | "a" | "an")) {
                let k2: Vec<(u8, String)> = item[1..].iter().map(tok_key).collect();
                named = assets.event_item_titles.get(&k2).and_then(|v| v.clone());
            }
        }
    }

    let timing = if after_fight {
        "after_victory"
    } else {
        "resolution"
    };
    let mut common = Map::new();
    common.insert("timing".into(), json!(timing));
    common.insert("role".into(), json!("benefit"));

    let event_op = match verb {
        "remove" => Some("REMOVE_CARD"),
        "transform" => Some("TRANSFORM_CARD"),
        "upgrade" => Some("UPGRADE_CARD"),
        "downgrade" => Some("DOWNGRADE_CARD"),
        "enchant" => Some("ENCHANT_CARD"),
        "duplicate" => Some("COPY_CARD"),
        "add" => Some("OBTAIN_CARD"),
        _ => None,
    };
    if let Some(op) = event_op {
        if (verb == "add" || verb == "duplicate") && !words.contains(&"deck") {
            return None;
        }
        if matches!(
            verb,
            "transform" | "remove" | "upgrade" | "enchant" | "downgrade"
        ) && !words.iter().any(|&w| {
            matches!(
                w,
                "card"
                    | "cards"
                    | "deck"
                    | "strike"
                    | "defend"
                    | "strikes"
                    | "defends"
                    | "attack"
                    | "skill"
                    | "power"
                    | "them"
            )
        }) {
            return None;
        }
        let mut data = common;
        data.insert("op".into(), json!(op));
        if verb == "add" {
            data.insert("source".into(), json!("reward"));
            data.insert("destination".into(), json!("deck"));
            data.insert(
                "selection".into(),
                json!(if choose { "player" } else { "rule" }),
            );
            if amount.is_null() && !choose && count_at < tokens.len() {
                if let Some(ref nm) = named {
                    let ok = matches!(&tokens[count_at], RuleToken::Word(_))
                        || matches!(&tokens[count_at], RuleToken::Variable(_, Value::String(s)) if s == nm);
                    if ok {
                        amount = json!(1);
                    }
                }
            }
            if choose {
                if let Some(p) = words.iter().position(|&w| w == "of") {
                    data.insert(
                        "offered_count".into(),
                        displayed_amount(&tokens[(p + 1).min(tokens.len())..]),
                    );
                }
            }
            if words.contains(&"random") {
                data.insert("reveal".into(), json!("after_choice"));
            }
        } else {
            data.insert("source".into(), json!("deck"));
            data.insert(
                "destination".into(),
                json!(if verb == "remove" { "removed" } else { "deck" }),
            );
            let sel = if words.contains(&"random") {
                "random"
            } else if words.contains(&"all") || (verb == "duplicate" && words.contains(&"deck")) {
                "all"
            } else {
                "player"
            };
            data.insert("selection".into(), json!(sel));
        }
        let qty = if data["selection"].as_str() == Some("all") {
            "all"
        } else {
            "count"
        };
        data.insert("quantity".into(), json!(qty));
        if verb == "transform" {
            data.insert(
                "reveal".into(),
                json!(if words.contains(&"into") {
                    "offered"
                } else {
                    "after_choice"
                }),
            );
        }
        if verb == "enchant" {
            for t in tokens {
                if let RuleToken::Variable(vn, vv) = t {
                    if vn.to_ascii_lowercase().ends_with("amount") {
                        data.insert("enchantment_amount".into(), vv.clone());
                    }
                }
            }
        }
        if verb == "upgrade" && &words[anchor + 1..] == ["them"] {
            data.insert("selection".into(), json!("rule"));
            data.insert("quantity".into(), json!("previous_result"));
        }
        if let Some(nm) = named {
            data.insert("content_id".into(), json!(nm));
        }
        data.insert("amount".into(), amount);
        return Some((anchor, data));
    }

    if verb == "trade" && words.contains(&"for") {
        let mut data = common;
        data.insert("op".into(), json!("TRADE_RELIC"));
        data.insert("reveal".into(), json!("offered"));
        return Some((anchor, data));
    }
    if verb == "fight" {
        let mut data = common;
        data.insert("op".into(), json!("ENTER_COMBAT"));
        let hp = if words.contains(&"dummy") {
            if let Some(p) = words.iter().position(|&w| w == "hp") {
                if p > 0 {
                    displayed_amount(&tokens[p - 1..])
                } else {
                    Value::Null
                }
            } else {
                Value::Null
            }
        } else {
            Value::Null
        };
        data.insert("hp".into(), hp);
        return Some((anchor, data));
    }
    if verb == "take" && words.contains(&"damage") {
        let mut data = common;
        data.insert("op".into(), json!("DAMAGE"));
        data.insert("target_type".into(), json!("Self"));
        data.insert("amount".into(), amount);
        data.insert("role".into(), json!("cost"));
        return Some((anchor, data));
    }
    if matches!(
        verb,
        "pay" | "lose" | "gain" | "obtain" | "heal" | "spend"
    ) && words.iter().any(|&w| matches!(w, "gold" | "hp"))
    {
        let unit = if words.contains(&"gold") {
            "GOLD"
        } else if words.contains(&"max") {
            "MAX_HP"
        } else {
            "HP"
        };
        let cost = matches!(verb, "pay" | "lose" | "spend");
        let prefix = if cost {
            "LOSE"
        } else if verb == "heal" {
            "HEAL"
        } else {
            "GAIN"
        };
        let mut data = common;
        data.insert("op".into(), json!(format!("{prefix}_{unit}")));
        data.insert("amount".into(), amount);
        data.insert("role".into(), json!(if cost { "cost" } else { "benefit" }));
        data.insert(
            "quantity".into(),
            json!(if words.contains(&"all") || words.contains(&"full") {
                "all"
            } else {
                "count"
            }),
        );
        return Some((anchor, data));
    }
    if matches!(
        verb,
        "obtain" | "procure" | "receive" | "gain" | "choose" | "lose"
    ) {
        let mut kind = words.iter().rev().find_map(|&w| match w {
            "relic" | "relics" => Some("RELIC"),
            "potion" | "potions" => Some("POTION"),
            "card" | "cards" | "power" => Some("CARD"),
            "reward" | "rewards" => Some("REWARD"),
            _ => None,
        });
        if kind.is_none() {
            if let Some(ref nm) = named {
                if let Some((p, _)) = nm.split_once('.') {
                    if matches!(p, "POTION" | "RELIC" | "CARD") {
                        kind = Some(match p {
                            "POTION" => "POTION",
                            "RELIC" => "RELIC",
                            _ => "CARD",
                        });
                    }
                }
            }
        }
        if let Some(k) = kind {
            let cost = verb == "lose";
            let mut data = common;
            data.insert(
                "op".into(),
                json!(format!("{}{k}", if cost { "LOSE_" } else { "OBTAIN_" })),
            );
            let amt = if !amount.is_null() {
                amount
            } else if named.is_some() {
                json!(1)
            } else {
                Value::Null
            };
            data.insert("amount".into(), amt);
            data.insert("role".into(), json!(if cost { "cost" } else { "benefit" }));
            data.insert(
                "reveal".into(),
                json!(if named.is_some() {
                    "offered"
                } else {
                    "after_choice"
                }),
            );
            data.insert(
                "selection".into(),
                json!(if choose { "player" } else { "rule" }),
            );
            if let Some(nm) = named {
                data.insert("content_id".into(), json!(nm));
            }
            if choose {
                if let Some(p) = words.iter().position(|&w| w == "of") {
                    data.insert(
                        "offered_count".into(),
                        displayed_amount(&tokens[(p + 1).min(tokens.len())..]),
                    );
                }
            }
            if words.contains(&"after") && words.contains(&"combats") {
                if let Some(p) = words.iter().position(|&w| w == "after") {
                    data.insert("timing".into(), json!("after_combats"));
                    data.insert(
                        "count".into(),
                        displayed_amount(&tokens[(p + 1).min(tokens.len())..]),
                    );
                }
            }
            return Some((anchor, data));
        }
    }
    if words.len() >= 5
        && &words[words.len() - 5..] == ["is", "removed", "from", "your", "deck"]
        && matches!(tokens[0], RuleToken::Variable(_, _))
    {
        let mut data = common;
        data.insert("op".into(), json!("REMOVE_CARD"));
        data.insert("source".into(), json!("deck"));
        data.insert("destination".into(), json!("removed"));
        data.insert("amount".into(), json!(1));
        data.insert(
            "content_id".into(),
            named.map(|s| json!(s)).unwrap_or(Value::Null),
        );
        data.insert("selection".into(), json!("rule"));
        data.insert("reveal".into(), json!("offered"));
        return Some((2, data));
    }
    None
}

pub fn event_steps(
    assets: &EncAssets,
    effect: &mut Effect,
    tokens: &[RuleToken],
    offset: usize,
    content: &str,
) {
    if content.starts_with("TINKER_TIME.pages.CHOOSE_RIDER.") {
        return;
    }
    let mut start = 0usize;
    let mut after_fight = false;
    for end in 0..=tokens.len() {
        if end < tokens.len()
            && !matches!(&tokens[end], RuleToken::Word(w) if w == "." || w == ",")
        {
            continue;
        }
        while start < end
            && matches!(&tokens[start], RuleToken::Word(w) if w == "then" || w == "and")
        {
            start += 1;
        }
        if start < end {
            if let Some((anchor, mut fields)) = event_step(assets, &tokens[start..end], after_fight) {
                let node = offset + start + anchor;
                if content.starts_with("COLORFUL_PHILOSOPHERS.pages.INITIAL.options.")
                    && fields["op"].as_str() == Some("OBTAIN_CARD")
                {
                    fields.insert("op".into(), json!("OBTAIN_REWARD"));
                    fields.insert("selection".into(), json!("player"));
                    fields.insert("reveal".into(), json!("after_choice"));
                }
                let op_str = fields["op"].as_str().unwrap_or("").to_owned();
                effect.nodes[node].extend(fields_of(assets, &Value::Object(fields)));
                if op_str == "TRADE_RELIC" {
                    let mut role = "trade_cost";
                    for i in start..end {
                        if matches!(&tokens[i], RuleToken::Word(w) if w == "for") {
                            role = "trade_benefit";
                        } else if matches!(&tokens[i], RuleToken::Variable(_, _)) {
                            effect.edges.push((node, offset + i, role.to_owned()));
                        }
                    }
                }
                if op_str == "ENTER_COMBAT" {
                    after_fight = true;
                }
            }
        }
        start = end + 1;
    }
}

pub fn deck_entry_previews(
    entities: &[Map<String, Value>],
    relations: &[(String, String, String)],
    bank: &mut Vec<Map<String, Value>>,
) {
    let mut owned: HashMap<&str, &Map<String, Value>> = HashMap::new();
    for e in entities {
        if e.get("entity_type").and_then(|v| v.as_str()) == Some("relic")
            && e.get("owner_ref").and_then(|v| v.as_str()) == Some("player")
            && e.get("known").and_then(|v| v.as_bool()) != Some(false)
        {
            if let Some(cid) = e.get("content_id").and_then(|v| v.as_str()) {
                if matches!(
                    cid,
                    "RELIC.BING_BONG"
                        | "RELIC.LUCKY_FYSH"
                        | "RELIC.DARKSTONE_PERIAPT"
                        | "RELIC.BOOK_OF_FIVE_RINGS"
                ) {
                    owned.insert(cid, e);
                }
            }
        }
    }
    if owned.is_empty() {
        return;
    }
    let by_ref: HashMap<&str, &Map<String, Value>> = entities
        .iter()
        .filter_map(|e| Some((e.get("ref")?.as_str()?, e)))
        .collect();
    let mut offered: HashMap<&str, &Map<String, Value>> = HashMap::new();
    for (s, t, r) in relations {
        if r == "offers" {
            if let Some(&target) = by_ref.get(t.as_str()) {
                if target.get("entity_type").and_then(|v| v.as_str()) == Some("card") {
                    offered.insert(s.as_str(), target);
                }
            }
        }
    }
    let stat_val = |relic: &Map<String, Value>, name: &str| -> Value {
        if relic
            .get("known_masks")
            .and_then(|m| m.get("stats"))
            .and_then(|v| v.as_bool())
            == Some(false)
        {
            return Value::Null;
        }
        relic
            .get("stats")
            .and_then(|s| s.get(name))
            .filter(|v| v.is_number())
            .cloned()
            .unwrap_or(Value::Null)
    };
    let mut sorted_keys: Vec<&str> = owned.keys().copied().collect();
    sorted_keys.sort_unstable();
    let added: i64 = if owned.contains_key("RELIC.BING_BONG") {
        2
    } else {
        1
    };

    for action in bank.iter_mut() {
        let verb = action.get("verb").and_then(|v| v.as_str()).unwrap_or("");
        if !matches!(verb, "TAKE_CARD_REWARD" | "BUY_ITEM") {
            continue;
        }
        let srefs = action.get("source_refs").and_then(|v| v.as_array());
        let first_ref = srefs
            .filter(|a| a.len() == 1)
            .and_then(|a| a[0].as_str());
        let Some(sref) = first_ref else { continue };
        let mut card = by_ref.get(sref).copied();
        if card.is_some_and(|c| c.get("entity_type").and_then(|v| v.as_str()) == Some("shop_item"))
        {
            card = offered.get(sref).copied();
        }
        let Some(card) = card.filter(|c| {
            c.get("entity_type").and_then(|v| v.as_str()) == Some("card")
                && c.get("known").and_then(|v| v.as_bool()) != Some(false)
        }) else {
            continue;
        };
        let cref = card.get("ref").and_then(|v| v.as_str()).unwrap_or("");
        let mut previews: Vec<Value> = Vec::new();
        for &cid in &sorted_keys {
            let relic = owned[cid];
            let mut repeats = added;
            let (op, amount) = match cid {
                "RELIC.BING_BONG" => {
                    repeats = 1;
                    ("COPY_CARD", json!(1))
                }
                "RELIC.LUCKY_FYSH" => ("GAIN_GOLD", stat_val(relic, "Gold")),
                "RELIC.DARKSTONE_PERIAPT" => {
                    if card.get("card_type").and_then(|v| v.as_str()) != Some("Curse") {
                        continue;
                    }
                    ("GAIN_MAX_HP", stat_val(relic, "MaxHp"))
                }
                _ => {
                    let Some(counter) = relic.get("counter").and_then(|v| v.as_i64()) else {
                        continue;
                    };
                    let thresh = stat_val(relic, "Cards").as_f64().unwrap_or(0.0) as i64;
                    if thresh <= 0 {
                        continue;
                    }
                    repeats = (counter.rem_euclid(thresh) + added) / thresh;
                    if repeats == 0 {
                        continue;
                    }
                    ("HEAL_HP", stat_val(relic, "Heal"))
                }
            };
            previews.push(json!({
                "content_id": cid,
                "operation": op,
                "timing": "on_deck_entry",
                "amount": amount,
                "count": repeats,
                "target_refs": [cref]
            }));
        }
        if !previews.is_empty() {
            let mut merged = action
                .get("public_previews")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            merged.extend(previews);
            action.insert("public_previews".into(), Value::Array(merged));
        }
    }
}
