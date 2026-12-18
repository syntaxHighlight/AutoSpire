use crate::sim::training_actions::ActionIndex;
use serde_json::{json, Value};
use std::collections::HashSet;

fn combat_selector(chooser: &Value) -> Result<(&'static str, Option<String>), String> {
    let source = chooser.get("source_card").and_then(|v| v.as_str());
    let kind = chooser["kind"].as_str().unwrap_or("");
    if kind == "ForegoneConclusionFromDraw" {
        return Ok((
            "FromCombatPile",
            Some("FOREGONE_CONCLUSION_POWER.selectionScreenPrompt".into()),
        ));
    }
    if source == Some("HOLOGRAM") {
        return Ok((
            "FromCombatPile",
            Some("HOLOGRAM.selectionScreenPrompt".into()),
        ));
    }
    if source == Some("CLEANSE") {
        return Ok(("FromCombatPile", Some("TO_EXHAUST".into())));
    }
    if matches!(source, Some("THINKING_AHEAD" | "HEIRLOOM_HAMMER"))
        || (kind == "PutBack" && matches!(source, Some("GLIMMER" | "PHOTON_CUT")))
        || (kind == "CloneChosenCardNextTurn" && source == Some("NIGHTMARE"))
        || (kind == "TransfigureCardInHand" && source == Some("TRANSFIGURE"))
    {
        return Ok((
            "FromHand",
            Some(format!("{}.selectionScreenPrompt", source.unwrap())),
        ));
    }
    if kind == "PutBack" && matches!(source, Some("HEADBUTT" | "WAH_KI" | "COSMIC_INDIFFERENCE")) {
        return Ok(("FromCombatPile", None));
    }
    if matches!(kind, "DiscardFromHand" | "DiscardFromHandAndDraw") {
        return Ok(("FromHandForDiscard", Some("TO_DISCARD".into())));
    }
    if kind == "ExhaustFromHand" {
        if source.is_none() && chooser.get("minimum").and_then(|v| v.as_i64()).unwrap_or(0) == 0 {
            return Ok(("FromHand", None));
        }
        return Ok(("FromHand", Some("TO_EXHAUST".into())));
    }
    if matches!(
        kind,
        "EntropyTransformFromHand"
            | "TransformInHandToMinionStrike"
            | "TransformInHandToMinionSacrifice"
    ) {
        return Ok(("FromHand", Some("TO_TRANSFORM".into())));
    }
    if matches!(
        kind,
        "TransformDrawCardsToMinionDiveBomb" | "TransformDrawCardToSoul"
    ) {
        return Ok(("FromCombatPile", Some("TO_TRANSFORM".into())));
    }
    if kind == "UpgradeInHand" {
        return Ok(("FromHandForUpgrade", Some("TO_UPGRADE".into())));
    }
    if matches!(
        kind,
        "ApplyRetainInHand"
            | "ApplySlyInHand"
            | "ApplyEtherealInHand"
            | "AutoPlaySkillFromHand"
            | "MakeFreeInHand"
            | "RetainAtTurnEnd"
            | "PaelsToothStash"
            | "TransfigureCardInHand"
    ) {
        return Ok(("FromHand", None));
    }
    if matches!(
        kind,
        "AddFromDrawByType" | "AddFromDiscardToHand" | "AddFromDrawToHand" | "AddFromDiscardFree"
    ) {
        return Ok(("FromCombatPile", None));
    }
    if matches!(
        kind,
        "AddGeneratedFreeToHand"
            | "AddGeneratedRetainedToHand"
            | "AddGeneratedToHand"
            | "MonsterCurseSelect"
    ) {
        return Ok(("FromChooseACardScreen", None));
    }
    Err(format!(
        "Unmapped native card-selection prompt for ({kind}, {source:?})"
    ))
}

fn metadata(method: &str, prompt: Option<&str>) -> (&'static str, &'static str, &'static str) {
    if prompt == Some("HOLOGRAM.selectionScreenPrompt") {
        return ("discard_pile", "move", "hand");
    }
    let prompt_op = match prompt {
        Some("TO_TRANSFORM") => Some("transform"),
        Some("TO_EXHAUST") => Some("exhaust"),
        Some("TO_REMOVE") => Some("remove"),
        Some("TO_ENCHANT") => Some("enchant"),
        Some("TO_DISCARD") => Some("discard"),
        Some("TO_UPGRADE" | "CHOOSE_CARD_UPGRADE_HEADER") => Some("upgrade"),
        _ => None,
    };
    let method_op = match method {
        "FromHandForDiscard" => "discard",
        "FromHandForUpgrade" | "FromDeckForUpgrade" => "upgrade",
        "FromDeckForEnchantment" => "enchant",
        "FromDeckForTransformation" => "transform",
        "FromDeckForRemoval" => "remove",
        _ => "unknown",
    };
    let operation = prompt_op.unwrap_or(method_op);
    let source = if method.contains("FromHand") {
        "hand"
    } else if method.contains("FromDeck") {
        "deck"
    } else {
        "unknown"
    };
    let dest = match operation {
        "discard" => "discard_pile",
        "exhaust" => "exhaust_pile",
        "remove" => "removed",
        "upgrade" | "enchant" | "transform" => source,
        _ => "unknown",
    };
    (source, operation, dest)
}

pub fn selection_context(
    frame: &Value,
    index: &ActionIndex,
    inputs: &Value,
) -> Result<Value, String> {
    if frame["phase"].as_str() != Some("card_select") {
        return Ok(Value::Null);
    }
    let chooser = inputs
        .get("selection")
        .filter(|v| !v.is_null())
        .ok_or("Missing buffered selector or its decoder bank")?;
    let legal = frame["legal"]
        .as_array()
        .map(|a| a.as_slice())
        .unwrap_or(&[]);
    let can_finish = legal.iter().any(|x| x.as_str() == Some("confirm"));
    let can_cancel = legal.iter().any(|x| x.as_str() == Some("cancel"));
    context(index, chooser, can_finish, can_cancel)
}

pub(super) fn context(
    index: &ActionIndex,
    chooser: &Value,
    can_finish: bool,
    can_cancel: bool,
) -> Result<Value, String> {
    let bank = index
        .selection_bank
        .as_ref()
        .ok_or("Missing buffered selector or its decoder bank")?;
    let (method, prompt) = if chooser.get("instances").is_some() {
        let (m, p) = combat_selector(chooser)?;
        (m.to_owned(), p)
    } else {
        let m = chooser["method"]
            .as_str()
            .ok_or("Missing native deck selector")?
            .to_owned();
        (m, None)
    };
    let (source, operation, destination) = metadata(&method, prompt.as_deref());
    let count = bank.len() as i64;
    let maximum = count.min(
        chooser["maximum"]
            .as_i64()
            .ok_or("Missing selection maximum")?,
    );
    let mut minimum = maximum.min(
        chooser["minimum"]
            .as_i64()
            .ok_or("Missing selection minimum")?,
    );
    if chooser.get("kind").and_then(|v| v.as_str()) == Some("AddGeneratedFreeToHand")
        || chooser.get("source_card").and_then(|v| v.as_str()) == Some("QUASAR")
    {
        minimum = 0;
    }
    let picked_arr = chooser["picked"]
        .as_array()
        .ok_or("Missing current buffered selection")?;
    let mut picked = Vec::with_capacity(picked_arr.len());
    let mut seen = HashSet::new();
    for v in picked_arr {
        let opt = v.as_u64().ok_or("Invalid picked option")? as usize;
        let r = index
            .selection_by_option
            .get(&opt)
            .ok_or_else(|| format!("Missing selected option reference for {opt}"))?;
        if !seen.insert(r.as_str()) {
            return Err("Inconsistent reference prefix for buffered selection".into());
        }
        picked.push(r.clone());
    }
    if picked.len() as i64 > maximum {
        return Err("Inconsistent reference prefix for buffered selection".into());
    }
    let sel_count = picked.len() as i64;
    Ok(json!({
        "mode": "buffered",
        "source": source,
        "operation": operation,
        "destination": destination,
        "known_masks": {
            "operation": operation != "unknown",
            "source": source != "unknown",
            "destination": destination != "unknown",
            "order_matters": false
        },
        "order_matters": true,
        "min_total": minimum,
        "max_total": maximum,
        "selected_count": sel_count,
        "selected_refs": picked,
        "remaining_required": (minimum - sel_count).max(0),
        "repetition_allowed": false,
        "can_skip": false,
        "can_finish": can_finish,
        "can_cancel": can_cancel
    }))
}
