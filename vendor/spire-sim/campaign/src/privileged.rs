//! Training-only observation in AlphaHost CriticState order. This view never advances the run.
use serde_json::{json, Value};
use sts2_core::{cards::card_model_entry, Phase, RunManager};

pub struct CriticRow {
    pub kind: &'static str,
    pub symbol: String,
    pub order: usize,
    pub act: usize,
}

impl CriticRow {
    fn diagnostic(self) -> Value {
        json!({"kind":self.kind, "symbol":self.symbol, "order":self.order, "act":self.act})
    }
}

fn row(kind: &'static str, symbol: String, order: usize, act: usize) -> CriticRow {
    CriticRow {
        kind,
        symbol,
        order,
        act,
    }
}

pub(super) fn model_entry(class: &str) -> String {
    let mut result = String::with_capacity(class.len() + 4);
    let mut previous_lower = false;
    let mut chars = class.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_uppercase()
            && !result.is_empty()
            && !result.ends_with('_')
            && (previous_lower || chars.peek().is_some_and(char::is_ascii_lowercase))
        {
            result.push('_');
        }
        result.push(c.to_ascii_uppercase());
        previous_lower = c.is_ascii_lowercase();
    }
    result
}

#[path = "critic_moves.rs"]
mod critic_moves;

pub(super) fn canonical_monster_class(class: &str) -> &str {
    match class {
        "DenseVegetationWriggler" => "Wriggler",
        _ => class,
    }
}

pub(super) fn state_symbol(class: &str, id: &str) -> Option<&'static str> {
    if id == "STUNNED" {
        return Some("STUNNED");
    }
    // Identifiers used by the port for the corresponding native MoveState constructors.
    let alias = match (class, id) {
        ("SlitheringStrangler", "TWACK") => "THWACK",
        ("SpinyToad", "EXPLOSION") => "SPIKE_EXPLOSION_MOVE",
        ("SpinyToad", "LASH") => "TONGUE_LASH_MOVE",
        ("SpinyToad", "SPINES") => "PROTRUDING_SPIKES_MOVE",
        ("SpinyToad", "SPIKE_EXPLOSION") => "SPIKE_EXPLOSION_MOVE",
        ("TheInsatiable", "THRASH_1") => "THRASH_MOVE",
        ("TheInsatiable", "THRASH_2") => "THRASH_MOVE_2",
        ("LeafSlimeS" | "TwigSlimeS", "BUTT") => "TACKLE_MOVE",
        ("TwigSlimeM", "CLUMP_SHOT") => "POKEY_POUNCE_MOVE",
        ("BygoneEffigy", "INITIAL_SLEEP") => "SLEEP_MOVE",
        ("Exoskeleton", "MANDIBLE") => "MANDIBLES_MOVE",
        ("Queen", "YOURE_MINE_MOVE") => "YOU_ARE_MINE_MOVE",
        ("ShrinkerBeetle", "SHRINK") => "SHRINKER_MOVE",
        ("Tunneler", "BELOW_MOVE_1") => "FROM_BELOW_MOVE",
        ("TurretOperator", "UNLOAD_MOVE_1") => "UNLOAD_MOVE",
        ("CubexConstruct", "REPEATER") => "REPEATER_BLAST_MOVE",
        ("CubexConstruct", "REPEATER_2") => "REPEATER_BLAST_MOVE_2",
        ("CubexConstruct", "EXPEL_BLAST") => "EXPEL_MOVE",
        ("MagiKnight", "FIRST_POWER_SHIELD") => "POWER_SHIELD_MOVE",
        ("MagiKnight", "BOMB") => "MAGIC_BOMB",
        _ => id,
    };
    let decl = critic_moves::declared(class);
    if let Some(&exact) = decl.iter().find(|&&m| m == alias) {
        return Some(exact);
    }
    // Some tables use the native method name (e.g. ThrashMove) or omit the MOVE suffix.
    let shorten = |name: &str| {
        model_entry(name)
            .replace("_MOVE_", "_")
            .trim_end_matches("_MOVE")
            .to_owned()
    };
    let key = shorten(alias);
    decl.iter().find(|m| shorten(m) == key).copied()
}

// These states model Creature.StunInternal (native state STUNNED with the
// selected resume state); the port also uses them for its enemy-turn effect.
pub(super) fn native_stun(class: &str, state: &str) -> bool {
    matches!(
        (class, state),
        (_, "STUNNED")
            | ("ThievingHopper", "STUNNED_MOVE")
            | ("TerrorEel", "STUN_MOVE")
            | ("Tunneler", "DIZZY_MOVE")
            | ("SlumberingBeetle" | "LagavulinMatriarch", "WAKE_UP_MOVE")
            | ("BowlbugRock", "DIZZY")
            | ("CeremonialBeast", "STUN")
    )
}

pub fn rows(game: &RunManager) -> Result<Option<Vec<Value>>, String> {
    if game.phase() == Phase::RunOver {
        return Ok(None);
    }
    let mut out = combat_rows(game)?;
    out.extend(future_rows(game));
    Ok(Some(out))
}

pub(super) fn combat_rows(game: &RunManager) -> Result<Vec<Value>, String> {
    Ok(combat(game)?
        .into_iter()
        .map(CriticRow::diagnostic)
        .collect())
}

pub(super) fn combat(game: &RunManager) -> Result<Vec<CriticRow>, String> {
    let mut out = Vec::new();
    if let Some(combat) = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat)
    {
        for (order, &uid) in combat.player.draw.iter().enumerate() {
            let card =
                sts2_core::card_by_uid(&combat.cards, uid).expect("draw pile contains live card");
            out.push(row(
                "draw",
                format!("CARD.{}", card_model_entry(card.card_id)),
                order,
                0,
            ));
        }
        let mut projection_rng = combat.run_rng.monster_ai.clone();
        for (order, uid) in combat.active_enemy_uids().iter().enumerate() {
            let Some(enemy) = combat.creatures.iter().find(|e| e.id == uid.0) else {
                continue;
            };
            let Some(ai) = &enemy.ai else { continue };
            let Some(mv) = ai.current_move_opt() else {
                continue;
            };
            let class = canonical_monster_class(enemy.monster_id.0);
            let monster = model_entry(class);
            let movesym = |s| format!("MOVE:{monster}.{s}");
            if enemy.current_hp <= 0
                && (class == "TestSubject"
                    || enemy.powers.iter().any(|uid| {
                        combat.powers.iter().any(|p| {
                            p.id == uid.0
                                && p.amount != 0
                                && p.kind == sts2_core::powers::PowerKind::Illusion
                        })
                    }))
            {
                let move_id = if class == "TestSubject" {
                    "RESPAWN_MOVE"
                } else {
                    "REVIVE_MOVE"
                };
                out.push(row("selected_move", movesym(move_id), order, 0));
                continue;
            }
            if native_stun(class, mv.id) {
                out.push(row("selected_move", movesym("STUNNED"), order, 0));
                let resume = ai.forced_next_state().or(mv.follow_up);
                if let Some(state) = resume {
                    let id = state_symbol(class, state).ok_or_else(|| {
                        format!("Unknown critic stun follow-up for {class}.{state}")
                    })?;
                    out.push(row("stun_followup", movesym(id), order, 0));
                }
                continue;
            }
            let declared = |state: &str| {
                state_symbol(class, state)
                    .ok_or_else(|| format!("Unknown critic MoveState for {class}.{state}"))
            };
            out.push(row("selected_move", movesym(declared(mv.id)?), order, 0));
            if enemy.current_hp > 0 {
                let projected = ai.project_critic_move(&mut projection_rng, combat, *uid);
                if let Some(state) = projected {
                    out.push(row("next_roll", movesym(declared(state)?), order, 0));
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn future_rows(game: &RunManager) -> Vec<Value> {
    future(game)
        .into_iter()
        .map(CriticRow::diagnostic)
        .collect()
}

pub(super) fn future(game: &RunManager) -> Vec<CriticRow> {
    let rs = &game.run_state;
    let mut out = Vec::new();
    let current = usize::from(rs.act_index.saturating_sub(1));
    for (act, rooms) in rs.generated_rooms.iter().skip(current).enumerate() {
        let this_act = act == 0;
        let normal = if this_act {
            rs.monster_combats_this_act as usize
        } else {
            0
        };
        let elite = if this_act {
            rs.elite_combats_this_act as usize
        } else {
            0
        };
        let events = rs.acts[current + act].events_visited as usize;
        for (kind, queue, cursor) in [
            ("normal", &rooms.normal_encounters, normal),
            ("elite", &rooms.elite_encounters, elite),
        ] {
            for (order, id) in queue.iter().skip(cursor).enumerate() {
                out.push(row(kind, format!("ENCOUNTER.{id}"), order, act));
            }
        }
        for (order, id) in rooms.events_shuffled.iter().skip(events).enumerate() {
            out.push(row(
                "event",
                format!("EVENT.{}", model_entry(id)),
                order,
                act,
            ));
        }
        for (order, id) in [Some(rooms.boss_id), rooms.second_boss_id]
            .into_iter()
            .flatten()
            .enumerate()
        {
            out.push(row("boss", format!("ENCOUNTER.{id}"), order, act));
        }
        if !this_act {
            if let Some(ancient) = rooms.ancient {
                out.push(row("ancient", format!("EVENT.{}", ancient.entry()), 0, act));
            }
        }
    }
    out
}
