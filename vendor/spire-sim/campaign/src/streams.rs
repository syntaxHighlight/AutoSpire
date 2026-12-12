use serde_json::{json, Map, Value};
use sts2_core::{dotnet_rng::Rng, run_rng_set::RunRngSet, Phase, RunManager};

// The host salts a newly seeded stream with the C# enum name, including its scope.
// Keep these names beside their serialized names. Single-player always uses slot 0.
const NAMES: [(&str, &str); 16] = [
    ("up_front", "run:UpFront"),
    ("shuffle", "run:Shuffle"),
    ("unknown_map_point", "run:UnknownMapPoint"),
    ("combat_card_generation", "run:CombatCardGeneration"),
    ("combat_potion_generation", "run:CombatPotionGeneration"),
    ("combat_card_selection", "run:CombatCardSelection"),
    ("combat_energy_costs", "run:CombatEnergyCosts"),
    ("combat_targets", "run:CombatTargets"),
    ("monster_ai", "run:MonsterAi"),
    ("niche", "run:Niche"),
    ("combat_orbs", "run:CombatOrbs"),
    ("treasure_room_relics", "run:TreasureRoomRelics"),
    ("rewards", "player0:Rewards"),
    ("shops", "player0:Shops"),
    ("transformations", "player0:Transformations"),
    ("non_combat_generation", "player0:NonCombatGeneration"),
];

fn stream<'a>(rng: &'a mut RunRngSet, key: &str) -> &'a mut Rng {
    if key == "treasure_room_relics" {
        return &mut rng.treasure_room;
    }
    rng.stream_mut(key).expect("native random stream")
}

pub(super) fn refill(rng: &mut RunRngSet, seed: u64) {
    for (name, salt) in NAMES {
        let fresh = Rng::with_name_for(rng.game_version, seed, salt);
        stream(rng, name).load_words_from(&fresh);
    }
}

fn active(game: &mut RunManager) -> &mut RunRngSet {
    if game.phase() == Phase::Combat {
        if let Some(combat) = &mut game.combat {
            return &mut combat.run_rng;
        }
    }
    &mut game.run_state.rng
}

pub fn reseed(game: &mut RunManager, seed: u64) -> Value {
    refill(&mut game.run_state.rng, seed);
    if game.phase() == Phase::Combat {
        if let Some(combat) = &mut game.combat {
            refill(&mut combat.run_rng, seed);
        }
    }
    let shuffle_word = active(game).shuffle.state_words()[0];
    json!({"type":"ok", "run_streams":12, "players":1, "shuffle_state0":shuffle_word.to_string()})
}

/// A developer-only view matching the two 'rngs' dictionaries in a native checkpoint.
pub fn audit(game: &mut RunManager) -> Value {
    let rng = active(game);
    let mut run = Map::new();
    let mut player = Map::new();
    for (name, salt) in NAMES {
        let stream = stream(rng, name);
        let [s0, s1, s2, s3] = stream.state_words();
        let target = if salt.starts_with("run:") {
            &mut run
        } else {
            &mut player
        };
        target.insert(
            name.into(),
            json!({"counter":stream.counter(), "s0":s0, "s1":s1, "s2":s2, "s3":s3}),
        );
    }
    json!({"run":run, "player":player})
}
