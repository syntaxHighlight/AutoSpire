pub(crate) fn model_entry_into_buf<'a>(class: &str, buf: &'a mut [u8]) -> Option<&'a str> {
    let mut len = 0usize;
    let mut previous_lower = false;
    let mut chars = class.chars().peekable();
    while let Some(c) = chars.next() {
        if !c.is_ascii() {
            return None;
        }
        if c.is_ascii_uppercase()
            && len > 0
            && buf[len - 1] != b'_'
            && (previous_lower || chars.peek().is_some_and(char::is_ascii_lowercase))
        {
            if len >= buf.len() {
                return None;
            }
            buf[len] = b'_';
            len += 1;
        }
        if len >= buf.len() {
            return None;
        }
        buf[len] = c.to_ascii_uppercase() as u8;
        len += 1;
        previous_lower = c.is_ascii_lowercase();
    }
    std::str::from_utf8(&buf[..len]).ok()
}

pub(crate) fn model_entry(class: &str) -> String {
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

pub(crate) fn all_declared_moves() -> &'static [(&'static str, &'static [&'static str])] {
    critic_moves::ALL_DECLARED
}

pub(super) fn canonical_monster_class<'a>(class: &'a str) -> &'a str {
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

