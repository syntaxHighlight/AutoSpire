//! Full Rust port of `main/encoding/turn_preview.py` (v0.114 / ALPHA_GAME).
//! Computes exact `end_turn` forecast fields (`end_hp`, `end_hp_loss`, `end_block_before_attacks`,
//! `end_hp_min`, `end_hp_max`, `end_hp_mean`) and per-action direct fields (`remaining_energy`,
//! `cards_drawn`, `target_killed`, `pending_discard`, `block_gained`, `hp_healed`, `cards_generated`).

use crate::enc::vocab::EncAssets;
use ahash::{AHashMap, AHashSet};
use serde_json::{json, Map, Value};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

const MAX_BRANCHES: usize = 256;
const INF: i64 = i64::MAX / 4;

pub const ENDING: [&str; 6] = [
    "end_hp",
    "end_hp_loss",
    "end_block_before_attacks",
    "end_hp_min",
    "end_hp_max",
    "end_hp_mean",
];

pub const DIRECT: [&str; 7] = [
    "remaining_energy",
    "cards_drawn",
    "target_killed",
    "pending_discard",
    "block_gained",
    "hp_healed",
    "cards_generated",
];

fn is_derived_field(k: &str) -> bool {
    ENDING.contains(&k) || DIRECT.contains(&k)
}

const CHARACTERS: [&str; 6] = [
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "REGENT",
    "NECROBINDER",
    "FOOL",
];

const INERT_RELICS: &[&str] = &[
    "BURNING_BLOOD",
    "RING_OF_THE_SNAKE",
    "CRACKED_CORE",
    "STRIKE_DUMMY",
    "GHOST_SEED",
    "LEAD_PAPERWEIGHT",
    "ANCHOR",
    "BAG_OF_PREPARATION",
    "VAJRA",
    "DIVINE_RIGHT",
    "BOUND_PHYLACTERY",
    "WUPPY",
    "THUMBSCREW",
    "GOLDEN_PEARL",
    "SONG_BOW",
    "BLOOD_VIAL",
    "BOOMING_CONCH",
    "HORN_CLEAT",
    "ICE_CREAM",
    "SILVER_CRUCIBLE",
    "MINIATURE_CANNON",
    "WINGED_BOOTS",
    "PEN_NIB",
    "PETRIFIED_TOAD",
    "DARKSTONE_PERIAPT",
    "FERTILIZER",
];

const ACTIVE_RELICS: &[&str] = &[
    "ORICHALCUM",
    "TUNGSTEN_ROD",
    "MEAT_ON_THE_BONE",
    "BLACK_BLOOD",
    "GOLD_PLATED_CABLES",
    "BONE_FLUTE",
    "STONE_CALENDAR",
    "FAKE_ORICHALCUM",
    "RIPPLE_BASIN",
    "CLOAK_CLASP",
    "OBSIDIAN_VICE",
    "SCREAMING_FLAGON",
    "PARRYING_SHIELD",
    "CHARONS_ASHES",
    "BEATING_REMNANT",
    "DEMON_TONGUE",
    "FIDDLE",
    "PAELS_EYE",
];

const INERT_POWERS: &[&str] = &[
    "STRENGTH_POWER",
    "DEXTERITY_POWER",
    "FRAIL_POWER",
    "WEAK_POWER",
    "VULNERABLE_POWER",
    "FASTEN_POWER",
    "RAVENOUS_POWER",
    "SHRIEK_POWER",
    "VIGOR_POWER",
    "FOCUS_POWER",
    "ENERGY_NEXT_TURN_POWER",
    "RETAIN_HAND_POWER",
    "RITUAL_POWER",
    "AIM_POWER",
    "STRETCH_POWER",
    "SHRINK_POWER",
    "PARRY_POWER",
    "SWORD_SAGE_POWER",
    "CLARITY_POWER",
];

fn temp_focus_sign(name: &str) -> Option<i64> {
    match name {
        "HOTFIX_POWER" | "FOCUSED_STRIKE_POWER" | "SYNCHRONIZE_POWER" => Some(1),
        "HYPERBEAM_FOCUS_DOWN_POWER" => Some(-1),
        _ => None,
    }
}

const TURN_ONLY_POWERS: &[&str] = &[
    "WELL_LAID_PLANS_POWER",
    "ARCHERY_POWER",
    "SUMMON_NEXT_TURN_POWER",
    "CHO_BARBS_POWER",
    "DRAW_CARDS_NEXT_TURN_POWER",
    "FLEX_POTION_POWER",
    "SPEED_POTION_POWER",
    "AUTOMATION_POWER",
    "ORBIT_POWER",
    "THE_GAMBIT_POWER",
    "TAINTED_POWER",
    "BARRICADE_POWER",
    "BLUR_POWER",
    "MIND_ROT_POWER",
    "WASTE_AWAY_POWER",
    "GOD_BYRD_POWER",
];

const ON_PLAY_POWERS: &[&str] = &[
    "SPIRIT_OF_ASH_POWER",
    "SONG_PATH_POWER",
    "DUPLICATION_POWER",
    "STORM_POWER",
    "MOTIF_POWER",
    "ITERATION_POWER",
    "QUIETUS_POWER",
    "CHAINS_OF_BINDING_POWER",
    "DAMPEN_POWER",
    "HEX_POWER",
    "ENCORE_POWER",
    "SLOTH_POWER",
    "KI_VERSE_POWER",
    "SURROUNDED_POWER",
    "VEILPIERCER_POWER",
    "ENVENOM_POWER",
    "PILLAR_OF_CREATION_POWER",
];

const NEXT_BLOCK: &[&str] = &[
    "TORIC_TOUGHNESS_POWER",
    "BLOCK_NEXT_TURN_POWER",
    "SELF_FORMING_CLAY_POWER",
    "COOLANT_POWER",
];

const TURN_ONLY_RELICS: &[&str] = &[
    "VEXING_PUZZLEBOX",
    "MUMMIFIED_HAND",
    "BAG_OF_MARBLES",
    "RED_MASK",
    "BELLOWS",
    "FESTIVE_POPPER",
    "JEWELED_MASK",
    "LASTING_CANDY",
    "GOLDEN_COMPASS",
    "ART_OF_WAR",
    "VENERABLE_TEA_SET",
    "NUNCHAKU",
    "POCKETWATCH",
    "INFUSED_CORE",
    "FORGOTTEN_SOUL",
    "JOSS_PAPER",
    "EMOTION_CHIP",
    "CAPTAINS_WHEEL",
    "SELF_FORMING_CLAY",
    "SAI",
    "STURDY_CLAMP",
    "PAPER_KRANE",
    "VELVET_CHOKER",
    "LUCKY_FYSH",
    "RAINBOW_RING",
    "TOOLBOX",
    "HAPPY_FLOWER",
    "REPTILE_TRINKET",
    "BIG_MUSHROOM",
    "TUNING_FORK",
    "CROSSBOW",
];

const REPLACING_FOES: &[&str] = &[
    "SURPRISE_POWER",
    "INFESTED_POWER",
    "ADAPTABLE_POWER",
    "STOCK_POWER",
    "REATTACH_POWER",
];

const FOE_ON_PLAY: &[&str] = &[
    "ENRAGE_POWER",
    "WITHERING_PRESENCE_POWER",
    "VITAL_SPARK_POWER",
    "PERSONAL_HIVE_POWER",
];

const DIRECT_ENEMIES: &[&str] = &[
    "SEAPUNK",
    "TOADPOLE",
    "CORPSE_SLUG",
    "TERROR_EEL",
    "BOWLBUG_NECTAR",
    "SLUDGE_SPINNER",
    "FROG_KNIGHT",
    "DAMP_CULTIST",
    "INKLET",
    "FUZZY_WURM_CRAWLER",
    "SHRINKER_BEETLE",
    "LEAF_SLIME_S",
    "LEAF_SLIME_M",
    "TWIG_SLIME_S",
    "SLITHERING_STRANGLER",
    "HAUNTED_SHIP",
    "CUBEX_CONSTRUCT",
    "PHANTASMAL_GARDENER",
    "NIBBIT",
    "TWIG_SLIME_M",
    "WRIGGLER",
    "SNAPPING_JAXFRUIT",
    "TWO_TAILED_RAT",
    "SEWER_CLAM",
    "FLYCONID",
    "SKULKING_COLONY",
    "TUNNELER",
    "CEREMONIAL_BEAST",
    "BYGONE_EFFIGY",
];

const HAND_DAMAGE: &[&str] = &["BURN", "DECAY", "WITHER", "INFECTION", "TOXIC"];
const HAND_HP_LOSS: &[&str] = &["BAD_LUCK", "BECKON"];
const SHIV_GENERATORS: &[&str] = &["CLOAK_AND_DAGGER", "BLADE_DANCE"];

const PASSIVE_ENCHANTMENTS: &[&str] = &[
    "ENCHANTMENT.SHARP",
    "ENCHANTMENT.INSTINCT",
    "ENCHANTMENT.NIMBLE",
    "ENCHANTMENT.STEADY",
    "ENCHANTMENT.ROYALLY_APPROVED",
    "ENCHANTMENT.SOULS_POWER",
    "ENCHANTMENT.CLONE",
    "ENCHANTMENT.TEZCATARAS_EMBER",
];

const PLAY_ENCHANTMENTS: &[&str] = &["ENCHANTMENT.ADROIT", "ENCHANTMENT.SWIFT"];

pub struct TurnPreviewCatalog {
    pub relics: AHashSet<String>,
    pub unknown_victory: AHashSet<String>,
    pub player_powers: AHashSet<String>,
    pub foe_powers: AHashSet<String>,
    pub direct_enemies: AHashSet<String>,
    pub turn_enemies: AHashSet<String>,
    pub turn_powers: AHashSet<String>,
    pub turn_relics: AHashSet<String>,
    pub turn_foe: AHashSet<String>,
    pub attacks: AHashSet<String>,
    pub block: AHashSet<String>,
    pub draw: AHashSet<String>,
    pub simple: AHashSet<String>,
    pub card_steps: AHashMap<String, Vec<String>>,
    pub quiet_draw: AHashSet<String>,
    pub quiet_discard: AHashSet<String>,
    pub escape_draws: AHashSet<String>,
    pub quiet_late_draw: AHashSet<String>,
    pub howl_relics: AHashSet<String>,
    pub auto_attacks: AHashSet<String>,
    pub auto_blocks: AHashSet<String>,
    pub auto_utility: AHashSet<String>,
    pub auto_cards: AHashSet<String>,
    pub displayed_attack_moves: AHashMap<String, Vec<String>>,
}

impl TurnPreviewCatalog {
    pub fn from_json(cat: &Value) -> Self {
        let str_list = |key: &str| -> Vec<String> {
            cat.get(key)
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default()
        };
        let quiet_relics = str_list("quiet_relics");
        let victory_callbacks = str_list("victory_callbacks");
        let quiet_in_pile = str_list("quiet_in_pile");
        let quiet_after_hand_flush = str_list("quiet_after_hand_flush");
        let automatic_cards = str_list("automatic_cards");

        let mut card_steps: AHashMap<String, Vec<String>> = AHashMap::new();
        if let Some(obj) = cat.get("simple_cards").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(arr) = v.as_array() {
                    card_steps.insert(
                        k.clone(),
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect(),
                    );
                }
            }
        }
        let mut displayed_attack_moves: AHashMap<String, Vec<String>> = AHashMap::new();
        if let Some(obj) = cat.get("displayed_attack_moves").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(arr) = v.as_array() {
                    displayed_attack_moves.insert(
                        k.clone(),
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect(),
                    );
                }
            }
        }

        let mut relics: AHashSet<String> = INERT_RELICS.iter().map(|s| (*s).to_owned()).collect();
        relics.extend(quiet_relics.iter().cloned());
        relics.extend(ACTIVE_RELICS.iter().map(|s| (*s).to_owned()));

        let mut unknown_victory: AHashSet<String> = victory_callbacks.into_iter().collect();
        for k in [
            "CHOSEN_CHEESE",
            "BURNING_BLOOD",
            "BLACK_BLOOD",
            "MEAT_ON_THE_BONE",
        ] {
            unknown_victory.remove(k);
        }

        let mut player_powers: AHashSet<String> =
            INERT_POWERS.iter().map(|s| (*s).to_owned()).collect();
        for s in [
            "HOTFIX_POWER",
            "FOCUSED_STRIKE_POWER",
            "SYNCHRONIZE_POWER",
            "HYPERBEAM_FOCUS_DOWN_POWER",
            "CONSUMING_SHADOW_POWER",
            "THUNDER_POWER",
            "NO_DRAW_POWER",
            "EXTRA_TURN_POWER",
            "DOOM_POWER",
            "RAGE_POWER",
            "AFTERIMAGE_POWER",
            "SIMPLETON_POWER",
            "STAMPEDE_POWER",
            "CRIMSON_MANTLE_POWER",
            "INFERNO_POWER",
            "FEEL_NO_PAIN_POWER",
            "JUGGERNAUT_POWER",
            "SHADOWMELD_POWER",
            "UNMOVABLE_POWER",
            "THORNS_POWER",
            "FLAME_BARRIER_POWER",
            "REFLECT_POWER",
            "NECRO_MASTERY_POWER",
            "PLATING_POWER",
            "BUFFER_POWER",
            "INTANGIBLE_POWER",
            "CONSTRICT_POWER",
            "HAILSTORM_POWER",
            "ACCELERANT_POWER",
            "THE_BOMB_POWER",
            "DISINTEGRATION_POWER",
            "DEMISE_POWER",
            "LETHALITY_POWER",
            "VIOLENT_CHORD_POWER",
            "YAH_POWER",
        ] {
            player_powers.insert(s.to_owned());
        }

        let mut foe_powers: AHashSet<String> =
            INERT_POWERS.iter().map(|s| (*s).to_owned()).collect();
        for s in [
            "PLATING_POWER",
            "SLIPPERY_POWER",
            "THORNS_POWER",
            "IMPALED_POWER",
            "ARTIFACT_POWER",
            "SKITTISH_POWER",
            "HARDENED_SHELL_POWER",
            "INTANGIBLE_POWER",
            "PIERCING_WAIL_POWER",
            "DOOM_POWER",
            "OBLIVION_POWER",
            "SLOW_POWER",
            "POISON_POWER",
            "PLOW_POWER",
            "BURROWED_POWER",
        ] {
            foe_powers.insert(s.to_owned());
        }

        let direct_enemies: AHashSet<String> =
            DIRECT_ENEMIES.iter().map(|s| (*s).to_owned()).collect();

        let mut turn_enemies = direct_enemies.clone();
        for p in ["FRONT", "MIDDLE", "BACK"] {
            turn_enemies.insert(format!("DECIMILLIPEDE_SEGMENT_{p}"));
        }
        for s in [
            "GREMLIN_MERC",
            "BYRDONIS",
            "PHROG_PARASITE",
            "CALCIFIED_CULTIST",
            "LAGAVULIN_MATRIARCH",
            "BOWLBUG_ROCK",
            "BOWLBUG_EGG",
            "MYTE",
            "SPINY_TOAD",
            "SOUL_NEXUS",
            "AXEBOT",
            "AEONGLASS",
            "TEST_SUBJECT",
            "KNOWLEDGE_DEMON",
            "SCROLL_OF_BITING",
            "EXOSKELETON",
            "INFESTED_PRISM",
            "FLAIL_KNIGHT",
            "SPECTRAL_KNIGHT",
            "MAGI_KNIGHT",
            "THE_INSATIABLE",
            "CRUSHER",
            "ROCKET",
            "TURRET_OPERATOR",
            "LIVING_SHIELD",
            "THIEVING_HOPPER",
            "QUEEN",
            "TORCH_HEAD_AMALGAM",
            "THE_LOST",
            "THE_FORGOTTEN",
            "ENTOMANCER",
            "DEVOTED_SCULPTOR",
        ] {
            turn_enemies.insert(s.to_owned());
        }

        let mut turn_powers = player_powers.clone();
        turn_powers.insert("HIDDEN_ROOTS_POWER".to_owned());
        turn_powers.insert("LOOP_POWER".to_owned());
        turn_powers.insert("LIGHTNING_ROD_POWER".to_owned());
        turn_powers.extend(TURN_ONLY_POWERS.iter().map(|s| (*s).to_owned()));
        turn_powers.extend(ON_PLAY_POWERS.iter().map(|s| (*s).to_owned()));
        turn_powers.extend(NEXT_BLOCK.iter().map(|s| (*s).to_owned()));

        let mut turn_relics = relics.clone();
        turn_relics.extend(TURN_ONLY_RELICS.iter().map(|s| (*s).to_owned()));

        let mut turn_foe = foe_powers.clone();
        turn_foe.extend(REPLACING_FOES.iter().map(|s| (*s).to_owned()));
        turn_foe.extend(FOE_ON_PLAY.iter().map(|s| (*s).to_owned()));
        for s in [
            "THIEVERY_POWER",
            "MINION_POWER",
            "BUFFER_POWER",
            "TERRITORIAL_POWER",
            "CRUSH_UNDER_POWER",
            "DISLIKE_YOU_POWER",
            "ASLEEP_POWER",
            "IMBALANCED_POWER",
            "HARD_TO_KILL_POWER",
            "PAPER_CUTS_POWER",
            "SANDPIT_POWER",
            "CRAB_RAGE_POWER",
            "BACK_ATTACK_RIGHT_POWER",
            "BACK_ATTACK_LEFT_POWER",
            "RAMPART_POWER",
            "FLUTTER_POWER",
            "SWIPE_POWER",
            "ESCAPE_ARTIST_POWER",
            "POSSESS_STRENGTH_POWER",
            "POSSESS_SPEED_POWER",
        ] {
            turn_foe.insert(s.to_owned());
        }

        let mut attacks: AHashSet<String> =
            CHARACTERS.iter().map(|c| format!("STRIKE_{c}")).collect();
        for s in [
            "WHISTLE",
            "TWIN_STRIKE",
            "BLUDGEON",
            "BACKSTAB",
            "MIND_BLAST",
            "BASH",
            "WAH_TOUCH",
            "WAH_HAMMER",
            "WAH_SWEEP",
            "WAH_SYMPHONY",
            "WAH_BLAST",
            "WAH_KI",
            "KI_WHIP",
            "DAGGER_SPRAY",
            "IRON_WAVE",
            "DASH",
            "WAH_CHO",
            "WAH_CHO_KI",
            "ROCKET_PUNCH",
            "POMMEL_STRIKE",
            "FOOLISH_SHOT",
            "SWEEPING_BEAM",
            "FLASH_OF_STEEL",
            "SOVEREIGN_BLADE",
        ] {
            attacks.insert(s.to_owned());
        }

        let mut block: AHashSet<String> =
            CHARACTERS.iter().map(|c| format!("DEFEND_{c}")).collect();
        for s in [
            "IRON_WAVE",
            "DASH",
            "WAH_CHO",
            "WAH_CHO_KI",
            "CHO_LIMBS",
            "SHRUG_IT_OFF",
            "BACKFLIP",
            "SURVIVOR",
            "HOLOGRAM",
            "ENTRENCH",
            "ESCAPE_PLAN",
            "SOVEREIGN_BLADE",
            "CLOAK_AND_DAGGER",
        ] {
            block.insert(s.to_owned());
        }

        let mut draw: AHashSet<String> = [
            "POMMEL_STRIKE",
            "SHRUG_IT_OFF",
            "BACKFLIP",
            "ROCKET_PUNCH",
            "WAH_CHO_KI",
            "SWEEPING_BEAM",
            "FLASH_OF_STEEL",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

        for (name, steps) in &card_steps {
            if steps.iter().any(|s| s == "attack") {
                attacks.insert(name.clone());
            }
            if steps.iter().any(|s| s == "block") {
                block.insert(name.clone());
            }
            if steps.iter().any(|s| s == "draw") {
                draw.insert(name.clone());
            }
        }

        let mut simple: AHashSet<String> = AHashSet::new();
        simple.extend(attacks.iter().cloned());
        simple.extend(block.iter().cloned());
        simple.extend(card_steps.keys().cloned());
        for s in [
            "KI_REST",
            "ZAP",
            "DUALCAST",
            "BECKON",
            "TOXIC",
            "THE_HANGED_MAN",
            "CLOAK_AND_DAGGER",
            "BLADE_DANCE",
            "SIMPLETON",
            "STAMPEDE",
        ] {
            simple.insert(s.to_owned());
        }

        let mut quiet_draw: AHashSet<String> = quiet_in_pile.into_iter().collect();
        for s in [
            "ASCENDERS_BANE",
            "ZAP",
            "DUALCAST",
            "NEUTRALIZE",
            "SURVIVOR",
            "SWEEPING_BEAM",
            "FLASH_OF_STEEL",
            "SOVEREIGN_BLADE",
        ] {
            quiet_draw.insert(s.to_owned());
        }

        let mut quiet_discard = quiet_draw.clone();
        quiet_discard.extend(HAND_DAMAGE.iter().map(|s| (*s).to_owned()));
        quiet_discard.extend(HAND_HP_LOSS.iter().map(|s| (*s).to_owned()));
        for s in ["REGRET", "WOUND", "DAZED"] {
            quiet_discard.insert(s.to_owned());
        }

        let mut escape_draws = quiet_discard.clone();
        escape_draws.insert("I_AM_INVINCIBLE".to_owned());

        let mut quiet_late_draw = quiet_draw.clone();
        quiet_late_draw.extend(quiet_after_hand_flush.into_iter());
        for s in ["VOID", "KINGLY_KICK", "KINGLY_PUNCH"] {
            quiet_late_draw.insert(s.to_owned());
        }

        let mut howl_relics: AHashSet<String> = quiet_relics.into_iter().collect();
        for s in [
            "BURNING_BLOOD",
            "BLACK_BLOOD",
            "MEAT_ON_THE_BONE",
            "CRACKED_CORE",
            "VAJRA",
            "STRIKE_DUMMY",
            "ANCHOR",
            "TUNGSTEN_ROD",
            "BEATING_REMNANT",
            "DEMON_TONGUE",
            "ORICHALCUM",
            "FAKE_ORICHALCUM",
            "PARRYING_SHIELD",
            "OBSIDIAN_VICE",
            "GOLD_PLATED_CABLES",
            "BONE_FLUTE",
            "STONE_CALENDAR",
            "CLOAK_CLASP",
            "RIPPLE_BASIN",
            "SCREAMING_FLAGON",
            "CHARONS_ASHES",
            "FIDDLE",
            "PAELS_EYE",
            "TUNING_FORK",
            "TOOLBOX",
            "HAPPY_FLOWER",
            "CROSSBOW",
            "BIG_MUSHROOM",
            "REPTILE_TRINKET",
        ] {
            howl_relics.insert(s.to_owned());
        }

        let mut auto_attacks: AHashSet<String> =
            CHARACTERS.iter().map(|c| format!("STRIKE_{c}")).collect();
        for s in [
            "TWIN_STRIKE",
            "BLUDGEON",
            "CLEAVE",
            "BACKSTAB",
            "DAGGER_SPRAY",
            "POMMEL_STRIKE",
            "SWEEPING_BEAM",
            "FLASH_OF_STEEL",
        ] {
            auto_attacks.insert(s.to_owned());
        }

        let mut auto_blocks: AHashSet<String> =
            CHARACTERS.iter().map(|c| format!("DEFEND_{c}")).collect();
        for s in [
            "LEAP",
            "IMPERVIOUS",
            "DEFLECT",
            "FINESSE",
            "BACKFLIP",
            "SHRUG_IT_OFF",
            "ESCAPE_PLAN",
            "SURVIVOR",
            "HOLOGRAM",
            "CLOAK_AND_DAGGER",
            "I_AM_INVINCIBLE",
        ] {
            auto_blocks.insert(s.to_owned());
        }

        let mut auto_utility: AHashSet<String> = card_steps
            .iter()
            .filter(|(_, steps)| steps.len() == 1 && steps[0] == "draw")
            .map(|(k, _)| k.clone())
            .collect();
        for name in &automatic_cards {
            if let Some(steps) = card_steps.get(name) {
                if steps.iter().any(|s| s == "attack") {
                    auto_attacks.insert(name.clone());
                }
                if steps.iter().any(|s| s == "block") {
                    auto_blocks.insert(name.clone());
                }
                if steps.len() == 1 && steps[0] == "energy" {
                    auto_utility.insert(name.clone());
                }
            }
        }

        let mut auto_cards: AHashSet<String> = AHashSet::new();
        auto_cards.extend(auto_attacks.iter().cloned());
        auto_cards.extend(auto_blocks.iter().cloned());
        auto_cards.extend(SHIV_GENERATORS.iter().map(|s| (*s).to_owned()));
        auto_cards.extend(auto_utility.iter().cloned());
        auto_cards.insert("SHIV".to_owned());

        Self {
            relics,
            unknown_victory,
            player_powers,
            foe_powers,
            direct_enemies,
            turn_enemies,
            turn_powers,
            turn_relics,
            turn_foe,
            attacks,
            block,
            draw,
            simple,
            card_steps,
            quiet_draw,
            quiet_discard,
            escape_draws,
            quiet_late_draw,
            howl_relics,
            auto_attacks,
            auto_blocks,
            auto_utility,
            auto_cards,
            displayed_attack_moves,
        }
    }
}

fn group_hits_unchanged(monster: &str, icons: &HashSet<String>) -> bool {
    if matches!(
        monster,
        "DECIMILLIPEDE_SEGMENT_FRONT"
            | "DECIMILLIPEDE_SEGMENT_MIDDLE"
            | "DECIMILLIPEDE_SEGMENT_BACK"
    ) {
        return (icons.len() == 2 && icons.contains("Attack") && icons.contains("Buff"))
            || (icons.len() == 2 && icons.contains("Attack") && icons.contains("Debuff"));
    }
    let expected: &[&str] = match monster {
        "TWO_TAILED_RAT"
        | "CORPSE_SLUG"
        | "SLITHERING_STRANGLER"
        | "SPECTRAL_KNIGHT"
        | "MAGI_KNIGHT" => &["Debuff"],
        "TOADPOLE"
        | "PHANTASMAL_GARDENER"
        | "CALCIFIED_CULTIST"
        | "DAMP_CULTIST"
        | "SPINY_TOAD"
        | "SCROLL_OF_BITING"
        | "EXOSKELETON"
        | "FLAIL_KNIGHT"
        | "ROCKET"
        | "CRUSHER"
        | "NIBBIT"
        | "BOWLBUG_NECTAR"
        | "TURRET_OPERATOR"
        | "ENTOMANCER"
        | "DEVOTED_SCULPTOR" => &["Buff"],
        "WRIGGLER" => &["Buff", "StatusCard"],
        "SNAPPING_JAXFRUIT" | "MYTE" | "LIVING_SHIELD" => &["Attack", "Buff"],
        "SHRINKER_BEETLE" => &["DebuffStrong"],
        "THE_LOST" => &["Debuff", "Buff"],
        "THE_FORGOTTEN" => &["Debuff", "Defend", "Buff"],
        _ => return false,
    };
    icons.len() == expected.len() && expected.iter().all(|s| icons.contains(*s))
}

#[derive(Clone, Copy, Debug)]
enum NumVal {
    Int(i64),
    Float(f64),
}

impl NumVal {
    #[inline]
    fn as_i64(self) -> Option<i64> {
        match self {
            NumVal::Int(i) => Some(i),
            NumVal::Float(f) => {
                if f.is_finite() && f.fract() == 0.0 {
                    Some(f as i64)
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    fn as_strict_int(self) -> Option<i64> {
        match self {
            NumVal::Int(i) => Some(i),
            NumVal::Float(_) => None,
        }
    }

    #[inline]
    fn as_f64(self) -> f64 {
        match self {
            NumVal::Int(i) => i as f64,
            NumVal::Float(f) => f,
        }
    }
}

fn num_of(row: &Map<String, Value>, key: &str) -> Option<NumVal> {
    if row
        .get("known_masks")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return None;
    }
    if row
        .get("applicable_masks")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return None;
    }
    let val = row.get(key)?;
    if let Some(m) = val.as_object() {
        if m.get("known").and_then(|v| v.as_bool()) == Some(false)
            || m.get("applicable").and_then(|v| v.as_bool()) == Some(false)
        {
            return None;
        }
        let inner = m.get("value")?;
        return val_to_num(inner);
    }
    val_to_num(val)
}

fn val_to_num(v: &Value) -> Option<NumVal> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(NumVal::Int(i))
            } else if let Some(u) = n.as_u64() {
                Some(NumVal::Int(u as i64))
            } else {
                n.as_f64().map(NumVal::Float)
            }
        }
        _ => None,
    }
}

#[inline]
fn num_i64(row: &Map<String, Value>, key: &str) -> Option<i64> {
    num_of(row, key).and_then(|n| n.as_i64())
}

#[inline]
fn num_strict_int(row: &Map<String, Value>, key: &str) -> Option<i64> {
    num_of(row, key).and_then(|n| n.as_strict_int())
}

#[inline]
fn num_f64(row: &Map<String, Value>, key: &str) -> Option<f64> {
    num_of(row, key).map(|n| n.as_f64())
}

#[inline]
fn stat_of(row: &Map<String, Value>, key: &str) -> Option<NumVal> {
    let stats = row.get("stats")?.as_object()?;
    num_of(stats, key)
}

#[inline]
fn stat_i64(row: &Map<String, Value>, key: &str) -> Option<i64> {
    stat_of(row, key).and_then(|n| n.as_i64())
}

#[inline]
fn stat_f64(row: &Map<String, Value>, key: &str) -> Option<f64> {
    stat_of(row, key).map(|n| n.as_f64())
}

#[inline]
fn local_id(row: &Map<String, Value>) -> &str {
    let cid = row.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
    match cid.split_once('.') {
        Some((_, rhs)) => rhs,
        None => "",
    }
}

fn has_keyword(card: &Map<String, Value>, kw: &str) -> bool {
    card.get("keywords")
        .and_then(|v| v.as_array())
        .map_or(false, |a| a.iter().any(|x| x.as_str() == Some(kw)))
}

fn is_truthy(val: Option<&Value>) -> bool {
    match val {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map_or(false, |f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

fn regular(card: &Map<String, Value>, end_in_hand: bool) -> bool {
    let ench_ok = match card.get("enchantment") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) if s.is_empty() => true,
        Some(Value::String(s)) => {
            PASSIVE_ENCHANTMENTS.contains(&s.as_str()) || PLAY_ENCHANTMENTS.contains(&s.as_str())
        }
        Some(v) => !is_truthy(Some(v)),
    };
    if !ench_ok {
        return false;
    }
    let aff_bad = match card.get("affliction") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s.is_empty() => false,
        Some(Value::String(s)) => {
            !(end_in_hand && matches!(s.as_str(), "AFFLICTION.HEXED" | "AFFLICTION.TAINTED"))
        }
        Some(v) => is_truthy(Some(v)),
    };
    if aff_bad {
        return false;
    }
    if is_truthy(card.get("replay_count")) || is_truthy(card.get("rider_effect")) {
        return false;
    }
    true
}

fn swift_draws(card: &Map<String, Value>) -> Option<i64> {
    if card.get("enchantment").and_then(|v| v.as_str()) != Some("ENCHANTMENT.SWIFT")
        || card.get("enchantment_status").and_then(|v| v.as_str()) == Some("Disabled")
    {
        return Some(0);
    }
    if card.get("enchantment_status").and_then(|v| v.as_str()) == Some("Normal") {
        return num_i64(card, "enchantment_amount");
    }
    None
}

fn quiet_discard(card: &Map<String, Value>, names: &AHashSet<String>) -> bool {
    names.contains(local_id(card)) && regular(card, false) && !has_keyword(card, "Sly")
}

fn incoming(intent: &Map<String, Value>) -> Option<Vec<i64>> {
    let icon = intent.get("intent").and_then(|v| v.as_str())?;
    match icon {
        "Attack" | "DeathBlow" => {
            let hit = num_i64(intent, "damage");
            let count = num_strict_int(intent, "hits");
            let total = num_i64(intent, "total_damage");
            if let (Some(h), Some(c)) = (hit, count) {
                if c >= 1 && (total.is_none() || total == Some(h * c)) {
                    return Some(vec![h; c as usize]);
                }
            }
            if let (Some(t), Some(1)) = (total, count) {
                return Some(vec![t]);
            }
            None
        }
        "Defend" | "Buff" | "Debuff" | "DebuffStrong" | "Stun" | "Sleep" | "StatusCard" => {
            Some(Vec::new())
        }
        _ => None,
    }
}

#[derive(Clone)]
struct CardItem {
    id: usize,
    ref_str: String,
    data: Map<String, Value>,
}

#[derive(Clone)]
struct PreviewPiles {
    hand: Vec<Arc<CardItem>>,
    draw: Vec<Arc<CardItem>>,
    discard: Vec<Arc<CardItem>>,
    memory: Option<Arc<Vec<Map<String, Value>>>>,
    prefix: Vec<Arc<CardItem>>,
    quiet_draw_count: usize,
    first_depleted: Option<Vec<String>>,
}

impl PreviewPiles {
    fn remove_from_hand(&self, card_id: usize) -> Self {
        let mut next = self.clone();
        next.hand.retain(|c| c.id != card_id);
        next
    }

    fn finish_play(&self, card: &Arc<CardItem>, next_id: &mut usize) -> Self {
        if card.data.get("card_type").and_then(|v| v.as_str()) == Some("Power")
            || is_truthy(card.data.get("exhaust_on_next_play"))
            || has_keyword(&card.data, "Exhaust")
        {
            return self.clone();
        }
        let mut next = self.clone();
        if card.data.get("enchantment").and_then(|v| v.as_str()) == Some("ENCHANTMENT.SWIFT") {
            let mut d = card.data.clone();
            d.insert("enchantment_status".into(), json!("Disabled"));
            let cid = *next_id;
            *next_id += 1;
            next.discard.push(Arc::new(CardItem {
                id: cid,
                ref_str: card.ref_str.clone(),
                data: d,
            }));
        } else {
            next.discard.push(Arc::clone(card));
        }
        next
    }
}

fn possible_top_cards(
    draw: &[Arc<CardItem>],
    memory: Option<&[Map<String, Value>]>,
    prefix: &[Arc<CardItem>],
) -> Vec<Arc<CardItem>> {
    let Some(mem) = memory else {
        return draw
            .iter()
            .filter(|c| !prefix.iter().any(|p| p.id == c.id))
            .cloned()
            .collect();
    };
    let mut facts: HashMap<&str, &Map<String, Value>> = HashMap::new();
    for f in mem {
        if f.get("entity_type").and_then(|v| v.as_str()) == Some("known_draw_position")
            && is_truthy(f.get("known"))
        {
            if let Some(o) = f.get("owner_ref").and_then(|v| v.as_str()) {
                facts.insert(o, f);
            }
        }
    }
    let mut consumed: HashMap<&str, usize> = HashMap::new();
    for (i, card) in prefix.iter().enumerate() {
        consumed.insert(card.ref_str.as_str(), i);
    }
    let mut intervals: Vec<(i64, i64)> = Vec::new();
    let mut remaining: Vec<Arc<CardItem>> = Vec::new();
    let n_draw = draw.len() as i64;
    for card in draw {
        let (fact, is_fact) = match facts.get(card.ref_str.as_str()) {
            Some(&f) => (f, true),
            None => (&card.data, false),
        };
        let exact = if is_fact {
            num_of(fact, "position")
        } else {
            None
        };
        let lo_raw = num_of(fact, "min_position").or(exact);
        let hi_raw = num_of(fact, "max_position").or(exact);
        let lo = match lo_raw {
            Some(v) => match v.as_strict_int() {
                Some(i) => i,
                None => return Vec::new(),
            },
            None => 0,
        };
        let hi = match hi_raw {
            Some(v) => match v.as_strict_int() {
                Some(i) => i,
                None => return Vec::new(),
            },
            None => n_draw - 1,
        };
        if !(0 <= lo && lo <= hi && hi < n_draw) {
            return Vec::new();
        }
        if let Some(&pos) = consumed.get(card.ref_str.as_str()) {
            let p = pos as i64;
            if !(lo <= p && p <= hi) {
                return Vec::new();
            }
            continue;
        }
        let plen = prefix.len() as i64;
        let lo2 = (lo - plen).max(0);
        let hi2 = hi - plen;
        if hi2 < lo2 {
            return Vec::new();
        }
        remaining.push(Arc::clone(card));
        intervals.push((lo2, hi2));
    }
    let full = (0i64, remaining.len() as i64 - 1);
    if intervals.iter().all(|&w| w == full) {
        return remaining;
    }
    let mut feasible: HashMap<(i64, i64), bool> = HashMap::new();
    for (cand, &window) in intervals.iter().enumerate() {
        if window.0 != 0 || feasible.contains_key(&window) {
            continue;
        }
        let mut others: Vec<(i64, i64)> = intervals
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != cand)
            .map(|(_, &w)| w)
            .collect();
        others.sort_unstable();
        let mut deadlines: BinaryHeap<Reverse<i64>> = BinaryHeap::new();
        let mut idx = 0usize;
        let mut ok = true;
        for pos in 1..remaining.len() as i64 {
            while idx < others.len() && others[idx].0 <= pos {
                deadlines.push(Reverse(others[idx].1));
                idx += 1;
            }
            match deadlines.pop() {
                Some(Reverse(d)) if d >= pos => {}
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        feasible.insert(window, ok);
    }
    remaining
        .into_iter()
        .zip(intervals)
        .filter(|(_, w)| feasible.get(w).copied().unwrap_or(false))
        .map(|(c, _)| c)
        .collect()
}

fn draw_options(
    piles: &PreviewPiles,
    count: usize,
    allowed: &AHashSet<String>,
) -> Result<Vec<(PreviewPiles, Vec<Arc<CardItem>>, f64)>, ()> {
    if count == 0 || piles.hand.len() >= 10 {
        return Ok(vec![(piles.clone(), Vec::new(), 1.0)]);
    }
    let mut cur = piles.clone();
    if cur.prefix.len() == cur.draw.len() {
        if cur.discard.is_empty() {
            return Ok(vec![(cur, Vec::new(), 1.0)]);
        }
        let depleted = cur
            .first_depleted
            .clone()
            .unwrap_or_else(|| cur.prefix.iter().map(|c| c.ref_str.clone()).collect());
        cur.draw = std::mem::take(&mut cur.discard);
        cur.memory = None;
        cur.prefix.clear();
        cur.first_depleted = Some(depleted);
    }
    let tops = possible_top_cards(&cur.draw, cur.memory.as_deref().map(Vec::as_slice), &cur.prefix);
    if tops.is_empty() {
        return Err(());
    }
    let n_tops = tops.len() as f64;
    let mut out = Vec::new();
    for top in tops {
        if !regular(&top.data, false) || !allowed.contains(local_id(&top.data)) {
            return Err(());
        }
        let mut child = cur.clone();
        child.hand.push(Arc::clone(&top));
        child.prefix.push(Arc::clone(&top));
        for (final_p, later, w) in draw_options(&child, count - 1, allowed)? {
            let mut drawn = Vec::with_capacity(1 + later.len());
            drawn.push(Arc::clone(&top));
            drawn.extend(later);
            out.push((final_p, drawn, w / n_tops));
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FoeState {
    hp: Option<i64>,
    block: Option<i64>,
    slippery: i64,
    cap: Option<i64>, // Some(INF) means float('inf'); None means unknown
    intangible: i64,
    stock: i64,
    buffer: i64,
}

impl FoeState {
    fn has_none(&self) -> bool {
        self.hp.is_none() || self.block.is_none() || self.cap.is_none()
    }
}

fn hit_foe(state: &mut FoeState, mut amount: i64, bypass: bool) -> i64 {
    if state.intangible != 0 {
        amount = amount.min(1);
    }
    let blk = state.block.unwrap_or(0);
    let absorbed = if bypass { 0 } else { amount.min(blk) };
    state.block = Some(blk - absorbed);
    let cap = state.cap.unwrap_or(INF);
    let mut dealt = (amount - absorbed).min(cap);
    if dealt != 0 && state.buffer != 0 {
        state.buffer -= 1;
        return 0;
    }
    if dealt != 0 && state.slippery != 0 {
        dealt = dealt.min(1);
        state.slippery -= 1;
    }
    if cap < INF {
        state.cap = Some(cap - dealt);
    }
    let hp = state.hp.unwrap_or(0);
    state.hp = Some((hp - dealt).max(0));
    dealt
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Vitals {
    hp: i64,
    max_hp: Option<i64>,
    block: i64,
    wuppy: i64,
    osty: i64,
    buffer: i64,
    fairies: i64,
    loss_left: i64, // INF means unlimited
    tongue_ready: bool,
    chip_ready: Option<bool>,
    clay_ready: bool,
}

#[derive(Clone, Debug)]
struct EndOutcome {
    end_hp: Option<i64>,
    end_hp_loss: Option<i64>,
    end_block_before_attacks: Option<i64>,
    end_hp_min: Option<i64>,
    end_hp_max: Option<i64>,
    end_hp_mean: Option<f64>,
}

impl EndOutcome {
    fn empty() -> Self {
        Self {
            end_hp: None,
            end_hp_loss: None,
            end_block_before_attacks: None,
            end_hp_min: None,
            end_hp_max: None,
            end_hp_mean: None,
        }
    }

    fn to_map(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert(
            "end_hp".into(),
            self.end_hp.map_or(Value::Null, |v| json!(v)),
        );
        m.insert(
            "end_hp_loss".into(),
            self.end_hp_loss.map_or(Value::Null, |v| json!(v)),
        );
        m.insert(
            "end_block_before_attacks".into(),
            self.end_block_before_attacks
                .map_or(Value::Null, |v| json!(v)),
        );
        m.insert(
            "end_hp_min".into(),
            self.end_hp_min.map_or(Value::Null, |v| json!(v)),
        );
        m.insert(
            "end_hp_max".into(),
            self.end_hp_max.map_or(Value::Null, |v| json!(v)),
        );
        m.insert(
            "end_hp_mean".into(),
            match self.end_hp_mean {
                None => Value::Null,
                Some(v) => {
                    if v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
                        json!(v as i64)
                    } else {
                        json!(v)
                    }
                }
            },
        );
        m
    }
}

#[derive(Clone, Debug)]
enum TurnEvent {
    Unknown,
    GainBlock(i64),
    RandomEnemy(Option<i64>),
    AllEnemies(Option<i64>),
    LightningOrb(Option<i64>),
    LightningEvoke(i64),
    GlassOrb(Option<i64>),
    DarkOrb(i64),
    #[allow(dead_code)]
    PlasmaOrb,
    AutoOne(Vec<(i64, i64)>),
    AutoAll(Vec<(i64, i64)>),
    Howl(Vec<i64>),
    Hurt(Option<i64>),
    LoseHp(Option<i64>),
    Constrict(i64),
    PlayerDoom(i64),
    Parry { block: Option<i64>, damage: Option<i64> },
    EnemyTurn,
    ExtraTurn,
    CheckEnemyDefenses,
    ClayRetaliation(i64),
    NextTurnHpLoss(Option<i64>),
    ChipDamageBound(i64),
    ChipPulse(Box<TurnEvent>),
}

fn fsum(vals: &[f64]) -> f64 {
    // Shewchuk / compensated sum matching Python math.fsum closely enough for f32 encoding
    let mut partials: Vec<f64> = Vec::new();
    for &x_in in vals {
        let mut x = x_in;
        let mut i = 0usize;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials.truncate(i);
        partials.push(x);
    }
    partials.into_iter().sum()
}

fn permutations_usize(n: usize) -> Vec<Vec<usize>> {
    let mut base: Vec<usize> = (0..n).collect();
    let mut out = Vec::new();
    fn rec(arr: &mut [usize], start: usize, out: &mut Vec<Vec<usize>>) {
        if start == arr.len() {
            out.push(arr.to_vec());
            return;
        }
        for i in start..arr.len() {
            arr.swap(start, i);
            rec(arr, start + 1, out);
            arr.swap(start, i);
        }
    }
    rec(&mut base, 0, &mut out);
    out
}

fn factorial_f64(n: usize) -> f64 {
    let mut r = 1.0f64;
    for i in 2..=n {
        r *= i as f64;
    }
    r
}

pub fn compute(
    assets: &EncAssets,
    phase: &str,
    entities_slice: &[Map<String, Value>],
    extra_intents: &[Map<String, Value>],
    memory_slice: &[Map<String, Value>],
    selection: Option<&Map<String, Value>>,
    bank_in: &[Map<String, Value>],
) -> (Map<String, Value>, Vec<Map<String, Value>>) {
    let cat = &assets.turn_preview;

    // Strip any derived fields from bank
    let bank: Vec<Map<String, Value>> = bank_in
        .iter()
        .map(|a| {
            if a.keys().any(|k| is_derived_field(k)) {
                a.iter()
                    .filter(|(k, _)| !is_derived_field(k))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            } else {
                a.clone()
            }
        })
        .collect();

    let mut by_type: HashMap<&str, Vec<&Map<String, Value>>> = HashMap::new();
    for m in entities_slice {
        let et = m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        by_type.entry(et).or_default().push(m);
    }
    for m in extra_intents {
        let et = m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        by_type.entry(et).or_default().push(m);
    }
    let players = by_type.get("player").map(Vec::as_slice).unwrap_or(&[]);
    let raw_enemies = by_type.get("enemy").map(Vec::as_slice).unwrap_or(&[]);
    if players.is_empty() || raw_enemies.is_empty() {
        return (Map::new(), bank);
    }
    let player = players[0];
    let player_ref = player.get("ref").and_then(|v| v.as_str()).unwrap_or("");

    // Living enemies preserving insertion order
    let mut enemies_order: Vec<String> = Vec::new();
    let mut enemies: HashMap<String, &Map<String, Value>> = HashMap::new();
    for &e in raw_enemies {
        if num_f64(e, "hp") == Some(0.0) {
            continue;
        }
        let r = e.get("ref").and_then(|v| v.as_str()).unwrap_or("").to_owned();
        if !enemies.contains_key(&r) {
            enemies_order.push(r.clone());
        }
        enemies.insert(r, e);
    }

    let mut powers: HashMap<String, HashMap<String, Option<i64>>> = HashMap::new();
    let mut power_rows: HashMap<String, HashMap<String, &Map<String, Value>>> = HashMap::new();
    let mut own_rows: Vec<&Map<String, Value>> = Vec::new();
    for &p in by_type.get("power").map(Vec::as_slice).unwrap_or(&[]) {
        let owner = p.get("owner_ref").and_then(|v| v.as_str()).unwrap_or("").to_owned();
        let lname = local_id(p).to_owned();
        if owner == player_ref {
            own_rows.push(p);
        }
        powers
            .entry(owner.clone())
            .or_default()
            .insert(lname.clone(), num_i64(p, "stacks"));
        power_rows.entry(owner).or_default().insert(lname, p);
    }
    let empty_pow_map: HashMap<String, Option<i64>> = HashMap::new();
    let own_opt = powers.get(player_ref).unwrap_or(&empty_pow_map);

    // Relics preserving insertion order (like Python dict)
    let mut relics_order: Vec<String> = Vec::new();
    let mut relics: HashMap<String, &Map<String, Value>> = HashMap::new();
    for &r in by_type.get("relic").map(Vec::as_slice).unwrap_or(&[]) {
        if r.get("owner_ref").and_then(|v| v.as_str()) == Some(player_ref)
            && r.get("relic_status").and_then(|v| v.as_str()) != Some("Disabled")
            && !is_truthy(r.get("is_melted"))
        {
            let lname = local_id(r).to_owned();
            if !relics.contains_key(&lname) {
                relics_order.push(lname.clone());
            }
            relics.insert(lname, r);
        }
    }

    let mut next_card_id: usize = 1;
    let mut make_card = |m: &Map<String, Value>| -> Arc<CardItem> {
        let id = next_card_id;
        next_card_id += 1;
        Arc::new(CardItem {
            id,
            ref_str: m.get("ref").and_then(|v| v.as_str()).unwrap_or("").to_owned(),
            data: m.clone(),
        })
    };

    let raw_cards = by_type.get("card").map(Vec::as_slice).unwrap_or(&[]);
    let mut hand_order: Vec<Arc<CardItem>> = Vec::new();
    let mut hand_by_ref: HashMap<String, Arc<CardItem>> = HashMap::new();
    let mut discard_order: Vec<Arc<CardItem>> = Vec::new();
    let mut discard_by_ref: HashMap<String, Arc<CardItem>> = HashMap::new();
    let mut draw_pile: Vec<Arc<CardItem>> = Vec::new();
    let mut pool_cards: Vec<Arc<CardItem>> = Vec::new();
    let mut play_cards: Vec<&Map<String, Value>> = Vec::new();
    let mut howls: Vec<&Map<String, Value>> = Vec::new();

    for &c in raw_cards {
        let zone = c.get("zone").and_then(|v| v.as_str()).unwrap_or("");
        match zone {
            "hand" => {
                let item = make_card(c);
                hand_by_ref.insert(item.ref_str.clone(), Arc::clone(&item));
                hand_order.push(item);
            }
            "discard_pile" => {
                let item = make_card(c);
                discard_by_ref.insert(item.ref_str.clone(), Arc::clone(&item));
                discard_order.push(Arc::clone(&item));
                pool_cards.push(item);
            }
            "draw_pile" => {
                let item = make_card(c);
                draw_pile.push(Arc::clone(&item));
                pool_cards.push(item);
            }
            "play" => play_cards.push(c),
            "exhaust_pile" => {
                if local_id(c) == "HOWL_FROM_BEYOND" {
                    howls.push(c);
                }
            }
            _ => {}
        }
    }

    let can_draw_on_play = !own_opt.contains_key("NO_DRAW_POWER") && !relics.contains_key("FIDDLE");
    let selecting = phase == "card_select";
    let mut active_card: Option<Arc<CardItem>> = None;
    let mut choices: &HashMap<String, Arc<CardItem>> = &hand_by_ref;
    if selecting {
        let min_tot = selection
            .and_then(|s| s.get("min_total"))
            .and_then(|v| v.as_i64());
        let max_tot = selection
            .and_then(|s| s.get("max_total"))
            .and_then(|v| v.as_i64());
        if play_cards.len() != 1
            || !regular(play_cards[0], false)
            || (min_tot, max_tot) != (Some(1), Some(1))
        {
            return (Map::new(), bank);
        }
        let ac = make_card(play_cards[0]);
        let op = selection
            .and_then(|s| s.get("operation"))
            .and_then(|v| v.as_str());
        let src = selection
            .and_then(|s| s.get("source"))
            .and_then(|v| v.as_str());
        let dst = selection
            .and_then(|s| s.get("destination"))
            .and_then(|v| v.as_str());
        if local_id(&ac.data) == "SURVIVOR" && op == Some("discard") && src == Some("hand") {
            choices = &hand_by_ref;
        } else if local_id(&ac.data) == "HOLOGRAM"
            && op == Some("move")
            && src == Some("discard_pile")
            && dst == Some("hand")
        {
            choices = &discard_by_ref;
        } else {
            return (Map::new(), bank);
        }
        active_card = Some(ac);
    }

    let hp_opt = num_i64(player, "hp");
    let block_opt = num_i64(player, "block");
    let energy_opt = num_i64(player, "energy");

    let visible_hp = |r: &str| -> bool {
        let foe = enemies[r];
        let display = foe
            .get("hp_display")
            .and_then(|v| v.as_str())
            .unwrap_or("Normal");
        display == "Normal"
            || (display == "InfiniteWithNumbers"
                && powers
                    .get(r)
                    .map_or(false, |m| m.contains_key("HARDENED_SHELL_POWER")))
    };

    let foe_state = |r: &str| -> FoeState {
        let foe = enemies[r];
        let pm = powers.get(r);
        let shell = power_rows
            .get(r)
            .and_then(|m| m.get("HARDENED_SHELL_POWER"))
            .copied();
        let cap = match shell {
            Some(s) => num_i64(s, "counter"),
            None => Some(INF),
        };
        let get_p = |k: &str| -> i64 { pm.and_then(|m| m.get(k)).and_then(|v| *v).unwrap_or(0) };
        FoeState {
            hp: num_i64(foe, "hp"),
            block: num_i64(foe, "block"),
            slippery: get_p("SLIPPERY_POWER"),
            cap,
            intangible: get_p("INTANGIBLE_POWER"),
            stock: get_p("STOCK_POWER"),
            buffer: get_p("BUFFER_POWER"),
        }
    };

    let mut healthy = hp_opt.is_some()
        && block_opt.is_some()
        && relics.keys().all(|k| cat.turn_relics.contains(k))
        && own_opt.keys().all(|k| cat.turn_powers.contains(k))
        && own_opt.values().all(|v| v.is_some())
        && enemies.keys().all(|r| {
            let pm = powers.get(r);
            let p_ok = pm.map_or(true, |m| {
                m.keys().all(|k| cat.turn_foe.contains(k)) && m.values().all(|v| v.is_some())
            });
            p_ok && visible_hp(r)
        });

    let mut guard_osty = 0i64;
    let mut guard_wuppy = 0i64;
    for &pet in by_type.get("summon").map(Vec::as_slice).unwrap_or(&[]) {
        let name = pet.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
        let pref = pet.get("ref").and_then(|v| v.as_str()).unwrap_or("");
        let pet_p = powers.get(pref);
        if name == "MONSTER.BYRDINE_MONSTER" && pet_p.map_or(true, |m| m.is_empty()) {
            continue;
        }
        let n = num_i64(pet, "hp");
        let expected = match name {
            "MONSTER.OSTY" => Some("DIE_FOR_YOU_POWER"),
            "MONSTER.WUPPY" => Some("WUPPYS_LOYALTY_POWER"),
            _ => None,
        };
        let pow_ok = match (expected, n) {
            (Some(exp), Some(nv)) => {
                if nv > 0 {
                    pet_p.map_or(false, |m| m.len() == 1 && m.contains_key(exp))
                } else {
                    true
                }
            }
            _ => false,
        };
        if !pow_ok {
            healthy = false;
        } else if let Some(nv) = n {
            if name == "MONSTER.OSTY" {
                guard_osty += nv;
            } else if name == "MONSTER.WUPPY" {
                guard_wuppy += nv;
            }
        }
    }

    let own_get = |k: &str| -> i64 { own_opt.get(k).and_then(|v| *v).unwrap_or(0) };

    let mut icons: HashMap<String, HashSet<String>> = HashMap::new();
    let mut hits: HashMap<String, Vec<i64>> = HashMap::new();
    for &intent in by_type.get("intent").map(Vec::as_slice).unwrap_or(&[]) {
        let owner = intent
            .get("owner_ref")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !enemies.contains_key(owner) {
            continue;
        }
        let icon_str = intent.get("intent").and_then(|v| v.as_str()).unwrap_or("");
        icons
            .entry(owner.to_owned())
            .or_default()
            .insert(icon_str.to_owned());
        let mut shown = incoming(intent);
        if icon_str == "CardDebuff"
            && matches!(local_id(enemies[owner]), "THIEVING_HOPPER" | "QUEEN")
        {
            shown = Some(Vec::new());
        }
        if shown.is_none() {
            let total = num_i64(intent, "total_damage");
            if matches!(icon_str, "Attack" | "DeathBlow")
                && total.is_some()
                && own_get("BUFFER_POWER") == 0
                && own_get("INTANGIBLE_POWER") == 0
                && !relics.contains_key("TUNGSTEN_ROD")
            {
                shown = Some(vec![total.unwrap()]);
            } else {
                healthy = false;
                continue;
            }
        }
        hits.entry(owner.to_owned())
            .or_default()
            .extend(shown.unwrap());
    }

    if !enemies.keys().all(|r| hits.contains_key(r)) {
        healthy = false;
    }
    for (r, &e) in &enemies {
        let lname = local_id(e);
        if !cat.turn_enemies.contains(lname) {
            let mut sorted_ic: Vec<String> = icons
                .get(r)
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            sorted_ic.sort();
            let ok = cat
                .displayed_attack_moves
                .get(lname)
                .map_or(false, |exp| exp == &sorted_ic);
            if !ok {
                healthy = false;
            }
        }
    }
    for &e in raw_enemies {
        if num_f64(e, "hp") == Some(0.0) {
            let r = e.get("ref").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(pm) = powers.get(r) {
                if REPLACING_FOES.iter().any(|&k| pm.contains_key(k)) {
                    healthy = false;
                }
            }
        }
    }

    let hand_order_known = hand_order
        .iter()
        .all(|c| num_strict_int(&c.data, "position").is_some());
    if hand_order_known {
        hand_order.sort_by_key(|c| num_strict_int(&c.data, "position").unwrap_or(0));
    }

    let mem_vec: Vec<Map<String, Value>> = memory_slice.to_vec();
    let piles_now = PreviewPiles {
        hand: hand_order,
        draw: draw_pile.clone(),
        discard: discard_order,
        memory: Some(Arc::new(mem_vec)),
        prefix: Vec::new(),
        quiet_draw_count: 0,
        first_depleted: None,
    };

    let auto_powers: Vec<&Map<String, Value>> = own_rows
        .iter()
        .copied()
        .filter(|p| matches!(local_id(p), "SIMPLETON_POWER" | "STAMPEDE_POWER"))
        .collect();

    let mut curse_caster: Option<String> = None;
    for (r, shown) in &icons {
        let lname = local_id(enemies[r]);
        if lname == "QUEEN" && (shown.contains("Buff") || shown.contains("Debuff")) {
            let pos = num_f64(enemies[r], "position");
            let all_before = enemies.iter().all(|(or, &oe)| {
                or == r
                    || (pos.is_some()
                        && num_f64(oe, "position").is_some_and(|op| op < pos.unwrap()))
            });
            if !all_before {
                healthy = false;
            }
            continue;
        }
        if lname == "KNOWLEDGE_DEMON" && shown.len() == 1 && shown.contains("Debuff") {
            curse_caster = Some(r.clone());
        }
        if enemies.len() > 1
            && (shown.contains("Buff")
                || shown.contains("Debuff")
                || shown.contains("DebuffStrong"))
            && !group_hits_unchanged(lname, shown)
        {
            healthy = false;
        }
    }

    let on_play_hooks = ON_PLAY_POWERS.iter().any(|&k| own_opt.contains_key(k))
        || relics.contains_key("RAINBOW_RING")
        || enemies.keys().any(|r| {
            powers.get(r).map_or(false, |m| {
                FOE_ON_PLAY.iter().any(|&k| m.contains_key(k)) || m.contains_key("FLUTTER_POWER")
            })
        });
    if on_play_hooks
        && (active_card.is_some()
            || !auto_powers.is_empty()
            || !howls.is_empty()
            || draw_pile.iter().any(|c| local_id(&c.data) == "I_AM_INVINCIBLE"))
    {
        healthy = false;
    }
    if relics.contains_key("CROSSBOW")
        && own_opt.contains_key("PILLAR_OF_CREATION_POWER")
        && own_opt.contains_key("JUGGERNAUT_POWER")
    {
        healthy = false;
    }
    let player_turn = num_i64(player, "player_turn_number");
    let player_round = num_i64(player, "round");
    if own_get("JUGGERNAUT_POWER") != 0
        && (relics.contains_key("HORN_CLEAT") || relics.contains_key("CAPTAINS_WHEEL"))
        && player_turn.is_none()
        && matches!(player_round, None | Some(1) | Some(2))
    {
        healthy = false;
    }
    if own_get("JUGGERNAUT_POWER") != 0
        && (relics.contains_key("SAI") || own_get("COOLANT_POWER") != 0)
        && (own_opt.contains_key("LIGHTNING_ROD_POWER")
            || own_opt.contains_key("INFERNO_POWER")
            || own_opt.contains_key("CRIMSON_MANTLE_POWER")
            || own_opt.contains_key("LOOP_POWER")
            || relics.contains_key("EMOTION_CHIP"))
    {
        healthy = false;
    }

    let mut enemy_refs: Vec<String> = enemies_order;
    if enemy_refs.len() > 1
        && enemy_refs
            .iter()
            .all(|r| num_strict_int(enemies[r], "position").is_some())
    {
        enemy_refs.sort_by_key(|r| num_strict_int(enemies[r], "position").unwrap_or(0));
    }
    let primary: Vec<usize> = enemy_refs
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            let pm = powers.get(r.as_str());
            let is_minion = pm.map_or(false, |m| m.contains_key("MINION_POWER"));
            let has_replace = pm.map_or(false, |m| {
                m.contains_key("INFESTED_POWER")
                    || m.contains_key("ADAPTABLE_POWER")
                    || m.contains_key("STOCK_POWER")
            });
            !is_minion || has_replace
        })
        .map(|(i, _)| i)
        .collect();

    let limit = num_i64(player, "max_hp");
    let rod = if let Some(&r) = relics.get("TUNGSTEN_ROD") {
        stat_i64(r, "HpLossReduction")
    } else {
        Some(0)
    };
    let remnant = relics.get("BEATING_REMNANT").copied();
    let loss_left_opt = match remnant {
        Some(r) => num_i64(r, "remaining"),
        None => Some(INF),
    };
    let loss_cap_opt = match remnant {
        Some(r) => stat_i64(r, "MaxHpLoss"),
        None => Some(INF),
    };
    let tongue = relics.get("DEMON_TONGUE").copied();
    let tongue_ready_opt = match tongue {
        Some(r) => num_i64(r, "remaining"),
        None => Some(0),
    };
    let chip = relics.get("EMOTION_CHIP").copied();
    let mut chip_ready: Option<bool> = Some(false);
    if let Some(c) = chip {
        let cnt = num_i64(player, "unblocked_hits_this_turn");
        chip_ready = cnt.map(|v| v != 0);
        if is_truthy(player.get("lost_hp_this_turn"))
            || c.get("relic_status").and_then(|v| v.as_str()) == Some("Active")
        {
            chip_ready = Some(true);
        }
    }
    if loss_left_opt.is_none() || loss_cap_opt.is_none() || tongue_ready_opt.is_none() {
        healthy = false;
    }
    let rod_first = relics_order
        .iter()
        .find(|n| matches!(n.as_str(), "TUNGSTEN_ROD" | "BEATING_REMNANT"))
        .map(String::as_str)
        != Some("BEATING_REMNANT");

    let mut orbs: Vec<&Map<String, Value>> = by_type.get("orb").cloned().unwrap_or_default();
    if orbs.len() > 1 && orbs.iter().all(|o| num_strict_int(o, "position").is_some()) {
        orbs.sort_by_key(|o| num_strict_int(o, "position").unwrap_or(0));
    }

    let ascension = num_i64(player, "ascension");
    let fairies = by_type
        .get("potion")
        .map_or(0i64, |ps| {
            ps.iter()
                .filter(|p| local_id(p) == "FAIRY_IN_A_BOTTLE")
                .count() as i64
        });

    // Helper closures & context struct for the simulation phase
    struct Ctx<'a> {
        cat: &'a TurnPreviewCatalog,
        player: &'a Map<String, Value>,
        player_ref: &'a str,
        hp: i64,
        block: i64,
        limit: Option<i64>,
        ascension: Option<i64>,
        healthy: bool,
        enemies: &'a HashMap<String, &'a Map<String, Value>>,
        enemy_refs: &'a [String],
        primary: &'a [usize],
        powers: &'a HashMap<String, HashMap<String, Option<i64>>>,
        power_rows: &'a HashMap<String, HashMap<String, &'a Map<String, Value>>>,
        own_opt: &'a HashMap<String, Option<i64>>,
        own_rows: &'a [&'a Map<String, Value>],
        relics: &'a HashMap<String, &'a Map<String, Value>>,
        relics_order: &'a [String],
        orbs: &'a [&'a Map<String, Value>],
        orb_slots: &'a [&'a Map<String, Value>],
        icons: &'a HashMap<String, HashSet<String>>,
        hits: &'a HashMap<String, Vec<i64>>,
        howls: &'a [&'a Map<String, Value>],
        auto_powers: &'a [&'a Map<String, Value>],
        active_card: Option<&'a Arc<CardItem>>,
        pool_cards: &'a [Arc<CardItem>],
        can_draw_on_play: bool,
        hand_order_known: bool,
        curse_caster: Option<&'a str>,
        player_turn: Option<i64>,
        guard_wuppy: i64,
        guard_osty: i64,
        fairies: i64,
        rod: Option<i64>,
        rod_first: bool,
        loss_left: i64,
        loss_cap: i64,
        tongue: bool,
        tongue_ready: bool,
        chip: bool,
        chip_ready: Option<bool>,
    }

    impl<'a> Ctx<'a> {
        #[inline]
        fn own_get(&self, k: &str) -> i64 {
            self.own_opt.get(k).and_then(|v| *v).unwrap_or(0)
        }

        #[inline]
        fn foe_get(&self, r: &str, k: &str) -> i64 {
            self.powers
                .get(r)
                .and_then(|m| m.get(k))
                .and_then(|v| *v)
                .unwrap_or(0)
        }

        #[inline]
        fn foe_has(&self, r: &str, k: &str) -> bool {
            self.powers.get(r).map_or(false, |m| m.contains_key(k))
        }

        fn battle_over(&self, states: &[FoeState]) -> bool {
            self.primary.iter().all(|&i| states[i].hp == Some(0))
        }

        fn replaced(&self, r: &str, state: &FoeState) -> bool {
            state.stock != self.foe_get(r, "STOCK_POWER")
        }

        fn defenses_known(&self, r: &str) -> bool {
            let empty = HashSet::new();
            let shown = self.icons.get(r).unwrap_or(&empty);
            let name = local_id(self.enemies[r]);
            !self.foe_has(r, "PLATING_POWER")
                && !(name == "THE_FORGOTTEN" && shown.contains("Defend"))
                && !(name == "TURRET_OPERATOR"
                    && self
                        .enemies
                        .keys()
                        .any(|er| self.foe_has(er, "RAMPART_POWER")))
                && (shown
                    .iter()
                    .all(|s| matches!(s.as_str(), "Attack" | "DeathBlow" | "Stun" | "Sleep"))
                    || group_hits_unchanged(name, shown)
                    || matches!(name, "SLUDGE_SPINNER" | "BYGONE_EFFIGY" | "QUEEN" | "AXEBOT"))
        }

        fn victory(&self, mut vit: i64, mut limit: Option<i64>) -> EndOutcome {
            if !self.healthy
                || vit <= 0
                || self
                    .relics
                    .keys()
                    .any(|k| self.cat.unknown_victory.contains(k))
            {
                return EndOutcome::empty();
            }
            if let Some(&r) = self.relics.get("CHOSEN_CHEESE") {
                let (Some(gain), Some(lim)) = (stat_i64(r, "MaxHp"), limit) else {
                    return EndOutcome::empty();
                };
                let nlim = lim + gain;
                limit = Some(nlim);
                vit = nlim.min(vit + gain);
            }
            for name in ["MEAT_ON_THE_BONE", "BURNING_BLOOD", "BLACK_BLOOD"] {
                let Some(&r) = self.relics.get(name) else {
                    continue;
                };
                let (Some(lim), Some(heal)) = (limit, stat_i64(r, "Heal")) else {
                    return EndOutcome::empty();
                };
                if name == "MEAT_ON_THE_BONE" {
                    let Some(thresh) = stat_i64(r, "HpThreshold") else {
                        return EndOutcome::empty();
                    };
                    if vit > (lim * thresh).div_euclid(100) {
                        continue;
                    }
                }
                vit = lim.min(vit + heal);
            }
            EndOutcome {
                end_hp: Some(vit),
                end_hp_loss: Some(self.hp - vit),
                end_block_before_attacks: None,
                end_hp_min: Some(vit),
                end_hp_max: Some(vit),
                end_hp_mean: Some(vit as f64),
            }
        }

        fn fixed_hp(&self, vit: i64, before: Option<i64>) -> EndOutcome {
            EndOutcome {
                end_hp: Some(vit),
                end_hp_loss: Some(self.hp - vit),
                end_block_before_attacks: before,
                end_hp_min: Some(vit),
                end_hp_max: Some(vit),
                end_hp_mean: Some(vit as f64),
            }
        }

        fn instant_death(&self, mut vitals: Vitals) -> Result<Vitals, ()> {
            if vitals.fairies != 0 {
                let mhp = vitals.max_hp.ok_or(())?;
                vitals.hp = 1.max((mhp * 3).div_euclid(10));
                vitals.fairies -= 1;
                Ok(vitals)
            } else {
                vitals.hp = 0;
                Ok(vitals)
            }
        }

        fn hurt(
            &self,
            vitals: Vitals,
            mut damage: i64,
            bypass: bool,
            attack: bool,
            next_turn: bool,
            previous_turn: bool,
        ) -> Result<(Vitals, i64), ()> {
            let mut v = vitals;
            if self.own_get("INTANGIBLE_POWER") > if next_turn { 1 } else { 0 } {
                damage = damage.min(1);
            }
            if attack {
                let absorbed = damage.min(v.wuppy);
                v.wuppy -= absorbed;
                damage -= absorbed;
            }
            if !bypass {
                let absorbed = damage.min(v.block);
                v.block -= absorbed;
                damage -= absorbed;
            }
            if attack {
                let absorbed = damage.min(v.osty);
                v.osty -= absorbed;
                damage -= absorbed;
            }
            let rod = self.rod.ok_or(())?;
            damage = if self.rod_first {
                v.loss_left.min((damage - rod).max(0))
            } else {
                (v.loss_left.min(damage) - rod).max(0)
            };
            if damage != 0 && v.buffer != 0 {
                v.buffer -= 1;
                damage = 0;
            }
            v.hp = (v.hp - damage).max(0);
            if v.hp != 0 && damage != 0 {
                if v.loss_left < INF {
                    v.loss_left -= damage;
                }
                if v.tongue_ready && !attack {
                    v.hp += damage;
                    v.tongue_ready = false;
                }
            } else if v.hp == 0 && v.fairies != 0 {
                let mhp = v.max_hp.ok_or(())?;
                v.hp = 1.max((mhp * 3).div_euclid(10));
                v.fairies -= 1;
            }
            if self.chip
                && previous_turn
                && (damage != 0 || bypass || vitals.block == 0 || vitals.osty > v.osty)
            {
                v.chip_ready = Some(true);
            }
            if previous_turn && damage != 0 && self.relics.contains_key("SELF_FORMING_CLAY") {
                v.clay_ready = true;
            }
            Ok((v, damage))
        }

        fn check_enemy_death(&self, r: &str) -> Result<(), ()> {
            let lname = local_id(self.enemies[r]);
            if (lname == "MAGI_KNIGHT" && self.own_opt.contains_key("DAMPEN_POWER"))
                || (lname == "SPECTRAL_KNIGHT" && self.own_opt.contains_key("HEX_POWER"))
                || ((!self.auto_powers.is_empty() || !self.howls.is_empty())
                    && (self.foe_has(r, "POSSESS_STRENGTH_POWER")
                        || self.foe_has(r, "POSSESS_SPEED_POWER")))
                || self.powers.get(r).map_or(false, |m| {
                    REPLACING_FOES
                        .iter()
                        .any(|&k| k != "STOCK_POWER" && m.contains_key(k))
                })
                || (self.foe_has(r, "STOCK_POWER") && lname != "AXEBOT")
                || (self.enemies.len() > 1
                    && (self.own_get("SURROUNDED_POWER") != 0
                        || self
                            .enemies
                            .keys()
                            .any(|or| or != r && self.foe_has(or, "CRAB_RAGE_POWER"))))
            {
                return Err(());
            }
            Ok(())
        }

        fn kill_enemy(
            &self,
            r: &str,
            state: &mut FoeState,
            stopped: &mut Vec<bool>,
            idx: usize,
        ) -> Result<(), ()> {
            let stock = state.stock;
            self.check_enemy_death(r)?;
            stopped[idx] = true;
            for (j, er) in self.enemy_refs.iter().enumerate() {
                if self.foe_has(er, "RAVENOUS_POWER") {
                    stopped[j] = true;
                }
            }
            if stock != 0 {
                let asc = self.ascension.ok_or(())?;
                let base_hp = if asc >= 8 { 80 } else { 70 };
                *state = FoeState {
                    hp: Some(base_hp + (3 - stock) * 10),
                    block: Some(0),
                    slippery: 0,
                    cap: Some(INF),
                    intangible: 0,
                    stock: stock - 1,
                    buffer: 0,
                };
            } else {
                state.hp = Some(0);
            }
            Ok(())
        }

        fn hit_enemy(
            &self,
            r: &str,
            state: &mut FoeState,
            amount: i64,
            stopped: &mut Vec<bool>,
            idx: usize,
            bypass: bool,
        ) -> Result<(), ()> {
            let before_block = state.block.unwrap_or(0);
            let is_rep = self.replaced(r, state);
            let eff_get = |k: &str| -> Option<i64> {
                if is_rep {
                    None
                } else {
                    self.powers.get(r).and_then(|m| m.get(k)).and_then(|v| *v)
                }
            };
            let htk = eff_get("HARD_TO_KILL_POWER").unwrap_or(amount);
            let dealt = hit_foe(state, amount.min(htk), bypass);
            if state.hp == Some(0) {
                self.kill_enemy(r, state, stopped, idx)?;
            } else if dealt != 0 && !is_rep && self.foe_has(r, "ASLEEP_POWER") {
                stopped[idx] = true;
            } else {
                let cur_hp = state.hp.unwrap_or(0);
                let shriek_stop = dealt != 0
                    && (eff_get("SHRIEK_POWER").is_some_and(|v| cur_hp <= v)
                        || eff_get("PLOW_POWER").is_some_and(|v| cur_hp <= v));
                let burrow_stop = before_block != 0
                    && state.block == Some(0)
                    && !is_rep
                    && self.foe_has(r, "BURROWED_POWER");
                if shriek_stop || burrow_stop {
                    stopped[idx] = true;
                }
            }
            Ok(())
        }

        fn enemy_damage(
            &self,
            states: &[FoeState],
            stopped: &[bool],
            ev: &TurnEvent,
        ) -> Result<Vec<(Vec<FoeState>, Vec<bool>, f64)>, ()> {
            if states.iter().any(|s| s.has_none()) {
                return Err(());
            }
            let living: Vec<usize> = states
                .iter()
                .enumerate()
                .filter(|(_, s)| s.hp.unwrap_or(0) > 0)
                .map(|(i, _)| i)
                .collect();
            let targets: Vec<Vec<usize>> = match ev {
                TurnEvent::LightningOrb(_)
                | TurnEvent::RandomEnemy(_)
                | TurnEvent::LightningEvoke(_)
                | TurnEvent::AutoOne(_) => living.iter().map(|&i| vec![i]).collect(),
                TurnEvent::DarkOrb(_) => {
                    let weakest = living
                        .iter()
                        .map(|&i| states[i].hp.unwrap_or(0))
                        .min()
                        .unwrap_or(0);
                    let tied: Vec<usize> = living
                        .iter()
                        .copied()
                        .filter(|&i| states[i].hp == Some(weakest))
                        .collect();
                    if tied.len() > 1
                        && tied
                            .iter()
                            .any(|&i| num_i64(self.enemies[&self.enemy_refs[i]], "position").is_none())
                    {
                        return Err(());
                    }
                    let best = *tied
                        .iter()
                        .min_by_key(|&&i| {
                            num_i64(self.enemies[&self.enemy_refs[i]], "position").unwrap_or(0)
                        })
                        .unwrap();
                    vec![vec![best]]
                }
                TurnEvent::GlassOrb(_)
                | TurnEvent::AllEnemies(_)
                | TurnEvent::Howl(_)
                | TurnEvent::AutoAll(_) => vec![living],
                _ => return Err(()),
            };
            let n_targets = targets.len() as f64;
            let mut out = Vec::with_capacity(targets.len());
            for group in targets {
                let mut changed = states.to_vec();
                let mut skipped = stopped.to_vec();
                for i in group {
                    let r = &self.enemy_refs[i];
                    let mut foe = changed[i];
                    let generation = foe.stock;
                    match ev {
                        TurnEvent::Howl(dmgs) => {
                            if self.replaced(r, &foe) && self.foe_has(r, "VULNERABLE_POWER") {
                                return Err(());
                            }
                            self.hit_enemy(r, &mut foe, dmgs[i], &mut skipped, i, false)?;
                        }
                        TurnEvent::AutoOne(atks) | TurnEvent::AutoAll(atks) => {
                            if self.replaced(r, &foe)
                                && self.powers.get(r).map_or(false, |m| {
                                    m.keys()
                                        .any(|k| k != "STOCK_POWER" && k != "STRENGTH_POWER")
                                })
                            {
                                return Err(());
                            }
                            let (dmg, n_hits) = atks[i];
                            for _ in 0..n_hits {
                                self.hit_enemy(r, &mut foe, dmg, &mut skipped, i, false)?;
                                if foe.hp == Some(0) || foe.stock != generation {
                                    break;
                                }
                            }
                        }
                        TurnEvent::LightningOrb(amt)
                        | TurnEvent::RandomEnemy(amt)
                        | TurnEvent::GlassOrb(amt)
                        | TurnEvent::AllEnemies(amt) => {
                            let a = amt.ok_or(())?;
                            self.hit_enemy(r, &mut foe, a, &mut skipped, i, false)?;
                        }
                        TurnEvent::DarkOrb(a) => {
                            self.hit_enemy(r, &mut foe, *a, &mut skipped, i, false)?;
                        }
                        TurnEvent::LightningEvoke(a) => {
                            self.hit_enemy(r, &mut foe, *a, &mut skipped, i, false)?;
                            let thunder = self.own_get("THUNDER_POWER");
                            if foe.hp.unwrap_or(0) != 0 && foe.stock == generation && thunder != 0 {
                                self.hit_enemy(r, &mut foe, thunder, &mut skipped, i, false)?;
                            }
                        }
                        _ => return Err(()),
                    }
                    changed[i] = foe;
                }
                out.push((changed, skipped, 1.0 / n_targets));
            }
            Ok(out)
        }

        fn enemy_turn(
            &self,
            states: &[FoeState],
            stopped_in: &[bool],
            mut vitals: Vitals,
        ) -> Result<(Vec<FoeState>, Vec<bool>, Vitals, bool), ()> {
            let mut changed = states.to_vec();
            let mut stopped = stopped_in.to_vec();
            let initial_stocks: Vec<i64> = states.iter().map(|s| s.stock).collect();
            let mut gambit = self.own_get("THE_GAMBIT_POWER") != 0;

            for (i, r) in self.enemy_refs.iter().enumerate() {
                if changed[i].hp == Some(0) || self.replaced(r, &changed[i]) {
                    continue;
                }
                if !self.foe_has(r, "BURROWED_POWER") || (stopped[i] && changed[i].block == Some(0))
                {
                    changed[i].block = Some(0);
                }
                changed[i].cap = Some(
                    self.powers
                        .get(r)
                        .and_then(|m| m.get("HARDENED_SHELL_POWER"))
                        .and_then(|v| *v)
                        .unwrap_or(INF),
                );
                let poison = self.foe_get(r, "POISON_POWER");
                let ticks = poison.min(1 + self.own_get("ACCELERANT_POWER"));
                for n in 0..ticks {
                    if changed[i].hp == Some(0) {
                        break;
                    }
                    if changed[i].has_none() {
                        return Err(());
                    }
                    let mut foe = changed[i];
                    self.hit_enemy(r, &mut foe, poison - n, &mut stopped, i, true)?;
                    changed[i] = foe;
                    if changed[i].stock != initial_stocks[i] {
                        break;
                    }
                }
            }
            if !self.battle_over(&changed)
                && self
                    .enemy_refs
                    .iter()
                    .enumerate()
                    .any(|(i, r)| changed[i].hp.unwrap_or(0) != 0 && self.foe_get(r, "SANDPIT_POWER") == 1)
            {
                vitals.hp = 0;
                return Ok((changed, stopped, vitals, false));
            }
            for (i, r) in self.enemy_refs.iter().enumerate() {
                if self.battle_over(&changed) {
                    break;
                }
                let lname = local_id(self.enemies[r]);
                let empty_set = HashSet::new();
                let ic = self.icons.get(r).unwrap_or(&empty_set);
                if lname == "QUEEN"
                    && ic.len() == 2
                    && ic.contains("Defend")
                    && ic.contains("Buff")
                    && changed[i].hp.unwrap_or(0) != 0
                {
                    if self.enemy_refs.iter().enumerate().any(|(j, er)| {
                        changed[j].hp.unwrap_or(0) != 0
                            && local_id(self.enemies[er]) == "TORCH_HEAD_AMALGAM"
                    }) {
                        changed[i].block = Some(changed[i].block.unwrap_or(0) + 20);
                    }
                    continue;
                }
                if changed[i].hp.unwrap_or(0) != 0
                    && lname == "AXEBOT"
                    && changed[i].stock == initial_stocks[i]
                    && (self.replaced(r, &changed[i])
                        || (ic.len() == 2 && ic.contains("Defend") && ic.contains("Buff")))
                {
                    let asc = self.ascension.ok_or(())?;
                    let add = if asc >= 9 { 15 } else { 10 };
                    changed[i].block = Some(changed[i].block.unwrap_or(0) + add);
                    continue;
                }
                if stopped[i] {
                    continue;
                }
                if self.curse_caster == Some(r.as_str())
                    && changed[i].hp.unwrap_or(0) != 0
                    && vitals.hp != 0
                {
                    return Ok((changed, stopped, vitals, true));
                }
                if let Some(dmgs) = self.hits.get(r) {
                    for &damage in dmgs {
                        if vitals.hp == 0
                            || changed[i].hp == Some(0)
                            || changed[i].stock != initial_stocks[i]
                        {
                            break;
                        }
                        let thorns = self.own_get("THORNS_POWER");
                        if thorns != 0 && changed[i].hp != Some(0) {
                            if changed[i].has_none() {
                                return Err(());
                            }
                            let mut foe = changed[i];
                            self.hit_enemy(r, &mut foe, thorns, &mut stopped, i, false)?;
                            changed[i] = foe;
                        }
                        let previous = vitals;
                        let (nv, dealt) = self.hurt(vitals, damage, false, true, false, true)?;
                        vitals = nv;
                        let cuts = self.foe_get(r, "PAPER_CUTS_POWER");
                        if dealt != 0 && (cuts != 0 || gambit) && vitals.fairies != previous.fairies
                        {
                            return Err(());
                        }
                        if dealt != 0 && cuts != 0 && vitals.hp != 0 {
                            let new_max = vitals.max_hp.ok_or(())? - cuts;
                            if vitals.hp > new_max {
                                if self.own_get("INFERNO_POWER") != 0 {
                                    return Err(());
                                }
                                let (nv2, _) = self.hurt(
                                    vitals,
                                    vitals.hp - new_max,
                                    true,
                                    false,
                                    false,
                                    true,
                                )?;
                                vitals = nv2;
                            }
                            let clamped = new_max.max(1);
                            vitals.hp = vitals.hp.min(clamped);
                            vitals.max_hp = Some(clamped);
                        }
                        if dealt != 0 && gambit && vitals.hp != 0 {
                            gambit = false;
                            vitals = self.instant_death(vitals)?;
                        }
                        if vitals.hp == 0 {
                            break;
                        }
                        let osty_lost = previous.osty - vitals.osty;
                        let nm = self.own_get("NECRO_MASTERY_POWER");
                        if osty_lost != 0 && nm != 0 {
                            for j in 0..changed.len() {
                                if changed[j].hp == Some(0) {
                                    continue;
                                }
                                if changed[j].has_none() {
                                    return Err(());
                                }
                                let mut foe = changed[j];
                                self.hit_enemy(
                                    &self.enemy_refs[j],
                                    &mut foe,
                                    osty_lost * nm,
                                    &mut stopped,
                                    j,
                                    true,
                                )?;
                                changed[j] = foe;
                            }
                        }
                        for &row in self.own_rows {
                            if changed[i].stock != initial_stocks[i] {
                                break;
                            }
                            let pname = local_id(row);
                            if pname == "REFLECT_POWER" && previous.block > vitals.block {
                                if changed[i].hp != Some(0) {
                                    if changed[i].has_none() {
                                        return Err(());
                                    }
                                    let mut foe = changed[i];
                                    self.hit_enemy(
                                        r,
                                        &mut foe,
                                        previous.block - vitals.block,
                                        &mut stopped,
                                        i,
                                        false,
                                    )?;
                                    changed[i] = foe;
                                }
                            } else if pname == "FLAME_BARRIER_POWER" {
                                if changed[i].hp != Some(0) {
                                    if changed[i].has_none() {
                                        return Err(());
                                    }
                                    let fb = num_i64(row, "stacks").ok_or(())?;
                                    let mut foe = changed[i];
                                    self.hit_enemy(r, &mut foe, fb, &mut stopped, i, false)?;
                                    changed[i] = foe;
                                }
                            }
                        }
                    }
                }
            }
            for (i, r) in self.enemy_refs.iter().enumerate() {
                if changed[i].hp == Some(0) || self.replaced(r, &changed[i]) {
                    continue;
                }
                let doom = self.foe_get(r, "DOOM_POWER");
                if doom != 0 && changed[i].hp.ok_or(())? <= doom {
                    let mut foe = changed[i];
                    self.kill_enemy(r, &mut foe, &mut stopped, i)?;
                    changed[i] = foe;
                    if self.replaced(r, &changed[i]) {
                        continue;
                    }
                }
                changed[i].cap = Some(
                    self.powers
                        .get(r)
                        .and_then(|m| m.get("HARDENED_SHELL_POWER"))
                        .and_then(|v| *v)
                        .unwrap_or(INF),
                );
                changed[i].intangible = (changed[i].intangible - 1).max(0);
            }
            vitals.loss_left = self.loss_cap;
            vitals.tongue_ready = self.tongue;
            Ok((changed, stopped, vitals, false))
        }

        fn build_events(
            &self,
            draws: usize,
            kept_in: &[Arc<CardItem>],
            automatic: &[(Arc<CardItem>, i64)],
            top_plays: &[Arc<CardItem>],
        ) -> Vec<Result<TurnEvent, ()>> {
            let mut out: Vec<Result<TurnEvent, ()>> = Vec::new();
            let res: Result<(), ()> = (|| {
                // Queue holds (is_initial_front, orb_map)
                let mut queue: Vec<(bool, Map<String, Value>)> = self
                    .orbs
                    .iter()
                    .enumerate()
                    .map(|(idx, &m)| (idx == 0, m.clone()))
                    .collect();
                let mut multiplier: i64 = 1i64
                    .checked_shl(self.own_get("SHADOWMELD_POWER").max(0) as u32)
                    .unwrap_or(1);
                let juggernaut = self.own_get("JUGGERNAUT_POWER");

                let push_gain_displayed = |out: &mut Vec<Result<TurnEvent, ()>>, amount: i64| {
                    if amount > 0 {
                        out.push(Ok(TurnEvent::GainBlock(amount)));
                        if juggernaut != 0 {
                            out.push(Ok(TurnEvent::RandomEnemy(Some(juggernaut))));
                        }
                    }
                };
                let push_gain = |out: &mut Vec<Result<TurnEvent, ()>>,
                                 raw: Option<i64>,
                                 mult: i64|
                 -> Result<(), ()> {
                    let v = raw.ok_or(())? * mult;
                    push_gain_displayed(out, v);
                    Ok(())
                };

                let joss = self.relics.get("JOSS_PAPER").copied();
                let mut exhausted = joss.and_then(|j| num_i64(j, "counter"));
                let joss_threshold = joss.and_then(|j| stat_i64(j, "ExhaustAmount"));
                let mut ethereal_count: i64 = 0;

                let mut push_exhaust = |out: &mut Vec<Result<TurnEvent, ()>>,
                                        card: &Map<String, Value>,
                                        ethereal: bool,
                                        mult: i64|
                 -> Result<(), ()> {
                    if !regular(card, true) || !self.cat.quiet_discard.contains(local_id(card)) {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                    if joss.is_some() {
                        if ethereal {
                            ethereal_count += 1;
                        } else if exhausted.is_none()
                            || joss_threshold.is_none()
                            || exhausted.unwrap() + 1 >= joss_threshold.unwrap()
                        {
                            out.push(Ok(TurnEvent::Unknown));
                        } else {
                            *exhausted.as_mut().unwrap() += 1;
                        }
                    }
                    push_gain(out, Some(self.own_get("FEEL_NO_PAIN_POWER")), mult)?;
                    for name in self.relics_order {
                        if name == "CHARONS_ASHES" {
                            out.push(Ok(TurnEvent::AllEnemies(stat_i64(
                                self.relics[name],
                                "Damage",
                            ))));
                        } else if name == "FORGOTTEN_SOUL" {
                            out.push(Ok(TurnEvent::RandomEnemy(stat_i64(
                                self.relics[name],
                                "Damage",
                            ))));
                        }
                    }
                    Ok(())
                };

                let fork = self.relics.get("TUNING_FORK").copied();
                let mut skills = fork.and_then(|f| num_i64(f, "counter"));
                let mut starts_empty = self.block == 0;

                let mut push_after_play = |out: &mut Vec<Result<TurnEvent, ()>>,
                                           card: &Map<String, Value>,
                                           is_active: bool,
                                           implied_type: Option<&str>,
                                           mult: i64,
                                           starts_empty: &mut bool|
                 -> Result<(), ()> {
                    if self.enemies.keys().any(|r| self.foe_has(r, "OBLIVION_POWER")) {
                        return Err(());
                    }
                    if card.get("enchantment").and_then(|v| v.as_str())
                        == Some("ENCHANTMENT.ADROIT")
                    {
                        if is_active
                            && (self.own_opt.contains_key("STRETCH_POWER")
                                || self.own_opt.contains_key("UNMOVABLE_POWER"))
                        {
                            return Err(());
                        }
                        let shield = num_i64(card, "enchantment_block").ok_or(())?;
                        push_gain_displayed(out, shield);
                        if shield != 0 {
                            *starts_empty = false;
                        }
                    }
                    let card_type = card
                        .get("card_type")
                        .and_then(|v| v.as_str())
                        .or(implied_type);
                    for &row in self.own_rows {
                        let pname = local_id(row);
                        if pname == "AFTERIMAGE_POWER"
                            || (pname == "RAGE_POWER" && card_type == Some("Attack"))
                        {
                            let st = num_i64(row, "stacks");
                            push_gain(out, st, mult)?;
                            if st.unwrap_or(0) != 0 {
                                *starts_empty = false;
                            }
                        }
                    }
                    if let Some(f) = fork {
                        if card_type == Some("Skill") {
                            let threshold = stat_i64(f, "Cards").ok_or(())?;
                            let sk = skills.ok_or(())?;
                            if !(0 <= sk && sk < threshold) {
                                return Err(());
                            }
                            let nsk = sk + 1;
                            if nsk == threshold {
                                skills = Some(0);
                                let shield = stat_i64(f, "Block").ok_or(())?;
                                push_gain(out, Some(shield), mult)?;
                                if shield != 0 {
                                    *starts_empty = false;
                                }
                            } else {
                                skills = Some(nsk);
                            }
                        }
                    }
                    Ok(())
                };

                if let Some(resolved) = self.active_card {
                    push_after_play(
                        &mut out,
                        &resolved.data,
                        true,
                        None,
                        multiplier,
                        &mut starts_empty,
                    )?;
                    if has_keyword(&resolved.data, "Exhaust")
                        || is_truthy(resolved.data.get("exhaust_on_next_play"))
                    {
                        push_exhaust(&mut out, &resolved.data, false, multiplier)?;
                        if self.own_get("FEEL_NO_PAIN_POWER") != 0 {
                            starts_empty = false;
                        }
                        if local_id(&resolved.data) == "HOWL_FROM_BEYOND" {
                            out.push(Ok(TurnEvent::Unknown));
                        }
                    }
                }

                let mut auto_attacked = false;
                for (card, shield) in automatic {
                    let lname = local_id(&card.data);
                    if !regular(&card.data, false)
                        || is_truthy(card.data.get("exhaust_on_next_play"))
                        || is_truthy(card.data.get("x_cost"))
                        || !self.relics.keys().all(|k| self.cat.howl_relics.contains(k))
                        || [
                            "VIGOR_POWER",
                            "LETHALITY_POWER",
                            "VIOLENT_CHORD_POWER",
                            "UNMOVABLE_POWER",
                            "STRETCH_POWER",
                            "SHRINK_POWER",
                        ]
                        .iter()
                        .any(|&k| self.own_opt.contains_key(k))
                    {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                    let tt = card.data.get("target_type").and_then(|v| v.as_str());
                    if (self.cat.auto_attacks.contains(lname) || lname == "SHIV")
                        && matches!(tt, Some("AnyEnemy") | Some("AllEnemies"))
                    {
                        if self.enemies.keys().any(|r| {
                            ["SKITTISH_POWER", "THORNS_POWER", "SLOW_POWER", "IMPALED_POWER"]
                                .iter()
                                .any(|&k| self.foe_has(r, k))
                        }) {
                            out.push(Ok(TurnEvent::Unknown));
                        }
                        let mut previews: HashMap<&str, &Map<String, Value>> = HashMap::new();
                        if let Some(arr) =
                            card.data.get("public_previews").and_then(|v| v.as_array())
                        {
                            for pv in arr {
                                if let Some(pm) = pv.as_object() {
                                    let trefs = pm.get("target_refs").and_then(|v| v.as_array());
                                    if trefs.map_or(false, |a| a.len() == 1)
                                        && pm.get("hit_scope").and_then(|v| v.as_str())
                                            == Some("guaranteed")
                                    {
                                        if let Some(tr) = trefs.unwrap()[0].as_str() {
                                            previews.insert(tr, pm);
                                        }
                                    }
                                }
                            }
                        }
                        let attacks: Vec<(i64, i64)> = if lname == "SHIV"
                            && !is_truthy(card.data.get("enchantment"))
                            && previews.is_empty()
                        {
                            let mut dmg = (stat_i64(&card.data, "Damage").ok_or(())?
                                + self.own_get("STRENGTH_POWER"))
                            .max(0) as f64;
                            if let Some(&wk) = self
                                .power_rows
                                .get(self.player_ref)
                                .and_then(|m| m.get("WEAK_POWER"))
                            {
                                dmg *= stat_f64(wk, "DamageDecrease").ok_or(())?;
                            }
                            let mut v = Vec::with_capacity(self.enemy_refs.len());
                            for er in self.enemy_refs {
                                let factor = if let Some(&vn) = self
                                    .power_rows
                                    .get(er)
                                    .and_then(|m| m.get("VULNERABLE_POWER"))
                                {
                                    stat_f64(vn, "DamageIncrease").ok_or(())?
                                } else {
                                    1.0
                                };
                                v.push(((dmg * factor) as i64, 1));
                            }
                            v
                        } else if self
                            .enemies
                            .keys()
                            .all(|er| previews.contains_key(er.as_str()))
                        {
                            let mut v = Vec::with_capacity(self.enemy_refs.len());
                            for er in self.enemy_refs {
                                let pm = previews[er.as_str()];
                                v.push((
                                    num_i64(pm, "damage").ok_or(())?,
                                    num_i64(pm, "hits").ok_or(())?,
                                ));
                            }
                            v
                        } else {
                            out.push(Ok(TurnEvent::Unknown));
                            return Ok(());
                        };
                        if tt == Some("AnyEnemy") {
                            out.push(Ok(TurnEvent::AutoOne(attacks)));
                        } else {
                            out.push(Ok(TurnEvent::AutoAll(attacks)));
                        }
                        auto_attacked = true;
                    } else if self.cat.auto_blocks.contains(lname) {
                        if *shield != 0 {
                            push_gain_displayed(&mut out, *shield);
                            starts_empty = false;
                        }
                    } else if !SHIV_GENERATORS.contains(&lname)
                        && !self.cat.auto_utility.contains(lname)
                    {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                    push_after_play(
                        &mut out,
                        &card.data,
                        false,
                        None,
                        multiplier,
                        &mut starts_empty,
                    )?;
                    if has_keyword(&card.data, "Exhaust") {
                        push_exhaust(&mut out, &card.data, false, multiplier)?;
                        if self.own_get("FEEL_NO_PAIN_POWER") != 0 {
                            starts_empty = false;
                        }
                    }
                }

                for inv in top_plays {
                    if !regular(&inv.data, false)
                        || is_truthy(inv.data.get("exhaust_on_next_play"))
                        || has_keyword(&inv.data, "Exhaust")
                        || !self.relics.keys().all(|k| self.cat.howl_relics.contains(k))
                        || self.own_opt.contains_key("UNMOVABLE_POWER")
                        || self.own_opt.contains_key("STRETCH_POWER")
                    {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                    let shield = num_i64(&inv.data, "displayed_block").ok_or(())?;
                    if shield != 0 {
                        push_gain_displayed(&mut out, shield);
                        starts_empty = false;
                    }
                    push_after_play(
                        &mut out,
                        &inv.data,
                        false,
                        Some("Skill"),
                        multiplier,
                        &mut starts_empty,
                    )?;
                }

                for &howl in self.howls {
                    if !regular(howl, false)
                        || is_truthy(howl.get("enchantment"))
                        || is_truthy(howl.get("exhaust_on_next_play"))
                        || has_keyword(howl, "Exhaust")
                        || !self.relics.keys().all(|k| self.cat.howl_relics.contains(k))
                        || ["VIGOR_POWER", "LETHALITY_POWER", "SHRINK_POWER"]
                            .iter()
                            .any(|&k| self.own_opt.contains_key(k))
                        || self.enemies.keys().any(|r| {
                            ["SKITTISH_POWER", "THORNS_POWER", "SLOW_POWER", "IMPALED_POWER"]
                                .iter()
                                .any(|&k| self.foe_has(r, k))
                        })
                    {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                    let mut dmg =
                        (stat_i64(howl, "Damage").ok_or(())? + self.own_get("STRENGTH_POWER"))
                            .max(0) as f64;
                    if let Some(&wk) = self
                        .power_rows
                        .get(self.player_ref)
                        .and_then(|m| m.get("WEAK_POWER"))
                    {
                        dmg *= stat_f64(wk, "DamageDecrease").ok_or(())?;
                    }
                    let mut by_foe = Vec::with_capacity(self.enemy_refs.len());
                    for er in self.enemy_refs {
                        let mult_f = if let Some(&vn) = self
                            .power_rows
                            .get(er)
                            .and_then(|m| m.get("VULNERABLE_POWER"))
                        {
                            stat_f64(vn, "DamageIncrease").ok_or(())?
                        } else {
                            1.0
                        };
                        by_foe.push((dmg * mult_f) as i64);
                    }
                    out.push(Ok(TurnEvent::Howl(by_foe)));
                    push_after_play(
                        &mut out,
                        howl,
                        false,
                        Some("Attack"),
                        multiplier,
                        &mut starts_empty,
                    )?;
                }

                push_gain(&mut out, Some(self.own_get("PLATING_POWER")), multiplier)?;

                let eye = self.relics.get("PAELS_EYE").copied();
                if let Some(e) = eye {
                    let st = e.get("relic_status").and_then(|v| v.as_str());
                    if !matches!(st, Some("Normal") | Some("Active")) {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                }
                let eye_active = eye
                    .is_some_and(|e| e.get("relic_status").and_then(|v| v.as_str()) == Some("Active"));
                let kept: &[Arc<CardItem>] = if eye_active {
                    for card in kept_in {
                        push_exhaust(&mut out, &card.data, false, multiplier)?;
                    }
                    &[]
                } else {
                    kept_in
                };
                let count = (kept.len() + draws) as i64;

                for &row in self.own_rows {
                    let pname = local_id(row);
                    if pname == "HAILSTORM_POWER" {
                        let threshold = stat_i64(row, "FrostOrbs").unwrap_or(1);
                        let frosts = queue
                            .iter()
                            .filter(|(_, o)| local_id(o) == "FROST_ORB")
                            .count() as i64;
                        if frosts >= threshold {
                            out.push(Ok(TurnEvent::AllEnemies(num_i64(row, "stacks"))));
                        }
                    } else if pname == "THE_BOMB_POWER"
                        && num_i64(row, "stacks").unwrap_or(999) <= 1
                    {
                        out.push(Ok(TurnEvent::AllEnemies(stat_i64(row, "Damage"))));
                    }
                }

                for name in self.relics_order {
                    let relic = self.relics[name];
                    match name.as_str() {
                        "ORICHALCUM" | "FAKE_ORICHALCUM" if starts_empty => {
                            push_gain(&mut out, stat_i64(relic, "Block"), multiplier)?;
                        }
                        "CLOAK_CLASP" if count != 0 => {
                            let b = stat_i64(relic, "Block").ok_or(())?;
                            push_gain(&mut out, Some(count * b), multiplier)?;
                        }
                        "RIPPLE_BASIN" => {
                            let st = relic.get("relic_status").and_then(|v| v.as_str());
                            if !matches!(st, Some("Active") | Some("Normal")) {
                                out.push(Ok(TurnEvent::Unknown));
                            } else if st == Some("Active")
                                && self.howls.is_empty()
                                && !auto_attacked
                            {
                                push_gain(&mut out, stat_i64(relic, "Block"), multiplier)?;
                            }
                        }
                        "STONE_CALENDAR" => {
                            let st = relic.get("relic_status").and_then(|v| v.as_str());
                            if st == Some("Active") {
                                out.push(Ok(TurnEvent::AllEnemies(stat_i64(relic, "Damage"))));
                            } else if st != Some("Normal") {
                                out.push(Ok(TurnEvent::Unknown));
                            }
                        }
                        "SCREAMING_FLAGON" if count == 0 => {
                            out.push(Ok(TurnEvent::AllEnemies(stat_i64(relic, "Damage"))));
                        }
                        "OBSIDIAN_VICE" if count != 0 => {
                            let d = stat_i64(relic, "Damage").ok_or(())?;
                            out.push(Ok(TurnEvent::RandomEnemy(Some(count * d))));
                        }
                        _ => {}
                    }
                }

                let focus = self.own_get("FOCUS_POWER");
                let has_cables = self.relics.contains_key("GOLD_PLATED_CABLES");
                for (index, (_, orb)) in queue.iter().enumerate() {
                    let oname = local_id(orb);
                    let mut amount = stat_i64(orb, "passive");
                    if matches!(oname, "DARK_ORB" | "PLASMA_ORB") {
                        continue;
                    }
                    let repeats = if index == 0 && has_cables { 2 } else { 1 };
                    for _ in 0..repeats {
                        match oname {
                            "FROST_ORB" => push_gain(&mut out, amount, multiplier)?,
                            "LIGHTNING_ORB" => out.push(Ok(TurnEvent::LightningOrb(amount))),
                            "GLASS_ORB" => out.push(Ok(TurnEvent::GlassOrb(amount))),
                            _ => out.push(Ok(TurnEvent::Unknown)),
                        }
                        if oname == "GLASS_ORB" {
                            if let Some(a) = amount {
                                if a != 0 {
                                    amount = Some(0.max(focus).max(a - 1));
                                }
                            }
                        }
                    }
                }

                for card in kept {
                    if card.data.get("turn_end_in_hand").and_then(|v| v.as_bool()) == Some(false)
                        && has_keyword(&card.data, "Ethereal")
                    {
                        push_exhaust(&mut out, &card.data, true, multiplier)?;
                    }
                }
                for card in kept {
                    if card.data.get("turn_end_in_hand").and_then(|v| v.as_bool()) == Some(false) {
                        continue;
                    }
                    let lname = local_id(&card.data);
                    if regular(&card.data, true) && HAND_DAMAGE.contains(&lname) {
                        out.push(Ok(TurnEvent::Hurt(stat_i64(&card.data, "Damage"))));
                    } else if regular(&card.data, true) && HAND_HP_LOSS.contains(&lname) {
                        out.push(Ok(TurnEvent::LoseHp(stat_i64(&card.data, "HpLoss"))));
                    } else if regular(&card.data, true) && lname == "REGRET" {
                        out.push(Ok(TurnEvent::LoseHp(Some(count))));
                    } else {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                    if has_keyword(&card.data, "Ethereal") {
                        push_exhaust(&mut out, &card.data, true, multiplier)?;
                    }
                }

                let mut late_focus = focus;
                let lightning = |base: i64, lf: i64| -> Result<i64, ()> {
                    let bonus = if let Some(&ic) = self.relics.get("INFUSED_CORE") {
                        stat_i64(ic, "ExtraDamage").ok_or(())?
                    } else {
                        0
                    };
                    Ok((base + lf + bonus).max(0))
                };
                let glass_passive =
                    |is_front: bool, orb: &Map<String, Value>, lf: i64| -> Result<i64, ()> {
                        let passive = stat_i64(orb, "passive").ok_or(())?;
                        if passive != 0 {
                            let repeats = if is_front && has_cables { 2 } else { 1 };
                            let used = if focus > 0 {
                                repeats
                            } else {
                                repeats.min(passive)
                            };
                            return Ok(((passive - focus - used).max(0) + lf).max(0));
                        }
                        if lf > focus && focus < 0 {
                            return Err(());
                        }
                        Ok(if focus == 0 { lf.max(0) } else { 0 })
                    };
                let push_evoke = |out: &mut Vec<Result<TurnEvent, ()>>,
                                  is_front: bool,
                                  orb: &Map<String, Value>,
                                  lf: i64,
                                  mult: i64|
                 -> Result<(), ()> {
                    match local_id(orb) {
                        "LIGHTNING_ORB" => {
                            out.push(Ok(TurnEvent::LightningEvoke(lightning(8, lf)?)));
                        }
                        "FROST_ORB" => {
                            push_gain(out, Some((5 + lf).max(0)), mult)?;
                        }
                        "GLASS_ORB" => {
                            let gp = glass_passive(is_front, orb, lf)?;
                            out.push(Ok(TurnEvent::GlassOrb(Some(2 * gp))));
                        }
                        "DARK_ORB" => {
                            let repeats = if is_front && has_cables { 2 } else { 1 };
                            let ev = stat_i64(orb, "evoke").ok_or(())?;
                            let pa = stat_i64(orb, "passive").ok_or(())?;
                            out.push(Ok(TurnEvent::DarkOrb(ev + repeats * pa)));
                        }
                        "PLASMA_ORB" => {}
                        _ => return Err(()),
                    }
                    Ok(())
                };

                for &row in self.own_rows {
                    let pname = local_id(row);
                    let stacks = num_i64(row, "stacks").unwrap_or(0);
                    if let Some(sign) = temp_focus_sign(pname) {
                        late_focus -= sign * stacks;
                    } else if pname == "SHADOWMELD_POWER" {
                        multiplier = 1;
                    } else if pname == "CONSUMING_SHADOW_POWER" {
                        let times = (stacks.max(0) as usize).min(queue.len());
                        for _ in 0..times {
                            let (is_f, orb) = queue.pop().unwrap();
                            push_evoke(&mut out, is_f, &orb, late_focus, multiplier)?;
                        }
                    } else if pname == "DEMISE_POWER" {
                        out.push(Ok(TurnEvent::LoseHp(Some(stacks))));
                    } else if pname == "CONSTRICT_POWER" {
                        out.push(Ok(TurnEvent::Constrict(stacks)));
                    } else if pname == "DOOM_POWER" {
                        out.push(Ok(TurnEvent::PlayerDoom(stacks)));
                    }
                }
                if let Some(&ps) = self.relics.get("PARRYING_SHIELD") {
                    out.push(Ok(TurnEvent::Parry {
                        block: stat_i64(ps, "Block"),
                        damage: stat_i64(ps, "Damage"),
                    }));
                }
                if joss.is_some()
                    && ethereal_count != 0
                    && (exhausted.is_none()
                        || joss_threshold.is_none()
                        || exhausted.unwrap() + ethereal_count >= joss_threshold.unwrap())
                {
                    let bad = kept.iter().chain(self.pool_cards.iter()).any(|c| {
                        !self.cat.quiet_late_draw.contains(local_id(&c.data))
                            || c.data.get("enchantment").and_then(|v| v.as_str())
                                == Some("ENCHANTMENT.SLITHER")
                    });
                    if bad {
                        out.push(Ok(TurnEvent::Unknown));
                    }
                }
                let dis = self.own_get("DISINTEGRATION_POWER");
                if dis != 0 {
                    out.push(Ok(TurnEvent::Hurt(Some(dis))));
                }
                let skip_enemies = eye_active || self.own_get("EXTRA_TURN_POWER") != 0;
                out.push(Ok(if skip_enemies {
                    TurnEvent::ExtraTurn
                } else {
                    TurnEvent::EnemyTurn
                }));

                if juggernaut != 0 {
                    for &row in self.own_rows {
                        let pname = local_id(row);
                        if matches!(
                            pname,
                            "BLOCK_NEXT_TURN_POWER"
                                | "SELF_FORMING_CLAY_POWER"
                                | "TORIC_TOUGHNESS_POWER"
                        ) {
                            let amt = if pname == "TORIC_TOUGHNESS_POWER" {
                                stat_i64(row, "Block")
                            } else {
                                num_i64(row, "stacks")
                            }
                            .ok_or(())?;
                            if amt > 0 {
                                out.push(Ok(TurnEvent::CheckEnemyDefenses));
                                out.push(Ok(TurnEvent::RandomEnemy(Some(juggernaut))));
                            }
                        }
                    }
                    if self.relics.contains_key("SELF_FORMING_CLAY")
                        && self.own_get("SELF_FORMING_CLAY_POWER") == 0
                    {
                        out.push(Ok(TurnEvent::ClayRetaliation(juggernaut)));
                    }
                    for (rname, active_turn) in [("HORN_CLEAT", 2i64), ("CAPTAINS_WHEEL", 3i64)] {
                        if let Some(&rel) = self.relics.get(rname) {
                            if self.player_turn == Some(active_turn - 1)
                                && stat_i64(rel, "Block").ok_or(())? > 0
                            {
                                out.push(Ok(TurnEvent::CheckEnemyDefenses));
                                out.push(Ok(TurnEvent::RandomEnemy(Some(juggernaut))));
                            }
                        }
                    }
                }

                if self.own_get("LIGHTNING_ROD_POWER") != 0 {
                    let capacity = if self.orb_slots.len() == 1 {
                        num_i64(self.orb_slots[0], "capacity").ok_or(())?
                    } else {
                        return Err(());
                    };
                    if capacity < 0 || queue.len() > capacity as usize {
                        return Err(());
                    }
                    let ch = self.player.get("character").and_then(|v| v.as_str());
                    if capacity == 0 && ch.map_or(true, str::is_empty) {
                        return Err(());
                    }
                    if capacity != 0 || !ch.unwrap_or("").eq_ignore_ascii_case("DEFECT") {
                        if !queue.is_empty() && queue.len() == capacity as usize {
                            out.push(Ok(TurnEvent::CheckEnemyDefenses));
                            let (is_f, front) = queue.remove(0);
                            push_evoke(&mut out, is_f, &front, late_focus, multiplier)?;
                        }
                        let mut lo = Map::new();
                        lo.insert("content_id".into(), json!("ORB.LIGHTNING_ORB"));
                        queue.push((false, lo));
                    }
                }

                let mut glass_after_loop: Option<i64> = None;
                for &row in self.own_rows {
                    let pname = local_id(row);
                    if matches!(pname, "INFERNO_POWER" | "CRIMSON_MANTLE_POWER") {
                        out.push(Ok(TurnEvent::NextTurnHpLoss(stat_i64(row, "SelfDamage"))));
                        if pname == "CRIMSON_MANTLE_POWER" && juggernaut != 0 {
                            out.push(Ok(TurnEvent::CheckEnemyDefenses));
                            out.push(Ok(TurnEvent::RandomEnemy(Some(juggernaut))));
                        }
                    } else if pname == "LOOP_POWER" && !queue.is_empty() {
                        let (is_f, ref front) = queue[0];
                        let kind = local_id(front);
                        let repeats = self.own_get("LOOP_POWER");
                        if repeats > 256 {
                            return Err(());
                        }
                        if matches!(kind, "LIGHTNING_ORB" | "GLASS_ORB")
                            || (kind == "FROST_ORB" && juggernaut != 0)
                        {
                            out.push(Ok(TurnEvent::CheckEnemyDefenses));
                        }
                        let mut g_amt = if kind == "GLASS_ORB" {
                            glass_passive(is_f, front, late_focus)?
                        } else {
                            0
                        };
                        for _ in 0..repeats {
                            match kind {
                                "GLASS_ORB" => {
                                    out.push(Ok(TurnEvent::GlassOrb(Some(g_amt))));
                                    if g_amt != 0 {
                                        g_amt = 0.max(late_focus).max(g_amt - 1);
                                    }
                                }
                                "LIGHTNING_ORB" => {
                                    out.push(Ok(TurnEvent::LightningOrb(Some(lightning(
                                        3, late_focus,
                                    )?))));
                                }
                                "FROST_ORB" => {
                                    push_gain(&mut out, Some((2 + late_focus).max(0)), multiplier)?;
                                }
                                "DARK_ORB" | "PLASMA_ORB" => {}
                                _ => return Err(()),
                            }
                        }
                        if kind == "GLASS_ORB" {
                            glass_after_loop = Some(g_amt);
                        }
                    } else if pname == "GOD_BYRD_POWER" {
                        out.push(Ok(TurnEvent::CheckEnemyDefenses));
                        out.push(Ok(TurnEvent::AllEnemies(num_i64(row, "stacks"))));
                    }
                }

                if juggernaut != 0
                    && (self.relics.contains_key("SAI")
                        || (self.own_get("COOLANT_POWER") != 0 && !queue.is_empty()))
                {
                    out.push(Ok(TurnEvent::CheckEnemyDefenses));
                    if self.own_get("COOLANT_POWER") != 0 && !queue.is_empty() {
                        out.push(Ok(TurnEvent::RandomEnemy(Some(juggernaut))));
                    }
                    if let Some(&sai) = self.relics.get("SAI") {
                        if stat_i64(sai, "Block").ok_or(())? > 0 {
                            out.push(Ok(TurnEvent::RandomEnemy(Some(juggernaut))));
                        }
                    }
                }

                if self.chip && !queue.is_empty() {
                    let mut pulses: Vec<(TurnEvent, i64)> = Vec::new();
                    for (i, (is_f, orb)) in queue.iter().enumerate() {
                        let kind = local_id(orb);
                        let mut dmg = match kind {
                            "LIGHTNING_ORB" => lightning(3, late_focus)?,
                            "GLASS_ORB" => {
                                if i == 0 && glass_after_loop.is_some() {
                                    glass_after_loop.unwrap()
                                } else {
                                    glass_passive(*is_f, orb, late_focus)?
                                }
                            }
                            "FROST_ORB" => {
                                if 2 + late_focus > 0 {
                                    juggernaut
                                } else {
                                    0
                                }
                            }
                            "DARK_ORB" | "PLASMA_ORB" => continue,
                            _ => return Err(()),
                        };
                        let reps = if i == 0 && has_cables { 2 } else { 1 };
                        for _ in 0..reps {
                            if dmg != 0 {
                                let pev = match kind {
                                    "LIGHTNING_ORB" => TurnEvent::LightningOrb(Some(dmg)),
                                    "GLASS_ORB" => TurnEvent::GlassOrb(Some(dmg)),
                                    "FROST_ORB" => TurnEvent::RandomEnemy(Some(dmg)),
                                    _ => return Err(()),
                                };
                                pulses.push((pev, dmg));
                                if kind == "GLASS_ORB" {
                                    dmg = 0.max(late_focus).max(dmg - 1);
                                }
                            }
                        }
                    }
                    if !pulses.is_empty() {
                        let bound: i64 = pulses.iter().map(|(_, d)| *d).sum();
                        out.push(Ok(TurnEvent::ChipDamageBound(bound)));
                        for (pev, _) in pulses {
                            out.push(Ok(TurnEvent::ChipPulse(Box::new(pev))));
                        }
                    }
                }
                Ok(())
            })();
            if res.is_err() {
                out.push(Err(()));
            }
            out
        }

        fn settlement_events(
            &self,
            draws: usize,
            kept: &[Arc<CardItem>],
            automatic: &[(Arc<CardItem>, i64)],
            top_plays: &[Arc<CardItem>],
        ) -> Vec<Result<TurnEvent, ()>> {
            let seq = self.build_events(draws, kept, automatic, top_plays);
            if self.enemies.len() < 2
                || (self.orbs.is_empty()
                    && !self.relics.contains_key("FORGOTTEN_SOUL")
                    && self.own_get("JUGGERNAUT_POWER") == 0)
            {
                return seq;
            }
            let inert = |k: &str| {
                matches!(
                    k,
                    "STRENGTH_POWER" | "WEAK_POWER" | "VULNERABLE_POWER" | "ARTIFACT_POWER"
                )
            };
            if self
                .enemies
                .keys()
                .any(|r| self.powers.get(r).map_or(false, |m| m.keys().any(|k| !inert(k))))
                || self.own_opt.contains_key("INFERNO_POWER")
                || self.own_opt.contains_key("NECRO_MASTERY_POWER")
            {
                return seq;
            }
            if seq.iter().any(|r| r.is_err()) {
                return seq;
            }
            let mut maximum: i64 = 0;
            for r in &seq {
                let ev = r.as_ref().unwrap();
                let inner = match ev {
                    TurnEvent::ChipPulse(b) => b.as_ref(),
                    other => other,
                };
                match inner {
                    TurnEvent::RandomEnemy(a)
                    | TurnEvent::LightningOrb(a)
                    | TurnEvent::GlassOrb(a)
                    | TurnEvent::AllEnemies(a) => {
                        if let Some(v) = *a {
                            maximum += v;
                        }
                    }
                    TurnEvent::EnemyTurn
                    | TurnEvent::ExtraTurn
                    | TurnEvent::GainBlock(_)
                    | TurnEvent::Hurt(_)
                    | TurnEvent::LoseHp(_)
                    | TurnEvent::PlayerDoom(_)
                    | TurnEvent::NextTurnHpLoss(_)
                    | TurnEvent::PlasmaOrb
                    | TurnEvent::ChipDamageBound(_)
                    | TurnEvent::CheckEnemyDefenses => {}
                    _ => return seq,
                }
            }
            let retaliation = self.own_get("THORNS_POWER") + self.own_get("FLAME_BARRIER_POWER");
            let has_reflect = self.own_get("REFLECT_POWER") != 0;
            for (er, dmgs) in self.hits {
                let mut bound = maximum + retaliation * (dmgs.len() as i64);
                if has_reflect {
                    bound += dmgs.iter().sum::<i64>();
                }
                match num_i64(self.enemies[er], "hp") {
                    Some(ehp) if ehp > bound => {}
                    _ => return seq,
                }
            }
            seq.into_iter()
                .filter(|r| {
                    !matches!(
                        r,
                        Ok(TurnEvent::RandomEnemy(_)
                            | TurnEvent::LightningOrb(_)
                            | TurnEvent::GlassOrb(_)
                            | TurnEvent::AllEnemies(_)
                            | TurnEvent::ChipPulse(_)
                            | TurnEvent::ChipDamageBound(_)
                            | TurnEvent::CheckEnemyDefenses)
                    )
                })
                .collect()
        }

        fn settle(
            &self,
            draws: usize,
            kept: &[Arc<CardItem>],
            automatic: &[(Arc<CardItem>, i64)],
            top_plays: &[Arc<CardItem>],
            init_states: &[FoeState],
        ) -> EndOutcome {
            let vitals = Vitals {
                hp: self.hp,
                max_hp: self.limit,
                block: self.block,
                wuppy: self.guard_wuppy,
                osty: self.guard_osty,
                buffer: self.own_get("BUFFER_POWER"),
                fairies: self.fairies,
                loss_left: self.loss_left,
                tongue_ready: self.tongue_ready,
                chip_ready: self.chip_ready,
                clay_ready: false,
            };
            type BranchKey = (Vec<FoeState>, Vec<bool>, Vitals, Option<i64>);
            let mut branches: HashMap<BranchKey, f64> = HashMap::new();
            branches.insert(
                (init_states.to_vec(), vec![false; self.enemy_refs.len()], vitals, None),
                1.0,
            );
            let mut results: Vec<(f64, EndOutcome)> = Vec::new();
            let evs = self.settlement_events(draws, kept, automatic, top_plays);

            let run: Result<(), ()> = (|| {
                for ev_res in evs {
                    let mut following: HashMap<BranchKey, f64> = HashMap::new();
                    for (branch, weight) in std::mem::take(&mut branches) {
                        let (mut states, mut stopped, mut vitals, mut before) = branch;
                        if vitals.hp == 0 || self.battle_over(&states) {
                            *following
                                .entry((states, stopped, vitals, before))
                                .or_insert(0.0) += weight;
                            continue;
                        }
                        let ev_top = match &ev_res {
                            Ok(e) => e,
                            Err(()) => return Err(()),
                        };
                        let ev_eff: TurnEvent = match ev_top {
                            TurnEvent::ChipPulse(inner) => {
                                if vitals.chip_ready != Some(true) {
                                    *following
                                        .entry((states, stopped, vitals, before))
                                        .or_insert(0.0) += weight;
                                    continue;
                                }
                                (**inner).clone()
                            }
                            TurnEvent::ClayRetaliation(j) => {
                                if !vitals.clay_ready {
                                    *following
                                        .entry((states, stopped, vitals, before))
                                        .or_insert(0.0) += weight;
                                    continue;
                                }
                                if before.is_some()
                                    && self
                                        .enemy_refs
                                        .iter()
                                        .enumerate()
                                        .any(|(i, r)| states[i].hp.unwrap_or(0) != 0 && !self.defenses_known(r))
                                {
                                    return Err(());
                                }
                                TurnEvent::RandomEnemy(Some(*j))
                            }
                            other => other.clone(),
                        };

                        match ev_eff {
                            TurnEvent::Unknown => return Err(()),
                            TurnEvent::GainBlock(amt) => {
                                vitals.block += amt;
                            }
                            TurnEvent::CheckEnemyDefenses => {
                                if before.is_some()
                                    && self
                                        .enemy_refs
                                        .iter()
                                        .enumerate()
                                        .any(|(i, r)| states[i].hp.unwrap_or(0) != 0 && !self.defenses_known(r))
                                {
                                    return Err(());
                                }
                            }
                            TurnEvent::ChipDamageBound(bound) => {
                                let all_survive = states.iter().all(|st| {
                                    st.hp == Some(0) || st.hp.is_some_and(|h| h > bound)
                                });
                                if states.iter().any(|st| st.hp.is_none()) {
                                    return Err(());
                                }
                                if all_survive {
                                    vitals.chip_ready = Some(false);
                                } else if vitals.chip_ready.is_none()
                                    || (vitals.chip_ready == Some(true)
                                        && before.is_some()
                                        && self.enemy_refs.iter().enumerate().any(|(i, r)| {
                                            states[i].hp.unwrap_or(0) != 0 && !self.defenses_known(r)
                                        }))
                                {
                                    return Err(());
                                }
                            }
                            TurnEvent::PlayerDoom(amt) => {
                                if vitals.hp <= amt {
                                    vitals = self.instant_death(vitals)?;
                                }
                            }
                            TurnEvent::EnemyTurn => {
                                before = Some(vitals.block);
                                let (ns, nst, nv, awaiting_curse) =
                                    self.enemy_turn(&states, &stopped, vitals)?;
                                states = ns;
                                stopped = nst;
                                vitals = nv;
                                if awaiting_curse {
                                    results.push((weight, self.fixed_hp(vitals.hp, before)));
                                    continue;
                                }
                            }
                            TurnEvent::ExtraTurn => {
                                for (i, r) in self.enemy_refs.iter().enumerate() {
                                    states[i].cap = Some(
                                        self.powers
                                            .get(r)
                                            .and_then(|m| m.get("HARDENED_SHELL_POWER"))
                                            .and_then(|v| *v)
                                            .unwrap_or(INF),
                                    );
                                }
                                vitals.loss_left = self.loss_cap;
                                vitals.tongue_ready = self.tongue;
                            }
                            TurnEvent::PlasmaOrb => {}
                            TurnEvent::Hurt(_)
                            | TurnEvent::Constrict(_)
                            | TurnEvent::LoseHp(_)
                            | TurnEvent::NextTurnHpLoss(_) => {
                                let (is_constrict, is_lose, is_next, amt) = match ev_eff {
                                    TurnEvent::Hurt(a) => (false, false, false, a.ok_or(())?),
                                    TurnEvent::Constrict(a) => (true, false, false, a),
                                    TurnEvent::LoseHp(a) => (false, true, false, a.ok_or(())?),
                                    TurnEvent::NextTurnHpLoss(a) => {
                                        (false, false, true, a.ok_or(())?)
                                    }
                                    _ => unreachable!(),
                                };
                                if is_constrict && states.iter().any(|s| s.hp == Some(0)) {
                                    let appliers: Vec<usize> = self
                                        .enemy_refs
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, r)| {
                                            local_id(self.enemies[r.as_str()])
                                                == "SLITHERING_STRANGLER"
                                        })
                                        .map(|(i, _)| i)
                                        .collect();
                                    if appliers.len() != 1 {
                                        return Err(());
                                    }
                                    if states[appliers[0]].hp == Some(0) {
                                        *following
                                            .entry((states, stopped, vitals, before))
                                            .or_insert(0.0) += weight;
                                        continue;
                                    }
                                }
                                let enemy_acted = is_next && before.is_some();
                                let (nv, dealt) = self.hurt(
                                    vitals,
                                    amt,
                                    is_lose || is_next,
                                    false,
                                    enemy_acted,
                                    !is_next,
                                )?;
                                vitals = nv;
                                let inf_pow = self.own_get("INFERNO_POWER");
                                if dealt == 0 || vitals.hp == 0 || inf_pow == 0 {
                                    *following
                                        .entry((states, stopped, vitals, before))
                                        .or_insert(0.0) += weight;
                                    continue;
                                }
                                if enemy_acted
                                    && self
                                        .enemy_refs
                                        .iter()
                                        .enumerate()
                                        .any(|(i, r)| states[i].hp.unwrap_or(0) != 0 && !self.defenses_known(r))
                                {
                                    return Err(());
                                }
                                let inf_ev = TurnEvent::AllEnemies(Some(inf_pow));
                                for (changed, skipped, prob) in
                                    self.enemy_damage(&states, &stopped, &inf_ev)?
                                {
                                    *following
                                        .entry((changed, skipped, vitals, before))
                                        .or_insert(0.0) += weight * prob;
                                }
                                continue;
                            }
                            TurnEvent::Parry { block, damage } => {
                                let b = block.ok_or(())?;
                                if vitals.block < b {
                                    *following
                                        .entry((states, stopped, vitals, before))
                                        .or_insert(0.0) += weight;
                                    continue;
                                }
                                let d = damage.ok_or(())?;
                                let pev = TurnEvent::RandomEnemy(Some(d));
                                for (changed, skipped, prob) in
                                    self.enemy_damage(&states, &stopped, &pev)?
                                {
                                    *following
                                        .entry((changed, skipped, vitals, before))
                                        .or_insert(0.0) += weight * prob;
                                }
                                continue;
                            }
                            other => {
                                for (changed, skipped, prob) in
                                    self.enemy_damage(&states, &stopped, &other)?
                                {
                                    *following
                                        .entry((changed, skipped, vitals, before))
                                        .or_insert(0.0) += weight * prob;
                                }
                                continue;
                            }
                        }
                        *following
                            .entry((states, stopped, vitals, before))
                            .or_insert(0.0) += weight;
                    }
                    if following.len() > MAX_BRANCHES {
                        return Err(());
                    }
                    branches = following;
                    if branches
                        .keys()
                        .all(|(st, _, v, _)| v.hp == 0 || self.battle_over(st))
                    {
                        break;
                    }
                }
                Ok(())
            })();

            if run.is_err() {
                return EndOutcome::empty();
            }
            for ((states, _, vitals, before), weight) in branches {
                let vit = vitals.hp;
                let res = if vit != 0 && self.battle_over(&states) {
                    self.victory(vit, vitals.max_hp)
                } else {
                    self.fixed_hp(vit, before)
                };
                results.push((weight, res));
            }
            self.combine_endings(&results)
        }

        fn combine_endings(&self, results: &[(f64, EndOutcome)]) -> EndOutcome {
            if results.len() == 1 {
                return results[0].1.clone();
            }
            if results.is_empty() || results.iter().any(|(_, r)| r.end_hp_mean.is_none()) {
                return EndOutcome::empty();
            }
            let blocks: HashSet<Option<i64>> = results
                .iter()
                .map(|(_, r)| r.end_block_before_attacks)
                .collect();
            let low = results
                .iter()
                .filter_map(|(_, r)| r.end_hp_min)
                .min()
                .unwrap();
            let high = results
                .iter()
                .filter_map(|(_, r)| r.end_hp_max)
                .max()
                .unwrap();
            let mean = if low == high {
                low as f64
            } else {
                let num_terms: Vec<f64> = results
                    .iter()
                    .map(|(w, r)| w * r.end_hp_mean.unwrap())
                    .collect();
                let den_terms: Vec<f64> = results.iter().map(|(w, _)| *w).collect();
                fsum(&num_terms) / fsum(&den_terms)
            };
            let blk = if blocks.len() == 1 {
                *blocks.iter().next().unwrap()
            } else {
                None
            };
            EndOutcome {
                end_hp: if low == high { Some(low) } else { None },
                end_hp_loss: if low == high {
                    Some(self.hp - low)
                } else {
                    None
                },
                end_block_before_attacks: blk,
                end_hp_min: Some(low),
                end_hp_max: Some(high),
                end_hp_mean: Some(mean),
            }
        }

        fn generate_shivs(
            &self,
            card: &Arc<CardItem>,
            piles_in: &PreviewPiles,
            next_id: &mut usize,
        ) -> Result<PreviewPiles, ()> {
            let count = stat_i64(&card.data, "Cards").ok_or(())?;
            let mut present: HashSet<String> = piles_in
                .hand
                .iter()
                .chain(piles_in.draw.iter())
                .chain(piles_in.discard.iter())
                .map(|c| c.ref_str.clone())
                .collect();
            let mut piles = piles_in.clone();
            for i in 0..count {
                let mut rstr = format!("generated_shiv:{}:{i}", card.ref_str);
                while present.contains(&rstr) {
                    rstr.push_str(":0");
                }
                present.insert(rstr.clone());
                let mut d = Map::new();
                d.insert("ref".into(), json!(rstr));
                d.insert("content_id".into(), json!("CARD.SHIV"));
                d.insert("card_type".into(), json!("Attack"));
                d.insert("target_type".into(), json!("AnyEnemy"));
                d.insert("cost".into(), json!(0));
                d.insert("keywords".into(), json!(["Exhaust"]));
                d.insert("turn_end_in_hand".into(), json!(false));
                d.insert("stats".into(), json!({"Damage": 4}));
                let cid = *next_id;
                *next_id += 1;
                let shiv = Arc::new(CardItem {
                    id: cid,
                    ref_str: rstr,
                    data: d,
                });
                if piles.hand.len() < 10 {
                    piles.hand.push(shiv);
                } else {
                    piles.discard.push(shiv);
                }
            }
            Ok(piles)
        }

        fn card_pile_results(
            &self,
            card: &Arc<CardItem>,
            piles_in: &PreviewPiles,
            shield: i64,
            selected: Option<&Arc<CardItem>>,
            top_callback: bool,
            next_id: &mut usize,
        ) -> Result<Vec<(PreviewPiles, i64, usize, f64)>, ()> {
            let mut piles = piles_in.clone();
            let name = local_id(&card.data);
            if matches!(name, "SURVIVOR" | "HOLOGRAM") {
                let options = if name == "SURVIVOR" {
                    &piles.hand
                } else {
                    &piles.discard
                };
                let choice = selected
                    .cloned()
                    .or_else(|| (options.len() == 1).then(|| Arc::clone(&options[0])));
                if let Some(ch) = choice {
                    if name == "SURVIVOR" {
                        if !quiet_discard(&ch.data, &self.cat.quiet_discard) {
                            return Err(());
                        }
                        piles = piles.remove_from_hand(ch.id);
                        piles.discard.push(ch);
                    } else if piles.hand.len() < 10 {
                        piles.hand.push(Arc::clone(&ch));
                        piles.discard.retain(|c| c.id != ch.id);
                    }
                }
            }
            if SHIV_GENERATORS.contains(&name) {
                piles = self.generate_shivs(card, &piles, next_id)?;
            }
            let mut requested: i64 = 0;
            if self.can_draw_on_play
                && piles.hand.len() < 10
                && (piles.draw.len() > piles.prefix.len() || !piles.discard.is_empty())
            {
                requested = swift_draws(&card.data).ok_or(())?;
                if self.cat.draw.contains(name) {
                    requested += stat_i64(&card.data, "Cards").ok_or(())?;
                } else if name == "ESCAPE_PLAN" {
                    requested += 1;
                }
            }
            let req_u = requested.max(0) as usize;
            if req_u > 0 && !top_callback && self.auto_powers.is_empty() && name != "ESCAPE_PLAN" {
                let remaining: Vec<&Arc<CardItem>> = piles
                    .draw
                    .iter()
                    .filter(|c| !piles.prefix.iter().any(|p| p.id == c.id))
                    .chain(piles.discard.iter())
                    .collect();
                let all_quiet = remaining.iter().all(|c| {
                    regular(&c.data, false)
                        && self.cat.quiet_draw.contains(local_id(&c.data))
                        && !is_truthy(c.data.get("turn_end_in_hand"))
                        && !has_keyword(&c.data, "Ethereal")
                });
                if all_quiet {
                    let count = req_u.min(10 - piles.hand.len()).min(remaining.len());
                    let mut fp = piles.finish_play(card, next_id);
                    fp.quiet_draw_count = count;
                    return Ok(vec![(fp, shield, count, 1.0)]);
                }
            }
            let opts = draw_options(&piles, req_u, &self.cat.escape_draws)?;
            let mut out = Vec::with_capacity(opts.len());
            for (final_p, drawn, w) in opts {
                let mut block_gained = shield;
                if name == "ESCAPE_PLAN" {
                    block_gained = 0;
                    if let Some(first) = drawn.first() {
                        let dt = first
                            .data
                            .get("card_type")
                            .and_then(|v| v.as_str())
                            .ok_or(())?;
                        if dt == "Skill" {
                            block_gained = num_i64(&card.data, "displayed_block").ok_or(())?;
                        }
                    }
                }
                let fp = final_p.finish_play(card, next_id);
                out.push((fp, block_gained, drawn.len(), w));
            }
            Ok(out)
        }

        fn automatic_plays(
            &self,
            piles: &PreviewPiles,
            powers_left: &[&str],
            order: &[(Arc<CardItem>, i64)],
            weight: f64,
            next_id: &mut usize,
            out: &mut Vec<(PreviewPiles, Vec<(Arc<CardItem>, i64)>, f64)>,
        ) -> Result<(), ()> {
            if powers_left.is_empty() || piles.hand.is_empty() {
                out.push((piles.clone(), order.to_vec(), weight));
                return Ok(());
            }
            if order.len() >= MAX_BRANCHES {
                return Err(());
            }
            let power = powers_left[0];
            let mut eligible: Vec<Arc<CardItem>> = piles
                .hand
                .iter()
                .filter(|c| {
                    !has_keyword(&c.data, "Unplayable")
                        && (power == "SIMPLETON_POWER"
                            || c.data.get("card_type").and_then(|v| v.as_str()) == Some("Attack"))
                })
                .cloned()
                .collect();
            if power == "SIMPLETON_POWER" && !eligible.is_empty() {
                let mut costs: Vec<(i64, Arc<CardItem>)> = Vec::with_capacity(eligible.len());
                for c in eligible {
                    let cost = if is_truthy(c.data.get("x_cost")) {
                        999_999_999
                    } else {
                        num_i64(&c.data, "cost").ok_or(())?
                    };
                    costs.push((cost, c));
                }
                let lowest = costs.iter().map(|(c, _)| *c).min().unwrap();
                eligible = costs
                    .into_iter()
                    .filter(|(c, _)| *c == lowest)
                    .map(|(_, card)| card)
                    .collect();
            }
            if eligible.is_empty() {
                let rem: Vec<&str> = powers_left
                    .iter()
                    .copied()
                    .filter(|&p| p != power)
                    .collect();
                return self.automatic_plays(piles, &rem, order, weight, next_id, out);
            }
            let n_elig = eligible.len() as f64;
            let mut group_keys: Vec<String> = Vec::new();
            let mut groups: HashMap<String, Vec<Arc<CardItem>>> = HashMap::new();
            for c in eligible {
                let lname = local_id(&c.data);
                if !self.cat.auto_cards.contains(lname) || !regular(&c.data, false) {
                    return Err(());
                }
                let inv_ref = if lname == "I_AM_INVINCIBLE" {
                    Some(c.ref_str.as_str())
                } else {
                    None
                };
                let gkey = serde_json::to_string(&json!([
                    lname,
                    c.data.get("upgrade_level"),
                    c.data.get("displayed_block"),
                    c.data.get("cost"),
                    c.data.get("x_cost"),
                    c.data.get("stats"),
                    c.data.get("public_previews"),
                    c.data.get("keywords"),
                    c.data.get("exhaust_on_next_play"),
                    c.data.get("enchantment"),
                    c.data.get("enchantment_block"),
                    swift_draws(&c.data),
                    inv_ref,
                ]))
                .unwrap();
                if !groups.contains_key(&gkey) {
                    group_keys.push(gkey.clone());
                }
                groups.entry(gkey).or_default().push(c);
            }
            for gk in group_keys {
                let copies = &groups[&gk];
                let c = &copies[0];
                let lname = local_id(&c.data);
                let shield = if self.cat.auto_blocks.contains(lname) && lname != "ESCAPE_PLAN" {
                    num_i64(&c.data, "displayed_block").ok_or(())?
                } else {
                    0
                };
                let removed = piles.remove_from_hand(c.id);
                let results = self.card_pile_results(c, &removed, shield, None, false, next_id)?;
                for (fp, sh, _, chance) in results {
                    let mut norder = order.to_vec();
                    norder.push((Arc::clone(c), sh));
                    self.automatic_plays(
                        &fp,
                        &powers_left[1..],
                        &norder,
                        weight * (copies.len() as f64) / n_elig * chance,
                        next_id,
                        out,
                    )?;
                }
            }
            Ok(())
        }

        fn shuffled_callbacks(
            &self,
            initial: &PreviewPiles,
            piles: &PreviewPiles,
            previous: Option<&str>,
        ) -> Result<Vec<(Vec<String>, f64)>, ()> {
            let listeners = |pile: &[Arc<CardItem>]| -> Vec<String> {
                pile.iter()
                    .filter(|c| local_id(&c.data) == "I_AM_INVINCIBLE")
                    .map(|c| c.ref_str.clone())
                    .collect()
            };
            let init_prefix_inv: HashSet<String> = listeners(&initial.prefix).into_iter().collect();
            let in_draw: HashSet<String> = listeners(&initial.draw)
                .into_iter()
                .filter(|r| !init_prefix_inv.contains(r))
                .collect();
            let original_hand = listeners(&initial.hand);
            let cur_draw_inv: HashSet<String> = listeners(&piles.draw).into_iter().collect();
            if previous.is_none()
                && !self.hand_order_known
                && original_hand
                    .iter()
                    .filter(|r| cur_draw_inv.contains(*r))
                    .count()
                    > 1
            {
                return Err(());
            }
            let mut known: Vec<String> = original_hand;
            if let Some(fd) = &piles.first_depleted {
                for r in fd {
                    if in_draw.contains(r) {
                        known.push(r.clone());
                    }
                }
            }
            if let Some(prev) = previous {
                let pos = known.iter().position(|r| r == prev).ok_or(())?;
                known = known[pos + 1..].to_vec();
            }
            let cur_prefix_inv: HashSet<String> = listeners(&piles.prefix).into_iter().collect();
            let mut reachable: HashSet<String> = cur_draw_inv
                .into_iter()
                .filter(|r| !cur_prefix_inv.contains(r))
                .collect();
            reachable.extend(listeners(&piles.discard));
            let discard: Vec<String> = listeners(&initial.discard)
                .into_iter()
                .filter(|r| reachable.contains(r))
                .collect();
            if discard.len() > 5 {
                return Err(());
            }
            let prob = 1.0 / factorial_f64(discard.len());
            let mut out = Vec::new();
            for perm in permutations_usize(discard.len()) {
                let mut seq = known.clone();
                for idx in perm {
                    seq.push(discard[idx].clone());
                }
                out.push((seq, prob));
            }
            Ok(out)
        }

        fn invincible_sequences(
            &self,
            initial: &PreviewPiles,
            piles: &PreviewPiles,
            order: &[Arc<CardItem>],
            weight: f64,
            callbacks: Option<&[String]>,
            next_id: &mut usize,
            out: &mut Vec<(PreviewPiles, Vec<Arc<CardItem>>, f64)>,
        ) -> Result<(), ()> {
            let has_remaining = piles.draw.iter().any(|c| {
                local_id(&c.data) == "I_AM_INVINCIBLE"
                    && !piles.prefix.iter().any(|p| p.id == c.id)
                    && callbacks.map_or(true, |cb| cb.iter().any(|r| r == &c.ref_str))
            });
            if !has_remaining {
                out.push((piles.clone(), order.to_vec(), weight));
                return Ok(());
            }
            if piles.first_depleted.is_some() && callbacks.is_none() {
                let prev = order.last().map(|c| c.ref_str.as_str());
                for (pending, chance) in self.shuffled_callbacks(initial, piles, prev)? {
                    self.invincible_sequences(
                        initial,
                        piles,
                        order,
                        weight * chance,
                        Some(&pending),
                        next_id,
                        out,
                    )?;
                }
                return Ok(());
            }
            if order.len() >= MAX_BRANCHES {
                return Err(());
            }
            let tops = possible_top_cards(
                &piles.draw,
                piles.memory.as_deref().map(Vec::as_slice),
                &piles.prefix,
            );
            if tops.is_empty() {
                return Err(());
            }
            let n_tops = tops.len() as f64;
            let triggers: Vec<Arc<CardItem>> = tops
                .iter()
                .filter(|c| {
                    local_id(&c.data) == "I_AM_INVINCIBLE"
                        && callbacks.map_or(true, |cb| cb.iter().any(|r| r == &c.ref_str))
                })
                .cloned()
                .collect();
            if triggers.len() < tops.len() {
                out.push((
                    piles.clone(),
                    order.to_vec(),
                    weight * ((tops.len() - triggers.len()) as f64) / n_tops,
                ));
            }
            for c in triggers {
                if !regular(&c.data, false) {
                    return Err(());
                }
                let mut off_top = piles.clone();
                off_top.prefix.push(Arc::clone(&c));
                let res = self.card_pile_results(&c, &off_top, 0, None, true, next_id)?;
                for (fp, _, _, chance) in res {
                    let mut norder = order.to_vec();
                    norder.push(Arc::clone(&c));
                    let prob = weight * chance / n_tops;
                    let pending_owned: Option<Vec<String>> = callbacks.map(|cb| {
                        let pos = cb.iter().position(|r| r == &c.ref_str).unwrap();
                        cb[pos + 1..].to_vec()
                    });
                    self.invincible_sequences(
                        initial,
                        &fp,
                        &norder,
                        prob,
                        pending_owned.as_deref(),
                        next_id,
                        out,
                    )?;
                }
            }
            Ok(())
        }

        fn ending(
            &self,
            piles_in: &PreviewPiles,
            init_states: &[FoeState],
            next_id: &mut usize,
        ) -> EndOutcome {
            if !self.healthy {
                return EndOutcome::empty();
            }
            let mut total_stacks: i64 = 0;
            let mut powers_left_owned: Vec<String> = Vec::new();
            let mut seen_p: HashSet<&str> = HashSet::new();
            for &row in self.auto_powers {
                let pname = local_id(row);
                if !seen_p.insert(pname) {
                    continue;
                }
                let st = self.own_get(pname);
                total_stacks += st;
                if total_stacks > 256 {
                    return EndOutcome::empty();
                }
                for _ in 0..st {
                    powers_left_owned.push(pname.to_owned());
                }
            }
            let mut powers_left: Vec<&str> =
                powers_left_owned.iter().map(String::as_str).collect();
            if let Some(ac) = self.active_card {
                if !powers_left.is_empty() {
                    let phase = ac.data.get("resolving_post_play").and_then(|v| v.as_bool());
                    let Some(ph) = phase else {
                        return EndOutcome::empty();
                    };
                    if ph {
                        let inv_cnt = piles_in
                            .hand
                            .iter()
                            .chain(piles_in.draw.iter())
                            .chain(piles_in.discard.iter())
                            .filter(|c| local_id(&c.data) == "I_AM_INVINCIBLE")
                            .count();
                        if inv_cnt > 1 {
                            return EndOutcome::empty();
                        }
                        let mut rem = num_strict_int(&ac.data, "remaining_auto_plays");
                        if rem.is_none() && powers_left.len() == 1 {
                            rem = Some(0);
                        }
                        let Some(r) = rem else {
                            return EndOutcome::empty();
                        };
                        if !(0 <= r && (r as usize) < powers_left.len()) {
                            return EndOutcome::empty();
                        }
                        let keep = r as usize;
                        powers_left = powers_left[powers_left.len() - keep..].to_vec();
                    }
                }
            }

            let mut piles = piles_in.clone();
            piles.first_depleted = None;
            let mut auto_out = Vec::new();
            if self
                .automatic_plays(&piles, &powers_left, &[], 1.0, next_id, &mut auto_out)
                .is_err()
            {
                return EndOutcome::empty();
            }
            let mut outcomes: Vec<(f64, EndOutcome)> = Vec::new();
            for (final_p, order, chance) in auto_out {
                let mut inv_out = Vec::new();
                if self
                    .invincible_sequences(&piles, &final_p, &[], 1.0, None, next_id, &mut inv_out)
                    .is_err()
                {
                    return EndOutcome::empty();
                }
                for (fp, top, w) in inv_out {
                    if outcomes.len() >= MAX_BRANCHES {
                        return EndOutcome::empty();
                    }
                    let res = self.settle(fp.quiet_draw_count, &fp.hand, &order, &top, init_states);
                    if res.end_hp_mean.is_none() {
                        return EndOutcome::empty();
                    }
                    outcomes.push((chance * w, res));
                }
            }
            self.combine_endings(&outcomes)
        }
    }

    let orb_slots_slice = by_type.get("orb_slots").map(Vec::as_slice).unwrap_or(&[]);
    let init_states: Vec<FoeState> = enemy_refs.iter().map(|r| foe_state(r)).collect();

    let ctx = Ctx {
        cat,
        player,
        player_ref,
        hp: hp_opt.unwrap_or(0),
        block: block_opt.unwrap_or(0),
        limit,
        ascension,
        healthy,
        enemies: &enemies,
        enemy_refs: &enemy_refs,
        primary: &primary,
        powers: &powers,
        power_rows: &power_rows,
        own_opt,
        own_rows: &own_rows,
        relics: &relics,
        relics_order: &relics_order,
        orbs: &orbs,
        orb_slots: orb_slots_slice,
        icons: &icons,
        hits: &hits,
        howls: &howls,
        auto_powers: &auto_powers,
        active_card: active_card.as_ref(),
        pool_cards: &pool_cards,
        can_draw_on_play,
        hand_order_known,
        curse_caster: curse_caster.as_deref(),
        player_turn,
        guard_wuppy,
        guard_osty,
        fairies,
        rod,
        rod_first,
        loss_left: loss_left_opt.unwrap_or(INF),
        loss_cap: loss_cap_opt.unwrap_or(INF),
        tongue: tongue.is_some(),
        tongue_ready: tongue_ready_opt.unwrap_or(0) != 0,
        chip: chip.is_some(),
        chip_ready,
    };

    let now_outcome = if selecting {
        let srefs: Vec<&str> = selection
            .and_then(|s| s.get("selected_refs"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
            .unwrap_or_default();
        if srefs.len() > 1 || (!srefs.is_empty() && !choices.contains_key(srefs[0])) {
            EndOutcome::empty()
        } else {
            let sel = srefs.first().and_then(|&r| choices.get(r));
            let ac = active_card.as_ref().unwrap();
            match ctx.card_pile_results(ac, &piles_now, 0, sel, false, &mut next_card_id) {
                Err(()) => EndOutcome::empty(),
                Ok(opts) => {
                    let mut outcomes = Vec::new();
                    let mut ok = true;
                    for (p, _, _, w) in opts {
                        if outcomes.len() >= MAX_BRANCHES {
                            ok = false;
                            break;
                        }
                        outcomes.push((w, ctx.ending(&p, &init_states, &mut next_card_id)));
                    }
                    if ok {
                        ctx.combine_endings(&outcomes)
                    } else {
                        EndOutcome::empty()
                    }
                }
            }
        }
    } else {
        ctx.ending(&piles_now, &init_states, &mut next_card_id)
    };

    // Direct action forecasts
    let direct_draw = |card: &Map<String, Value>, resolving: bool| -> Option<i64> {
        let name = local_id(card);
        let mut size = if resolving {
            hand_by_ref.len() as i64
        } else {
            hand_by_ref.len() as i64 - 1
        };
        let mut available = pool_cards.len() as i64;
        if name == "SURVIVOR" && size != 0 {
            size -= 1;
            available += 1;
        } else if name == "HOLOGRAM" && !discard_by_ref.is_empty() && size < 10 {
            size += 1;
            available -= 1;
        }
        if SHIV_GENERATORS.contains(&name) {
            let generated = stat_i64(card, "Cards")?;
            available += (size + generated - 10).max(0);
            size += generated;
        }
        let sadness = if name == "OPTIMISM" {
            hand_by_ref
                .values()
                .filter(|c| local_id(&c.data) == "SADNESS")
                .count() as i64
        } else {
            0
        };
        size -= sadness;
        if !can_draw_on_play || size >= 10 || available == 0 {
            return Some(0);
        }
        let count: Option<i64> = if name == "TRICK_SHOT" {
            match num_i64(player, "available_arrows") {
                None => None,
                Some(0) => Some(0),
                Some(_) => stat_i64(card, "Cards"),
            }
        } else if name == "OPTIMISM" {
            if sadness != 0
                && (relics.contains_key("CHARONS_ASHES")
                    || own_opt.contains_key("JUGGERNAUT_POWER")
                    || hand_by_ref
                        .values()
                        .any(|c| local_id(&c.data) == "SADNESS" && !regular(&c.data, false)))
            {
                return None;
            }
            Some(sadness)
        } else if cat.draw.contains(name) {
            stat_i64(card, "Cards")
        } else {
            Some(if name == "ESCAPE_PLAN" { 1 } else { 0 })
        };
        let sw = swift_draws(card);
        match (count, sw) {
            (Some(c), Some(s)) => Some((c + s).min(10 - size).min(available)),
            _ => None,
        }
    };

    let plasma_energy = |name: &str| -> Option<i64> {
        if !matches!(name, "ZAP" | "DUALCAST")
            || orbs.is_empty()
            || local_id(orbs[0]) != "PLASMA_ORB"
        {
            return Some(0);
        }
        if name == "ZAP" {
            let capacity = if orb_slots_slice.len() == 1 {
                num_i64(orb_slots_slice[0], "capacity")?
            } else {
                return None;
            };
            if capacity < orbs.len() as i64 {
                return None;
            }
            if capacity != orbs.len() as i64 {
                return Some(0);
            }
        }
        let gain = stat_i64(orbs[0], "evoke")?;
        Some(gain * if name == "DUALCAST" { 2 } else { 1 })
    };

    let relics_direct_ok = relics.keys().all(|k| cat.relics.contains(k));
    let own_direct_ok = own_opt.keys().all(|k| cat.player_powers.contains(k));

    let after_card = |card: &Map<String, Value>, action: &Map<String, Value>| -> Map<String, Value> {
        let mut res = Map::new();
        let name = local_id(card);
        let current_card = matches!(name, "TWIN_SHOT" | "TRICK_SHOT" | "OPTIMISM");
        if (!cat.simple.contains(name) && !current_card)
            || !regular(card, false)
            || !relics_direct_ok
            || !own_direct_ok
        {
            return res;
        }
        let cost = num_i64(card, "cost");
        let x_cost = is_truthy(card.get("x_cost"));
        let mut rem_en: Option<Option<i64>> = None; // None = not set, Some(None) = Null, Some(Some(v)) = v
        if let (Some(c), Some(e)) = (cost, energy_opt) {
            if !x_cost {
                rem_en = Some(Some((e - c).max(0)));
            }
        }
        if x_cost && energy_opt.is_some() {
            rem_en = Some(if !is_truthy(card.get("modifiers")) {
                Some(0)
            } else {
                None
            });
        }
        if let Some(Some(cur_e)) = rem_en {
            if cat
                .card_steps
                .get(name)
                .map_or(false, |st| st.iter().any(|s| s == "energy"))
            {
                rem_en = Some(stat_i64(card, "Energy").map(|g| cur_e + g));
            }
        }
        if let Some(Some(cur_e)) = rem_en {
            if matches!(name, "ZAP" | "DUALCAST") {
                rem_en = Some(plasma_energy(name).map(|g| cur_e + g));
            }
        }
        if let Some(v) = rem_en {
            res.insert(
                "remaining_energy".into(),
                v.map_or(Value::Null, |x| json!(x)),
            );
        }

        let awaiting_choice = (name == "SURVIVOR" && hand_by_ref.len() > 2)
            || (name == "HOLOGRAM" && discard_by_ref.len() > 1);
        let drawn_val = if awaiting_choice {
            Some(0)
        } else {
            direct_draw(card, false)
        };
        res.insert(
            "cards_drawn".into(),
            drawn_val.map_or(Value::Null, |x| json!(x)),
        );
        if name == "SURVIVOR" {
            res.insert("pending_discard".into(), json!(awaiting_choice));
        }
        if SHIV_GENERATORS.contains(&name) {
            res.insert(
                "cards_generated".into(),
                stat_i64(card, "Cards").map_or(Value::Null, |x| json!(x)),
            );
        }
        let is_adroit =
            card.get("enchantment").and_then(|v| v.as_str()) == Some("ENCHANTMENT.ADROIT");
        if cat.block.contains(name) || is_adroit {
            let mut shield = if cat.block.contains(name) {
                num_i64(card, "displayed_block")
            } else {
                Some(0)
            };
            if name == "CHO_LIMBS" {
                shield = shield.map(|s| s * 2);
            }
            if name == "ESCAPE_PLAN" {
                if drawn_val == Some(0) {
                    shield = Some(0);
                } else {
                    let tops: Vec<Arc<CardItem>> = if !draw_pile.is_empty() {
                        possible_top_cards(
                            &draw_pile,
                            piles_now.memory.as_deref().map(Vec::as_slice),
                            &[],
                        )
                    } else {
                        discard_by_ref.values().cloned().collect()
                    };
                    let mut types: HashSet<Option<&str>> = HashSet::new();
                    for c in &tops {
                        types.insert(c.data.get("card_type").and_then(|v| v.as_str()));
                    }
                    if types.is_empty()
                        || types.contains(&None)
                        || (types.contains(&Some("Skill")) && types.len() > 1)
                    {
                        shield = None;
                    } else if !types.contains(&Some("Skill")) {
                        shield = Some(0);
                    }
                }
            }
            if is_adroit && !awaiting_choice {
                let extra = num_i64(card, "enchantment_block");
                shield = match (shield, extra) {
                    (Some(s), Some(ex)) => Some(s + ex),
                    _ => None,
                };
            }
            res.insert("block_gained".into(), shield.map_or(Value::Null, |x| json!(x)));
        }

        if cat.attacks.contains(name) || matches!(name, "TWIN_SHOT" | "TRICK_SHOT") {
            res.insert("target_killed".into(), Value::Null);
            let previews = action
                .get("public_previews")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let draws = drawn_val;
            if draws.is_some_and(|d| d != 0)
                && (enemies.len() == 1
                    || card.get("target_type").and_then(|v| v.as_str()) != Some("AnyEnemy"))
            {
                res.insert("cards_drawn".into(), Value::Null);
            }
            if previews.is_empty() {
                return res;
            }
            let mut killed: HashMap<&str, bool> = HashMap::new();
            for pv in previews {
                let Some(pm) = pv.as_object() else {
                    return res;
                };
                let trefs = pm.get("target_refs").and_then(|v| v.as_array());
                if !trefs.map_or(false, |a| a.len() == 1)
                    || pm.get("hit_scope").and_then(|v| v.as_str()) != Some("guaranteed")
                {
                    return res;
                }
                let Some(tr) = trefs.unwrap()[0].as_str() else {
                    return res;
                };
                if !enemies.contains_key(tr) {
                    return res;
                }
                let n_hits = num_strict_int(pm, "hits");
                let damage = num_i64(pm, "damage");
                let foe = enemies[tr];
                let mut st = foe_state(tr);
                let foe_p = powers.get(tr);
                let p_ok = foe_p.map_or(true, |m| {
                    m.keys().all(|k| cat.foe_powers.contains(k)) && !m.contains_key("THORNS_POWER")
                });
                if !cat.direct_enemies.contains(local_id(foe))
                    || !visible_hp(tr)
                    || st.has_none()
                    || n_hits.is_none()
                    || damage.is_none()
                    || !p_ok
                {
                    return res;
                }
                let dmg = damage.unwrap();
                for _ in 0..n_hits.unwrap() {
                    hit_foe(&mut st, dmg, false);
                    if st.hp == Some(0) {
                        break;
                    }
                }
                killed.insert(tr, st.hp == Some(0));
                if own_get("YAH_POWER") != 0
                    && foe_p.map_or(false, |m| m.contains_key("IMPALED_POWER"))
                {
                    res.insert("remaining_energy".into(), Value::Null);
                }
            }
            if killed.len() == 1 {
                let v = *killed.values().next().unwrap();
                res.insert("target_killed".into(), json!(v));
            }
            let all_dead =
                killed.len() == enemies.len() && killed.values().all(|&v| v);
            let final_draws = if all_dead { Some(0) } else { draws };
            res.insert(
                "cards_drawn".into(),
                final_draws.map_or(Value::Null, |x| json!(x)),
            );
        }
        res
    };

    let after_potion = |potion: &Map<String, Value>, action: &Map<String, Value>| -> Map<String, Value> {
        let mut res = Map::new();
        let name = local_id(potion);
        if !relics_direct_ok || !own_direct_ok {
            return res;
        }
        let mut gain: Option<i64> = Some(0);
        match name {
            "BLOCK_POTION" | "FORTIFIER" => {
                let extra = if name == "FORTIFIER" {
                    block_opt.map(|b| 2 * b)
                } else {
                    stat_i64(potion, "Block")
                };
                let mult = own_opt
                    .get("SHADOWMELD_POWER")
                    .copied()
                    .unwrap_or(Some(0));
                if let (Some(ex), Some(m)) = (extra, mult) {
                    res.insert("block_gained".into(), json!(ex * (1i64 << m.max(0))));
                }
            }
            "ENERGY_POTION" => {
                gain = stat_i64(potion, "Energy");
            }
            "BLOOD_POTION" | "AMBERGRIS" => {
                let (Some(lim), Some(pct), Some(h)) = (limit, stat_f64(potion, "HealPercent"), hp_opt)
                else {
                    return res;
                };
                let healed = (lim - h).min(((lim as f64) * pct / 100.0) as i64);
                res.insert("hp_healed".into(), json!(healed));
            }
            "FIRE_POTION" | "POTION_SHAPED_ROCK" | "EXPLOSIVE_AMPOULE" => {
                let targets: Vec<&str> = if name == "EXPLOSIVE_AMPOULE" {
                    enemies.keys().map(String::as_str).collect()
                } else {
                    action
                        .get("target_refs")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                        .unwrap_or_default()
                };
                let Some(dmg) = stat_i64(potion, "Damage") else {
                    return res;
                };
                if targets.is_empty() || !targets.iter().all(|&r| enemies.contains_key(r)) {
                    return res;
                }
                if targets.len() == 1 {
                    let tr = targets[0];
                    let mut st = foe_state(tr);
                    let foe_p = powers.get(tr);
                    let p_ok = foe_p.map_or(true, |m| m.keys().all(|k| cat.foe_powers.contains(k)));
                    if !st.has_none()
                        && visible_hp(tr)
                        && cat.direct_enemies.contains(local_id(enemies[tr]))
                        && p_ok
                    {
                        hit_foe(&mut st, dmg, false);
                        res.insert("target_killed".into(), json!(st.hp == Some(0)));
                    }
                }
            }
            _ => return res,
        }
        res.insert("cards_drawn".into(), json!(0));
        let rem_e = match (energy_opt, gain) {
            (Some(e), Some(g)) => json!(e + g),
            _ => Value::Null,
        };
        res.insert("remaining_energy".into(), rem_e);
        res
    };

    let mut belt: HashMap<&str, &Map<String, Value>> = HashMap::new();
    for &p in by_type.get("potion").map(Vec::as_slice).unwrap_or(&[]) {
        if let Some(r) = p.get("ref").and_then(|v| v.as_str()) {
            belt.insert(r, p);
        }
    }

    let sel_refs_len = selection
        .and_then(|s| s.get("selected_refs"))
        .and_then(|v| v.as_array())
        .map_or(0, Vec::len);

    let mut actions = Vec::with_capacity(bank.len());
    for action in bank {
        let verb = action.get("verb").and_then(|v| v.as_str()).unwrap_or("");
        let srefs = action.get("source_refs").and_then(|v| v.as_array());
        let source = srefs.and_then(|a| (a.len() == 1).then(|| a[0].as_str()).flatten());
        let effs = if verb == "PLAY_CARD" {
            source
                .and_then(|s| hand_by_ref.get(s))
                .map(|c| after_card(&c.data, &action))
                .unwrap_or_default()
        } else if verb == "USE_POTION" {
            source
                .and_then(|s| belt.get(s))
                .map(|&p| after_potion(p, &action))
                .unwrap_or_default()
        } else if selecting
            && verb == "FINISH_SELECTION"
            && (sel_refs_len == 1 || choices.len() == 1)
        {
            let ac = active_card.as_ref().unwrap();
            let mut m = Map::new();
            m.insert(
                "remaining_energy".into(),
                energy_opt.map_or(Value::Null, |x| json!(x)),
            );
            m.insert(
                "cards_drawn".into(),
                direct_draw(&ac.data, true).map_or(Value::Null, |x| json!(x)),
            );
            if ac.data.get("enchantment").and_then(|v| v.as_str()) == Some("ENCHANTMENT.ADROIT") {
                m.insert(
                    "block_gained".into(),
                    num_i64(&ac.data, "enchantment_block").map_or(Value::Null, |x| json!(x)),
                );
            }
            m
        } else {
            Map::new()
        };
        if effs.is_empty() {
            actions.push(action);
        } else {
            let mut merged = action;
            for (k, v) in effs {
                merged.insert(k, v);
            }
            actions.push(merged);
        }
    }

    (now_outcome.to_map(), actions)
}
