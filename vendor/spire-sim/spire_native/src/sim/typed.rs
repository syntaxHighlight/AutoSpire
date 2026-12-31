//! Strongly-typed observation entities and relations for the hot training path.
//! Eliminates per-decision `serde_json::Map<String, Value>` / `Vec<Value>` allocations
//! while preserving exact feature parity with the diagnostic JSON projection.

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedRelation {
    pub source: String,
    pub target: String,
    pub role: &'static str,
    pub position: Option<i32>,
}

impl TypedRelation {
    pub fn new(source: impl Into<String>, target: impl Into<String>, role: &'static str) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            role,
            position: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TypedRelic {
    pub content_id: String,
    pub relic_status: &'static str,
    pub counter_visible: bool,
    pub is_melted: bool,
    pub counter: Option<i64>,
    pub stat_override: Option<(&'static str, i64)>,
    pub flashes_this_combat: Option<i64>,
    pub flashes_this_round: Option<i64>,
    pub remaining: Option<i64>,
    pub needs_attack: Option<bool>,
    pub needs_skill: Option<bool>,
    pub needs_power: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct TypedPotion {
    pub reference: String,
    pub content_id: String,
    pub slot: i64,
}

#[derive(Clone, Debug, Default)]
pub struct PlayerCombatCounters {
    pub cards_played_this_turn: u32,
    pub attacks_played_this_turn: u32,
    pub skills_played_this_turn: u32,
    pub powers_played_this_turn: u32,
    pub cards_finished_this_turn: u32,
    pub cards_drawn_this_turn: u16,
    pub cards_discarded_this_turn: u16,
    pub cards_exhausted_this_turn: u32,
    pub energy_spent_this_turn: i32,
    pub orbs_channeled_this_combat: u32,
    pub play_series_this_turn: u32,
    pub attacks_finished_this_turn: u32,
    pub skills_finished_this_turn: u32,
    pub shivs_finished_this_turn: u32,
    pub manual_plays_finished_this_turn: u32,
    pub extra_draws_this_turn: u16,
    pub stars_gained_this_turn: u32,
    pub osty_attacks_this_turn: i32,
    pub doom_applications_this_turn: u32,
    pub cards_finished_this_combat: u32,
    pub ethereal_cards_finished_this_combat: u32,
    pub status_cards_drawn_this_turn: u16,
    pub cards_bound_this_turn: u32,
    pub card_block_gains_this_turn: usize,
    pub lightning_channeled_this_combat: u16,
    pub cards_generated_this_combat: u32,
    pub cards_drawn_this_combat: u16,
    pub cards_exhausted_this_combat: u32,
    pub hp_loss_events_this_combat: u32,
    pub unblocked_hits_last_player_turn: u32,
    pub unblocked_hits_this_turn: u32,
    pub player_turn_number: u16,
    pub melody_wah_this_turn: u8,
    pub melody_cho_this_turn: u8,
    pub melody_ki_this_turn: u8,
    pub arrow_capacity: Option<usize>,
    pub available_arrows: Option<i32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct NonCombatMacroSummary {
    pub deck_size: u32,
    pub deck_attack_count: u32,
    pub deck_skill_count: u32,
    pub deck_power_count: u32,
    pub deck_curse_status_count: u32,
    pub deck_mean_cost: f64,
    pub floors_to_boss: u32,
    pub reachable_elites: u32,
    pub reachable_rests: u32,
    pub reachable_shops: u32,
}

#[derive(Clone, Debug)]
pub struct TypedPlayer {
    pub character: String,
    pub ascension: u8,
    pub act: u8,
    pub floor: i32,
    pub hp: i32,
    pub max_hp: i32,
    pub block: i32,
    pub gold: i32,
    pub energy: Option<i32>,
    pub max_energy: Option<i32>,
    pub stars: Option<i32>,
    pub round: Option<u16>,
    pub capacity: i32,
    pub free_travel: bool,
    pub unlimited_travel: bool,
    pub lost_hp_this_turn: Option<bool>,
    pub counters: Option<PlayerCombatCounters>,
    pub noncombat_summary: Option<NonCombatMacroSummary>,
}

#[derive(Clone, Debug)]
pub struct TypedEnemy {
    pub reference: String,
    pub content_id: String,
    pub hp_display: &'static str,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub block: i32,
    pub known: bool,
    pub position: usize,
    pub hits_from_player_this_turn: u32,
    pub hits_from_allies_this_turn: u32,
}

#[derive(Clone, Debug)]
pub struct TypedSummon {
    pub reference: String,
    pub content_id: String,
    pub hp_display: &'static str,
    pub hp: Option<i32>,
    pub max_hp: Option<i32>,
    pub block: i32,
    pub known: bool,
}

#[derive(Clone, Debug)]
pub struct TypedPower {
    pub content_id: String,
    pub owner_ref: String,
    pub stacks: i32,
    pub counter: Option<i32>,
    pub saved_card: Option<Option<String>>,
    pub used: Option<bool>,
    pub facing: Option<&'static str>,
    pub count: Option<i32>,
    pub remaining: Option<i32>,
    pub stat_overrides: [Option<(&'static str, f64)>; 2],
}

#[derive(Clone, Debug)]
pub struct TypedIntent {
    pub owner_ref: String,
    pub intent: String,
    pub damage: Option<i32>,
    pub hits: Option<i32>,
    pub total_damage: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct TypedOrb {
    pub content_id: &'static str,
    pub position: usize,
    pub passive: i32,
    pub evoke: i32,
}

#[derive(Clone, Debug)]
pub struct TypedOrbSlots {
    pub capacity: u8,
}

#[derive(Clone, Debug)]
pub struct TypedHistoryRule {
    pub content_id: Option<String>,
    pub scope: Option<&'static str>,
    pub enabled: Option<bool>,
    pub known: Option<bool>,
    pub applicable: Option<bool>,
    pub upgrade_level: Option<u32>,
    pub enchantment: Option<String>,
    pub enchantment_amount: Option<i32>,
    pub affliction: Option<String>,
    pub affliction_amount: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct TypedHistoryProbability {
    pub content_id: &'static str,
    pub scope: String,
    pub probability: f64,
}

#[derive(Clone, Debug)]
pub struct TypedSeenElite {
    pub encounter_id: String,
    pub is_last: bool,
}

#[derive(Clone, Debug)]
pub struct TypedPreviousIntent {
    pub owner_ref: String,
    pub known: bool,
    pub applicable: bool,
    pub position: Option<usize>,
    pub intent: Option<String>,
    pub damage: Option<i32>,
    pub hits: Option<i32>,
    pub total_damage: Option<i32>,
    pub history_from_start: bool,
    pub intent_origin_slot: Option<&'static str>,
    pub replaced_intent: Option<String>,
    pub stun_sources: Vec<String>,
    pub intent_history: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct TypedKnownDrawPosition {
    pub owner_ref: String,
    pub min_position: usize,
    pub max_position: usize,
    pub draw_order: usize,
    pub known: bool,
    pub position: Option<usize>,
}

#[derive(Clone, Debug)]
pub enum TypedEntity {
    Player(TypedPlayer),
    Combat,
    Enemy(TypedEnemy),
    Summon(TypedSummon),
    Power(TypedPower),
    Intent(TypedIntent),
    Orb(TypedOrb),
    OrbSlots(TypedOrbSlots),
    Relic(TypedRelic),
    Potion(TypedPotion),
    HistoryRule(TypedHistoryRule),
    HistoryProbability(TypedHistoryProbability),
    SeenElite(TypedSeenElite),
    PreviousIntent(TypedPreviousIntent),
    KnownDrawPosition(TypedKnownDrawPosition),
}

impl TypedEntity {
    pub fn section_name(&self) -> &'static str {
        match self {
            Self::Player(_) => "player",
            Self::Combat => "combat",
            Self::Enemy(_) => "enemies",
            Self::Summon(_) => "pets",
            Self::Power(_) => "powers",
            Self::Intent(_) => "intents",
            Self::Orb(_) | Self::OrbSlots(_) => "orbs",
            Self::Relic(_) => "relics",
            Self::Potion(_) => "potions",
            Self::HistoryProbability(_) | Self::SeenElite(_) => "run_memory",
            Self::HistoryRule(r) => {
                if r.content_id.as_deref() == Some("question_previous_shop") {
                    "run_memory"
                } else {
                    "memory"
                }
            }
            Self::PreviousIntent(_) | Self::KnownDrawPosition(_) => "memory",
        }
    }

    pub fn reference(&self) -> Option<&str> {
        match self {
            Self::Player(_) => Some("player"),
            Self::Enemy(e) => Some(e.reference.as_str()),
            Self::Summon(s) => Some(s.reference.as_str()),
            Self::Potion(p) => Some(p.reference.as_str()),
            _ => None,
        }
    }

    pub fn owner_ref(&self) -> Option<&str> {
        match self {
            Self::Power(p) => Some(p.owner_ref.as_str()),
            Self::Intent(i) => Some(i.owner_ref.as_str()),
            Self::Orb(_) | Self::Relic(_) | Self::Potion(_) => Some("player"),
            Self::PreviousIntent(p) => Some(p.owner_ref.as_str()),
            Self::KnownDrawPosition(k) => Some(k.owner_ref.as_str()),
            _ => None,
        }
    }

    pub fn owner_relation(&self) -> Option<(&str, &'static str)> {
        match self {
            Self::Power(p) => Some((p.owner_ref.as_str(), "power")),
            Self::Intent(i) => Some((i.owner_ref.as_str(), "intent")),
            Self::Orb(_) => Some(("player", "orb")),
            Self::Relic(_) => Some(("player", "relic")),
            Self::Potion(_) => Some(("player", "potion")),
            Self::PreviousIntent(p) => Some((p.owner_ref.as_str(), "previous_intent")),
            Self::KnownDrawPosition(k) => Some((k.owner_ref.as_str(), "owner")),
            Self::Summon(_) => Some(("player", "pet")),
            _ => None,
        }
    }
}
