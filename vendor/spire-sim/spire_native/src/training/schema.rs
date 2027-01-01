//! Single Source of Truth (SSOT) for AutoSpire Scene & Vocabulary schema.
//!
//! All scene sections, roles, relations, operations, native verbs, entity kinds,
//! flags, enum categories, numeric transform policies, and default `ScenePolicy`
//! constants are defined declaratively here and exported to Python via PyO3.

use super::scene::{ScenePolicy, ScenePolicyJson};
use super::{SymbolHasher, Vocabulary};
use crate::sim::{catalogs, ADAPTER, GAME};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

// ============================================================================
// Declarative Schema Enums & Tables
// ============================================================================

macro_rules! define_symbol_enum {
    (
        $(#[$meta:meta])*
        pub(crate) enum $name:ident {
            $( $variant:ident => $str:literal ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(u8)]
        #[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
        #[allow(dead_code)]
        pub(crate) enum $name {
            $( $variant ),+
        }

        #[allow(dead_code)]
        impl $name {
            pub(crate) const ALL: &'static [Self] = &[ $( Self::$variant ),+ ];
            pub(crate) const NAMES: &'static [&'static str] = &[ $( $str ),+ ];

            pub(crate) const fn as_str(self) -> &'static str {
                match self {
                    $( Self::$variant => $str ),+
                }
            }

            pub(crate) const fn as_u32(self) -> u32 {
                self as u32
            }

            pub(crate) const fn as_i32(self) -> i32 {
                self as i32
            }
        }
    };
}

define_symbol_enum! {
    pub(crate) enum Section {
        Player => "player",
        Combat => "combat",
        Enemies => "enemies",
        MapNodes => "map_nodes",
        MapSummary => "map_summary",
        Relics => "relics",
        Potions => "potions",
        Orbs => "orbs",
        Powers => "powers",
        Intents => "intents",
        Pets => "pets",
        Event => "event",
        Choices => "choices",
        Rewards => "rewards",
        Shop => "shop",
        Parameters => "parameters",
        Piles => "piles",
        Hand => "hand",
        DrawPile => "draw_pile",
        DiscardPile => "discard_pile",
        ExhaustPile => "exhaust_pile",
        Deck => "deck",
        Play => "play",
        Cards => "cards",
        BundleCards => "bundle_cards",
        Memory => "memory",
        RunMemory => "run_memory",
        Selection => "selection",
        Previews => "previews",
        Effects => "effects",
        Other => "other",
    }
}

define_symbol_enum! {
    pub(crate) enum SceneKind {
        Combat => "combat",
        CardSelect => "card_select",
        Map => "map",
        Meta => "meta",
    }
}

define_symbol_enum! {
    pub(crate) enum Role {
        Col => "col",
        MapNode => "map_node",
        Row => "row",
        Source => "source",
        Target => "target",
        TargetPreview => "target_preview",
        ActualDamageToTarget => "actual_damage_to_target",
        ActualHpLossToTarget => "actual_hp_loss_to_target",
        KillsTarget => "kills_target",
        TotalAoeHpLoss => "total_aoe_hp_loss",
        KillsCount => "kills_count",
        GainedBlock => "gained_block",
        NetEnergyDelta => "net_energy_delta",
        CardsDrawn => "cards_drawn",
        PlayerHpDelta => "player_hp_delta",
        IncomingTotalDamage => "incoming_total_damage",
        IncomingUnblockedHpLoss => "incoming_unblocked_hp_loss",
        HpAfterEndTurn => "hp_after_end_turn",
        LethalIfEndTurn => "lethal_if_end_turn",
    }
}

define_symbol_enum! {
    pub(crate) enum Relation {
        BundleCard => "bundle_card",
        Effect => "effect",
        Intent => "intent",
        KnownDrawBefore => "known_draw_before",
        MapChild => "map_child",
        MapOrigin => "map_origin",
        Orb => "orb",
        Owner => "owner",
        Parameter => "parameter",
        Pet => "pet",
        Potion => "potion",
        Power => "power",
        PreviousIntent => "previous_intent",
        PreviewTarget => "preview_target",
        Relic => "relic",
        RewardCard => "reward_card",
        Selected => "selected",
        Target => "target",
        TargetDamage => "target_damage",
    }
}

define_symbol_enum! {
    pub(crate) enum Operation {
        BuyItem => "buy_item",
        Cancel => "cancel",
        ChooseEventOption => "choose_event_option",
        ChooseRestOption => "choose_rest_option",
        ChooseRewardAlternative => "choose_reward_alternative",
        DiscardPotion => "discard_potion",
        EndTurn => "end_turn",
        FinishSelection => "finish_selection",
        LeaveRewards => "leave_rewards",
        LeaveRoom => "leave_room",
        Travel => "travel",
        OpenChest => "open_chest",
        PlayCard => "play_card",
        SelectBundle => "select_bundle",
        SelectOne => "select_one",
        TakeCardReward => "take_card_reward",
        TakeReward => "take_reward",
        TakeTreasureRelic => "take_treasure_relic",
        UsePotion => "use_potion",
    }
}

pub(crate) const NATIVE_VERBS: &[(&str, Operation)] = &[
    ("BUY_ITEM", Operation::BuyItem),
    ("CANCEL", Operation::Cancel),
    ("CHOOSE_EVENT_OPTION", Operation::ChooseEventOption),
    ("CHOOSE_REST_OPTION", Operation::ChooseRestOption),
    ("CHOOSE_REWARD_ALTERNATIVE", Operation::ChooseRewardAlternative),
    ("DISCARD_POTION", Operation::DiscardPotion),
    ("END_TURN", Operation::EndTurn),
    ("FINISH_SELECTION", Operation::FinishSelection),
    ("LEAVE_REWARDS", Operation::LeaveRewards),
    ("LEAVE_ROOM", Operation::LeaveRoom),
    ("MOVE_TO_NODE", Operation::Travel),
    ("OPEN_CHEST", Operation::OpenChest),
    ("PLAY_CARD", Operation::PlayCard),
    ("SELECT_BUNDLE", Operation::SelectBundle),
    ("SELECT_ONE", Operation::SelectOne),
    ("TAKE_CARD_REWARD", Operation::TakeCardReward),
    ("TAKE_REWARD", Operation::TakeReward),
    ("TAKE_TREASURE_RELIC", Operation::TakeTreasureRelic),
    ("USE_POTION", Operation::UsePotion),
];

// ============================================================================
// Default ScenePolicy Constants
// ============================================================================

pub(crate) const SCHEMA_VERSION: u32 = 1;
pub(crate) const COMBAT_SECTION: Section = Section::Combat;
pub(crate) const MAP_NODES_SECTION: Section = Section::MapNodes;
pub(crate) const COMBAT_HIDDEN_SECTIONS: &[Section] = &[
    Section::MapNodes,
    Section::RunMemory,
    Section::Deck,
];
pub(crate) const NONCOMBAT_HIDDEN_SECTIONS: &[Section] = &[];
pub(crate) const MAP_ORIGIN_RELATION: Relation = Relation::MapOrigin;
pub(crate) const MAP_CHILD_RELATION: Relation = Relation::MapChild;
pub(crate) const TARGET_PREVIEW_ROLE: Role = Role::TargetPreview;
pub(crate) const LEAF_FOLD_KINDS: &[Relation] = &[
    Relation::Effect,
    Relation::Intent,
    Relation::Parameter,
    Relation::TargetDamage,
];
pub(crate) const OWNER_BIND_KINDS: &[Relation] = &[
    Relation::BundleCard,
    Relation::KnownDrawBefore,
    Relation::Orb,
    Relation::Owner,
    Relation::Pet,
    Relation::Potion,
    Relation::Power,
    Relation::PreviousIntent,
    Relation::Relic,
    Relation::RewardCard,
    Relation::Selected,
    Relation::Target,
];
pub(crate) const PREVIEW_SOURCE_EDGES: &[Relation] = &[Relation::PreviewTarget];
pub(crate) const PREVIEW_TARGET_EDGES: &[Relation] = &[];
pub(crate) const COUNT_FOLD_SECTIONS: &[Section] = &[
    Section::Deck,
    Section::DrawPile,
    Section::DiscardPile,
    Section::ExhaustPile,
];

// ============================================================================
// Vocabulary Entity Kinds, Flags, Enums, and Numeric Policy
// ============================================================================

// Canonical row kind, public fact type, and unique numeric field within run memory.
// Keep fields of each row contiguous. Missing facts do not create rows.
pub(super) const MEMORY_FIELDS: &[(&str, &str, &str)] = &[
    ("memory.potion_drop", "potion_drop", "Monster"),
    ("memory.potion_drop", "potion_drop", "Elite"),
    ("memory.potion_drop", "potion_drop", "Boss"),
    ("memory.potion_drop", "potion_drop", "Event"),
    ("memory.shop_allowed", "question_room", "shop_allowed:Monster"),
    ("memory.shop_allowed", "question_room", "shop_allowed:Elite"),
    ("memory.shop_allowed", "question_room", "shop_allowed:Treasure"),
    ("memory.shop_allowed", "question_room", "shop_allowed:Shop"),
    ("memory.shop_allowed", "question_room", "shop_allowed:Event"),
    ("memory.shop_blocked", "question_room", "shop_blocked:Monster"),
    ("memory.shop_blocked", "question_room", "shop_blocked:Elite"),
    ("memory.shop_blocked", "question_room", "shop_blocked:Treasure"),
    ("memory.shop_blocked", "question_room", "shop_blocked:Shop"),
    ("memory.shop_blocked", "question_room", "shop_blocked:Event"),
    ("memory.run_state", "history_rule", "question_previous_shop"),
    ("memory.run_state", "card_rarity_odds", "pity_offset"),
    ("memory.run_state", "act1_variant", "Overgrowth"),
    ("memory.run_state", "act1_variant", "Underdocks"),
    ("memory.run_state", "run_counter", "card_shop_removals_used"),
    ("memory.run_state", "run_counter", "monster_combats_this_act"),
    ("memory.run_state", "run_counter", "elite_combats_this_act"),
    ("memory.run_state", "run_counter", "pael_level"),
    ("memory.run_state", "run_counter", "pael_sacrificed_count"),
    ("memory.run_state", "run_counter", "pael_fed_count"),
    ("memory.run_state", "run_counter", "wuppy_max_hp"),
    ("memory.run_state", "run_counter", "fur_coat_act_index"),
    ("memory.run_state", "run_counter", "winged_boots_off_path_used"),
    ("memory.run_state", "run_counter", "has_double_boss"),
    ("memory.run_state", "run_counter", "visited_event_count"),
    ("memory.run_state", "run_counter", "paels_tooth_stored_count"),
    ("memory.run_state", "run_counter", "rest_site_taken_count"),
    ("memory.run_state", "run_counter", "wax_relic_count"),
    ("memory.run_state", "run_counter", "melted_relic_count"),
];

pub(crate) const ENTITY_KINDS: &[&str] = &[
    "player",
    "combat",
    "enemy",
    "summon",
    "map_node",
    "map_summary",
    "relic",
    "potion",
    "orb",
    "orb_slots",
    "power",
    "intent",
    "event",
    "event_state",
    "event_option",
    "rest_option",
    "reward",
    "reward_alternative",
    "shop_item",
    "bundle",
    "displayed_variable",
    "pile_summary",
    "card",
    "selection",
    "preview",
    "history_rule",
    "history_probability",
    "known_draw_position",
    "previous_intent",
    "effect",
];

pub(crate) const FLAGS: &[&str] = &[
    "known",
    "revealed",
    "enabled",
    "upgraded",
    "x_cost",
    "stars_x",
    "retain",
    "exhaust_on_next_play",
    "current",
    "visited",
    "quest_marker",
    "complete",
    "order_known",
    "can_finish",
    "can_cancel",
    "order_matters",
    "repetition_allowed",
    "can_skip",
    "counter_visible",
    "lost_hp_this_turn",
    "free_travel",
    "unlimited_travel",
    "turn_end_in_hand",
    "is_melted",
    "needs_attack",
    "needs_skill",
    "needs_power",
    "used",
    "resolving_post_play",
    "next_has_rest",
    "next_has_elite",
    "next_has_shop",
    "next_has_event",
    "history_from_start",
    "applicable",
];

pub(crate) const ENUM_CATEGORIES: &[(&str, &[&str])] = &[
    (
        "zone",
        &[
            "deck",
            "hand",
            "draw_pile",
            "discard_pile",
            "exhaust_pile",
            "play",
            "reward",
            "shop",
            "selection",
            "treasure",
        ],
    ),
    (
        "room_type",
        &[
            "Monster",
            "Elite",
            "RestSite",
            "Shop",
            "Treasure",
            "Event",
            "Unknown",
            "Boss",
            "Ancient",
            "Unassigned",
        ],
    ),
    (
        "rest",
        &[
            "HEAL", "SMITH", "DIG", "LIFT", "COOK", "CLONE", "HATCH", "EVOLVE", "KINDLE", "MEND",
            "RESTORE",
        ],
    ),
    (
        "hp_display",
        &["Normal", "InfiniteWithNumbers", "InfiniteWithoutNumbers"],
    ),
    ("relic_status", &["Normal", "Active", "Disabled"]),
    ("enchantment_status", &["Normal", "Disabled"]),
    (
        "operation",
        &[
            "move",
            "discard",
            "upgrade",
            "enchant",
            "transform",
            "remove",
            "exhaust",
            "unknown",
        ],
    ),
    ("source", &["discard_pile", "hand", "deck", "unknown"]),
    (
        "destination",
        &[
            "discard_pile",
            "exhaust_pile",
            "hand",
            "deck",
            "removed",
            "unknown",
        ],
    ),
    ("history_rule", &["question_previous_shop"]),
    (
        "history_probability",
        &[
            "potion_drop",
            "question_room",
            "card_rarity_odds",
            "run_counter",
            "visited_event",
            "paels_tooth_stored",
            "rest_site_taken",
            "wax_relic",
            "melted_relic",
            "act1_variant",
        ],
    ),
    (
        "scope",
        &[
            "before_block",
            "Monster",
            "Elite",
            "Boss",
            "Event",
            "shop_allowed:Monster",
            "shop_allowed:Elite",
            "shop_allowed:Treasure",
            "shop_allowed:Shop",
            "shop_allowed:Event",
            "shop_blocked:Monster",
            "shop_blocked:Elite",
            "shop_blocked:Treasure",
            "shop_blocked:Shop",
            "shop_blocked:Event",
            "history_course_this_turn",
            "history_course_last_player_turn",
            "pity_offset",
            "card_shop_removals_used",
            "monster_combats_this_act",
            "elite_combats_this_act",
            "pael_level",
            "pael_sacrificed_count",
            "pael_fed_count",
            "wuppy_max_hp",
            "fur_coat_act_index",
            "winged_boots_off_path_used",
            "has_double_boss",
            "Overgrowth",
            "Underdocks",
            "visited_event_count",
            "paels_tooth_stored_count",
            "rest_site_taken_count",
            "wax_relic_count",
            "melted_relic_count",
        ],
    ),
    ("hit_scope", &["guaranteed", "if_hit"]),
    ("shop_item", &["MerchantCardRemovalEntry"]),
    (
        "reward",
        &[
            "GoldReward",
            "CardReward",
            "PotionReward",
            "RelicReward",
            "SpecialCardReward",
            "CardRemovalReward",
        ],
    ),
    ("reward_alternative", &["Skip", "SACRIFICE", "REROLL"]),
    ("facing", &["Left", "Right"]),
    (
        "rider_effect",
        &[
            "None",
            "Sapping",
            "Violence",
            "Choking",
            "Energized",
            "Wisdom",
            "Chaos",
            "Expertise",
            "Curious",
            "Improvement",
        ],
    ),
    ("growth_scope", &["combat", "run"]),
    ("melodies", &["None", "Wah", "Cho", "Ki"]),
    (
        "intent_origin_slot",
        &[
            "first",
            "second",
            "third",
            "fourth",
            "wriggler1",
            "wriggler2",
            "wriggler3",
            "wriggler4",
        ],
    ),
    ("effect_coverage", &["opaque"]),
];

pub(crate) const DEFAULT_TRANSFORM: &str = "scaled_signed_log";
pub(crate) const DEFAULT_SCALED_LOG_DIVISOR: f64 = 4.0;

pub(crate) const DEFAULT_ANCHORS: &[(&str, &[f64])] = &[
    ("small_cost", &[0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0]),
    (
        "combat_val",
        &[
            0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0, 75.0, 130.0, 250.0, 500.0,
        ],
    ),
    (
        "economy",
        &[0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0],
    ),
];

pub(crate) const DEFAULT_NUMERIC_RULES: &[(&str, &str)] = &[
    ("probability", "linear"),
    // small_cost
    ("cost", "two_hot:small_cost"),
    ("star_cost", "two_hot:small_cost"),
    ("base_star_cost", "two_hot:small_cost"),
    ("energy", "two_hot:small_cost"),
    ("max_energy", "two_hot:small_cost"),
    ("stars", "two_hot:small_cost"),
    ("upgrade_level", "two_hot:small_cost"),
    ("hits", "two_hot:small_cost"),
    ("act", "two_hot:small_cost"),
    ("replay_count", "two_hot:small_cost"),
    ("remaining_replays", "two_hot:small_cost"),
    ("capacity", "two_hot:small_cost"),
    ("slot", "two_hot:small_cost"),
    ("available_arrows", "two_hot:small_cost"),
    ("arrow_capacity", "two_hot:small_cost"),
    ("cards_played_this_turn", "two_hot:small_cost"),
    ("attacks_played_this_turn", "two_hot:small_cost"),
    ("skills_played_this_turn", "two_hot:small_cost"),
    ("powers_played_this_turn", "two_hot:small_cost"),
    ("cards_discarded_this_turn", "two_hot:small_cost"),
    ("cards_exhausted_this_turn", "two_hot:small_cost"),
    ("cards_drawn_this_turn", "two_hot:small_cost"),
    ("cards_finished_this_turn", "two_hot:small_cost"),
    ("attacks_finished_this_turn", "two_hot:small_cost"),
    ("skills_finished_this_turn", "two_hot:small_cost"),
    ("shivs_finished_this_turn", "two_hot:small_cost"),
    ("manual_plays_finished_this_turn", "two_hot:small_cost"),
    ("extra_draws_this_turn", "two_hot:small_cost"),
    ("play_series_this_turn", "two_hot:small_cost"),
    ("osty_attacks_this_turn", "two_hot:small_cost"),
    ("doom_applications_this_turn", "two_hot:small_cost"),
    ("status_cards_drawn_this_turn", "two_hot:small_cost"),
    ("cards_bound_this_turn", "two_hot:small_cost"),
    ("energy_spent_this_turn", "two_hot:small_cost"),
    ("stars_gained_this_turn", "two_hot:small_cost"),
    ("orbs_channeled_this_combat", "two_hot:small_cost"),
    ("melody_wah_this_turn", "two_hot:small_cost"),
    ("melody_cho_this_turn", "two_hot:small_cost"),
    ("melody_ki_this_turn", "two_hot:small_cost"),
    ("unblocked_hits_this_turn", "two_hot:small_cost"),
    ("unblocked_hits_last_player_turn", "two_hot:small_cost"),
    ("hp_loss_events_this_combat", "two_hot:small_cost"),
    ("instance_plays_this_turn", "two_hot:small_cost"),
    ("instance_plays_last_player_turn", "two_hot:small_cost"),
    ("hits_from_player_this_turn", "two_hot:small_cost"),
    ("hits_from_allies_this_turn", "two_hot:small_cost"),
    ("selected_count", "two_hot:small_cost"),
    ("remaining_required", "two_hot:small_cost"),
    ("min_total", "two_hot:small_cost"),
    ("max_total", "two_hot:small_cost"),
    ("enchantment_amount", "two_hot:small_cost"),
    ("affliction_amount", "two_hot:small_cost"),
    ("remaining_steps", "two_hot:small_cost"),
    ("flashes_this_combat", "two_hot:small_cost"),
    ("flashes_this_round", "two_hot:small_cost"),
    ("stats.Cards", "two_hot:small_cost"),
    ("floors_to_boss", "two_hot:small_cost"),
    ("floors_to_next_rest", "two_hot:small_cost"),
    ("floors_to_next_elite", "two_hot:small_cost"),
    ("min_elites", "two_hot:small_cost"),
    ("max_elites", "two_hot:small_cost"),
    ("min_rests", "two_hot:small_cost"),
    ("max_rests", "two_hot:small_cost"),
    ("min_shops", "two_hot:small_cost"),
    ("max_shops", "two_hot:small_cost"),
    ("min_events", "two_hot:small_cost"),
    ("max_events", "two_hot:small_cost"),
    ("min_treasures", "two_hot:small_cost"),
    ("max_treasures", "two_hot:small_cost"),
    ("deck_power_count", "two_hot:small_cost"),
    ("deck_curse_status_count", "two_hot:small_cost"),
    ("deck_mean_cost", "two_hot:small_cost"),
    ("reachable_elites", "two_hot:small_cost"),
    ("reachable_rests", "two_hot:small_cost"),
    ("reachable_shops", "two_hot:small_cost"),
    // combat_val
    ("deck_size", "two_hot:combat_val"),
    ("deck_attack_count", "two_hot:combat_val"),
    ("deck_skill_count", "two_hot:combat_val"),
    ("hp", "two_hot:combat_val"),
    ("max_hp", "two_hot:combat_val"),
    ("block", "two_hot:combat_val"),
    ("damage", "two_hot:combat_val"),
    ("total_damage", "two_hot:combat_val"),
    ("amount", "two_hot:combat_val"),
    ("stacks", "two_hot:combat_val"),
    ("counter", "two_hot:combat_val"),
    ("count", "two_hot:combat_val"),
    ("remaining", "two_hot:combat_val"),
    ("displayed_block", "two_hot:combat_val"),
    ("enchantment_block", "two_hot:combat_val"),
    ("effect.amount", "two_hot:combat_val"),
    ("round", "two_hot:combat_val"),
    ("player_turn_number", "two_hot:combat_val"),
    ("floor", "two_hot:combat_val"),
    ("row", "two_hot:combat_val"),
    ("col", "two_hot:combat_val"),
    ("position", "two_hot:combat_val"),
    ("x", "two_hot:combat_val"),
    ("y", "two_hot:combat_val"),
    ("draw_order", "two_hot:combat_val"),
    ("min_position", "two_hot:combat_val"),
    ("max_position", "two_hot:combat_val"),
    ("ascension", "two_hot:combat_val"),
    ("stats.Damage", "two_hot:combat_val"),
    ("stats.Block", "two_hot:combat_val"),
    ("stats.Magic", "two_hot:combat_val"),
    ("stats.passive", "two_hot:combat_val"),
    ("stats.evoke", "two_hot:combat_val"),
    ("card_block_gains_this_turn", "two_hot:combat_val"),
    ("cards_drawn_this_combat", "two_hot:combat_val"),
    ("cards_finished_this_combat", "two_hot:combat_val"),
    ("cards_generated_this_combat", "two_hot:combat_val"),
    ("cards_exhausted_this_combat", "two_hot:combat_val"),
    ("ethereal_cards_finished_this_combat", "two_hot:combat_val"),
    ("lightning_channeled_this_combat", "two_hot:combat_val"),
    // economy
    ("gold", "two_hot:economy"),
    ("price", "two_hot:economy"),
    ("stats.Gold", "two_hot:economy"),
];

pub(crate) const NA_FIELDS: &[&str] = &["cost"];
pub(crate) const UNKNOWN_FIELDS: &[&str] = &["cost", "hp", "max_hp", "counter", "effect.amount"];

pub(crate) const NUMERIC_FIELDS: &[&str] = &[
    "hp",
    "max_hp",
    "block",
    "energy",
    "max_energy",
    "gold",
    "stars",
    "floor",
    "act",
    "round",
    "cost",
    "star_cost",
    "base_star_cost",
    "upgrade_level",
    "amount",
    "damage",
    "hits",
    "total_damage",
    "price",
    "count",
    "row",
    "col",
    "ascension",
    "capacity",
    "position",
    "slot",
    "counter",
    "stacks",
    "remaining",
    "replay_count",
    "enchantment_amount",
    "affliction_amount",
    "displayed_block",
    "enchantment_block",
    "instance_plays_this_turn",
    "instance_plays_last_player_turn",
    "remaining_replays",
    "flashes_this_combat",
    "flashes_this_round",
    "remaining_steps",
    "min_position",
    "max_position",
    "min_total",
    "max_total",
    "selected_count",
    "remaining_required",
    "x",
    "y",
    "draw_order",
    "probability",
    "arrow_capacity",
    "available_arrows",
    "hits_from_player_this_turn",
    "hits_from_allies_this_turn",
    "effect.amount",
    "cards_played_this_turn",
    "attacks_played_this_turn",
    "skills_played_this_turn",
    "powers_played_this_turn",
    "cards_discarded_this_turn",
    "cards_exhausted_this_turn",
    "cards_drawn_this_turn",
    "cards_finished_this_turn",
    "attacks_finished_this_turn",
    "skills_finished_this_turn",
    "shivs_finished_this_turn",
    "manual_plays_finished_this_turn",
    "extra_draws_this_turn",
    "play_series_this_turn",
    "osty_attacks_this_turn",
    "doom_applications_this_turn",
    "status_cards_drawn_this_turn",
    "cards_bound_this_turn",
    "card_block_gains_this_turn",
    "cards_drawn_this_combat",
    "cards_finished_this_combat",
    "cards_generated_this_combat",
    "cards_exhausted_this_combat",
    "ethereal_cards_finished_this_combat",
    "lightning_channeled_this_combat",
    "energy_spent_this_turn",
    "stars_gained_this_turn",
    "orbs_channeled_this_combat",
    "melody_wah_this_turn",
    "melody_cho_this_turn",
    "melody_ki_this_turn",
    "unblocked_hits_this_turn",
    "unblocked_hits_last_player_turn",
    "hp_loss_events_this_combat",
    "player_turn_number",
    "floors_to_boss",
    "floors_to_next_rest",
    "floors_to_next_elite",
    "min_elites",
    "max_elites",
    "min_rests",
    "max_rests",
    "min_shops",
    "max_shops",
    "min_events",
    "max_events",
    "min_treasures",
    "max_treasures",
    "deck_size",
    "deck_attack_count",
    "deck_skill_count",
    "deck_power_count",
    "deck_curse_status_count",
    "deck_mean_cost",
    "reachable_elites",
    "reachable_rests",
    "reachable_shops",
];

// ============================================================================
// Self-contained SHA-256 (FIPS 180-4)
// ============================================================================

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut digest = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

// ============================================================================
// Schema Metadata Export (PyO3 SSOT)
// ============================================================================

fn canonical_scene_schema_mapping() -> Value {
    json!({
        "version": SCHEMA_VERSION,
        "sections": Section::NAMES,
        "roles": Role::NAMES,
        "relations": Relation::NAMES,
        "leaf_fold_kinds": LEAF_FOLD_KINDS.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "owner_bind_kinds": OWNER_BIND_KINDS.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "preview_source_edges": PREVIEW_SOURCE_EDGES.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "preview_target_edges": PREVIEW_TARGET_EDGES.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "combat_section": COMBAT_SECTION.as_str(),
        "map_nodes_section": MAP_NODES_SECTION.as_str(),
        "combat_hidden_sections": COMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        "noncombat_hidden_sections": NONCOMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        "map_origin_relation": MAP_ORIGIN_RELATION.as_str(),
        "map_child_relation": MAP_CHILD_RELATION.as_str(),
        "target_preview_role": TARGET_PREVIEW_ROLE.as_str(),
        "count_fold_sections": COUNT_FOLD_SECTIONS.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
    })
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn schema_metadata_json() -> &'static str {
    static META: OnceLock<String> = OnceLock::new();
    META.get_or_init(|| {
        let mut mapping = canonical_scene_schema_mapping();
        let canonical_str = serde_json::to_string(&mapping).expect("canonical schema serialization");
        let digest = sha256_hex(canonical_str.as_bytes());
        let native_verbs: Vec<&str> = NATIVE_VERBS.iter().map(|(v, _)| *v).collect();
        let native_operations: BTreeMap<&str, &str> = NATIVE_VERBS
            .iter()
            .map(|(v, op)| (*v, op.as_str()))
            .collect();
        let obj = mapping.as_object_mut().expect("schema object");
        obj.insert("operations".into(), json!(Operation::NAMES));
        obj.insert("scene_kinds".into(), json!(SceneKind::NAMES));
        obj.insert("native_verbs".into(), json!(native_verbs));
        obj.insert("native_operations".into(), json!(native_operations));
        obj.insert("v8_cat_slots".into(), json!(super::v8_pack::V8_CAT_SLOTS));
        obj.insert("v8_num_slots".into(), json!(super::v8_pack::V8_NUM_SLOTS));
        obj.insert("v8_tag_slots".into(), json!(super::v8_pack::V8_TAG_SLOTS));
        obj.insert("v8_action_ref_slots".into(), json!(super::v8_pack::V8_ACTION_REF_SLOTS));
        obj.insert("v8_action_scalar_dim".into(), json!(super::v8_pack::V8_ACTION_SCALAR_DIM));
        obj.insert("v8_action_max_groups".into(), json!(super::v8_pack::V8_ACTION_MAX_GROUPS));
        obj.insert("digest".into(), json!(digest));
        serde_json::to_string(&mapping).expect("schema metadata serialization")
    })
    .as_str()
}

pub(crate) fn default_scene_policy_json() -> ScenePolicyJson {
    ScenePolicyJson {
        version: SCHEMA_VERSION,
        combat_section: COMBAT_SECTION.as_u32(),
        map_nodes_section: MAP_NODES_SECTION.as_u32(),
        combat_hidden_sections: COMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_u32()).collect(),
        noncombat_hidden_sections: NONCOMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_u32()).collect(),
        map_origin_relation: MAP_ORIGIN_RELATION.as_i32(),
        map_child_relation: MAP_CHILD_RELATION.as_i32(),
        target_preview_role: TARGET_PREVIEW_ROLE.as_i32(),
        leaf_fold_kinds: LEAF_FOLD_KINDS.iter().map(|r| r.as_i32()).collect(),
        owner_bind_kinds: OWNER_BIND_KINDS.iter().map(|r| r.as_i32()).collect(),
        preview_source_edges: PREVIEW_SOURCE_EDGES.iter().map(|r| r.as_i32()).collect(),
        preview_target_edges: PREVIEW_TARGET_EDGES.iter().map(|r| r.as_i32()).collect(),
        count_fold_sections: COUNT_FOLD_SECTIONS.iter().map(|s| s.as_u32()).collect(),
        travel_operation: Operation::Travel.as_u32(),
        row_role: Role::Row.as_i32(),
        col_role: Role::Col.as_i32(),
    }
}

// ============================================================================
// Default Vocabulary Builder (Rust SSOT + Optional Ablation Overrides)
// ============================================================================

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) struct VocabularySummary {
    pub vocabulary_id: String,
    pub table_size: usize,
    pub definitions: Vec<String>,
    pub moves: Vec<String>,
    pub metadata_json: String,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenePolicyOverrides {
    combat_hidden_sections: Option<Vec<String>>,
    noncombat_hidden_sections: Option<Vec<String>>,
    count_fold_sections: Option<Vec<String>>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct VocabOverrides {
    transforms: Option<HashMap<String, String>>,
    anchors: Option<HashMap<String, Vec<f64>>>,
    scaled_log_divisor: Option<f64>,
    scene_policy: Option<ScenePolicyOverrides>,
    mechanisms_enabled: Option<bool>,
}

fn resolve_section_names(names: &[String], field: &str) -> Result<Vec<u32>, String> {
    let mut ids = Vec::with_capacity(names.len());
    for name in names {
        let Some(idx) = Section::NAMES.iter().position(|&s| s == name.as_str()) else {
            return Err(format!(
                "Unknown section {name:?} in scene_policy.{field}; valid sections: {:?}",
                Section::NAMES
            ));
        };
        let id = idx as u32;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn read_snapshot(fork_dir: &Path, suffix: &str) -> Result<Value, String> {
    let path = fork_dir
        .join("versions")
        .join(format!("{GAME}{suffix}.json"));
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("Failed to read snapshot {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| format!("Failed to parse snapshot {}: {e}", path.display()))
}

fn require_prefix(kind: &str, key: &str, origin: &str) -> Result<(), String> {
    if !key.starts_with(kind) || !key[kind.len()..].starts_with('.') {
        return Err(format!("{origin}: expected {kind} ID, got {key:?}"));
    }
    Ok(())
}

fn is_valid_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn parse_mechanisms(
    bytes: &[u8],
) -> Result<HashMap<String, Vec<BTreeMap<String, String>>>, String> {
    let data: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("Invalid mechanisms JSON: {e}"))?;
    let obj = data
        .as_object()
        .ok_or_else(|| "Mechanisms payload must be a JSON object".to_string())?;
    if obj.get("game").and_then(Value::as_str) != Some(GAME) {
        return Err("Mechanism review game does not match the Rust simulator".into());
    }
    if obj.get("adapter").and_then(Value::as_str) != Some(ADAPTER) {
        return Err("Mechanism review adapter does not match the Rust simulator".into());
    }
    let reviews = obj
        .get("reviews")
        .and_then(Value::as_object)
        .ok_or_else(|| "Mechanisms payload missing reviews object".to_string())?;

    let mut result: HashMap<String, Vec<BTreeMap<String, String>>> = HashMap::new();
    for (key, review_val) in reviews {
        let review = review_val
            .as_object()
            .ok_or_else(|| format!("{key}: review entry must be an object"))?;
        let status = review
            .get("status")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{key}: missing review status"))?;
        if status == "unreviewed" {
            continue;
        }
        let rule = review
            .get("rule")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let effects_arr = review
            .get("effects")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{key}: missing effects array"))?;
        if (status != "partial" && status != "reviewed")
            || rule.is_empty()
            || (status == "partial" && effects_arr.is_empty())
        {
            return Err(format!("{key}: incomplete mechanism review"));
        }
        let mut parsed_effects = Vec::with_capacity(effects_arr.len());
        for eff_val in effects_arr {
            let eff_obj = eff_val
                .as_object()
                .ok_or_else(|| format!("{key}: invalid public effect"))?;
            for req in ["operation", "trigger", "target"] {
                if !eff_obj.contains_key(req) {
                    return Err(format!("{key}: invalid public effect"));
                }
            }
            let mut map = BTreeMap::new();
            for (field, val) in eff_obj {
                if !matches!(
                    field.as_str(),
                    "operation" | "trigger" | "target" | "parameter" | "object" | "condition"
                ) {
                    return Err(format!("{key}: invalid public effect"));
                }
                let s = val
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("{key}: invalid public effect field {field:?}"))?;
                if matches!(
                    field.as_str(),
                    "operation" | "trigger" | "target" | "condition"
                ) && !is_valid_identifier(s)
                {
                    return Err(format!("{key}: invalid mechanism tag {field}={s:?}"));
                }
                map.insert(field.clone(), s.to_string());
            }
            parsed_effects.push(map);
        }
        result.insert(key.clone(), parsed_effects);
    }
    Ok(result)
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn build_default_vocabulary(
    fork_dir: &Path,
    mechanisms_json: Option<&[u8]>,
    overrides_json: Option<&[u8]>,
) -> Result<(Vocabulary, VocabularySummary), String> {
    let overrides: VocabOverrides = match overrides_json {
        Some(bytes) if !bytes.is_empty() => serde_json::from_slice(bytes)
            .map_err(|e| format!("Invalid vocabulary overrides JSON: {e}"))?,
        _ => VocabOverrides::default(),
    };

    // 1. Read & verify pinned Rust snapshots in fork_dir/versions/
    let manifest = read_snapshot(fork_dir, "")?;
    let cards = read_snapshot(fork_dir, ".cards")?;
    let actors = read_snapshot(fork_dir, ".actors")?;
    let characters = read_snapshot(fork_dir, ".characters")?;
    let rooms = read_snapshot(fork_dir, ".rooms")?;
    let rewards = read_snapshot(fork_dir, ".rewards")?;

    if manifest.get("assembly_sha256").and_then(Value::as_str) != Some(GAME)
        || actors.get("game").and_then(Value::as_str) != Some(GAME)
        || rooms.get("game").and_then(Value::as_str) != Some(GAME)
    {
        return Err("Rust GAME and inventory snapshot identities disagree".into());
    }

    let chars_obj = characters
        .as_object()
        .ok_or_else(|| "characters snapshot must be an object".to_string())?;
    let rewards_obj = rewards
        .as_object()
        .ok_or_else(|| "rewards snapshot must be an object".to_string())?;
    let rooms_relics_obj = rooms
        .get("relics")
        .and_then(Value::as_object)
        .ok_or_else(|| "rooms.relics must be an object".to_string())?;
    let char_keys: BTreeSet<&str> = chars_obj.keys().map(String::as_str).collect();
    let reward_keys: BTreeSet<&str> = rewards_obj.keys().map(String::as_str).collect();
    let room_relic_keys: BTreeSet<&str> = rooms_relics_obj.keys().map(String::as_str).collect();
    if char_keys != reward_keys || char_keys != room_relic_keys {
        return Err("Character, reward and relic pools disagree".into());
    }

    let mut inv_sources: BTreeSet<String> = BTreeSet::new();
    let mut add_source = |kind: &str, key: &str, origin: &str| -> Result<(), String> {
        require_prefix(kind, key, origin)?;
        inv_sources.insert(key.to_string());
        Ok(())
    };

    if let Some(cards_obj) = cards.as_object() {
        for key in cards_obj.keys() {
            add_source("CARD", key, "cards")?;
        }
    }
    let mut power_stats: BTreeSet<String> = BTreeSet::new();
    if let Some(powers_obj) = actors.get("powers").and_then(Value::as_object) {
        for (key, power) in powers_obj {
            if power.get("id").and_then(Value::as_str) != Some(key.as_str()) {
                return Err(format!("Inconsistent power ID: {key}"));
            }
            add_source("POWER", key, "actors.powers")?;
            if let Some(stats_obj) = power.get("stats").and_then(Value::as_object) {
                for (k, v) in stats_obj {
                    if v.is_number() {
                        power_stats.insert(k.clone());
                    }
                }
            }
        }
    }
    let mut moves_set: BTreeSet<String> = BTreeSet::from(["STUNNED".to_string()]);
    let mut intents_set: BTreeSet<String> = BTreeSet::new();
    if let Some(moves_obj) = actors.get("moves").and_then(Value::as_object) {
        for (monster, skills_val) in moves_obj {
            add_source("MONSTER", monster, "actors.moves")?;
            let short = monster.strip_prefix("MONSTER.").unwrap_or(monster);
            if let Some(skills) = skills_val.as_object() {
                for (name, intent_list) in skills {
                    moves_set.insert(format!("MOVE:{short}.{name}"));
                    if let Some(arr) = intent_list.as_array() {
                        for intent in arr.iter().filter_map(Value::as_str) {
                            intents_set.insert(intent.to_string());
                        }
                    }
                }
            }
        }
    }
    for (character, start) in chars_obj {
        add_source("CHARACTER", character, "characters")?;
        if let Some(deck) = start.get("deck").and_then(Value::as_array) {
            for card in deck.iter().filter_map(Value::as_str) {
                add_source("CARD", card, "characters.deck")?;
            }
        }
        if let Some(relics) = start.get("relics").and_then(Value::as_array) {
            for relic in relics.iter().filter_map(Value::as_str) {
                add_source("RELIC", relic, "characters.relics")?;
            }
        }
        if let Some(items) = rooms_relics_obj.get(character).and_then(Value::as_array) {
            for item in items {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    add_source("RELIC", id, "rooms.relics")?;
                }
            }
        }
        if let Some(rew) = rewards_obj.get(character) {
            for (pool, kind) in [("cards", "CARD"), ("potions", "POTION")] {
                if let Some(arr) = rew.get(pool).and_then(Value::as_array) {
                    for item in arr {
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            add_source(kind, id, &format!("rewards.{pool}"))?;
                        }
                    }
                }
            }
        }
    }
    if let Some(arr) = rooms.get("shared_relics").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                add_source("RELIC", id, "rooms.shared_relics")?;
            }
        }
    }
    if let Some(arr) = rooms.get("shared_ancients").and_then(Value::as_array) {
        for event in arr.iter().filter_map(Value::as_str) {
            add_source("EVENT", event, "rooms.shared_ancients")?;
        }
    }
    if let Some(acts) = rooms.get("acts").and_then(Value::as_object) {
        for (act, pools) in acts {
            add_source("ACT", act, "rooms.acts")?;
            for pool in ["ancients", "events"] {
                if let Some(arr) = pools.get(pool).and_then(Value::as_array) {
                    for event in arr.iter().filter_map(Value::as_str) {
                        add_source("EVENT", event, &format!("rooms.{pool}"))?;
                    }
                }
            }
            for pool in ["weak", "normal", "elite"] {
                if let Some(arr) = pools.get(pool).and_then(Value::as_array) {
                    for enc in arr {
                        if let Some(id) = enc.get("id").and_then(Value::as_str) {
                            add_source("ENCOUNTER", id, &format!("rooms.{pool}"))?;
                        }
                    }
                }
            }
            if let Some(arr) = pools.get("bosses").and_then(Value::as_array) {
                for enc in arr.iter().filter_map(Value::as_str) {
                    add_source("ENCOUNTER", enc, "rooms.bosses")?;
                }
            }
        }
    }

    // 2. Merge with embedded sim::catalogs() + campaign::training_model_ids()
    let c = catalogs();
    let mut def_set: BTreeSet<String> = c
        .cards
        .keys()
        .chain(c.items.keys())
        .chain(c.event_baselines.keys())
        .chain(c.event_names.values())
        .cloned()
        .collect();
    def_set.extend(crate::sim::campaign::training_model_ids());
    for key in inv_sources {
        if !key.starts_with("ACT.") {
            def_set.insert(key);
        }
    }
    let definitions: Vec<String> = def_set.iter().cloned().collect();
    let moves: Vec<String> = moves_set.into_iter().collect();

    let mut stat_names: BTreeSet<String> = BTreeSet::from(["passive".into(), "evoke".into()]);
    stat_names.extend(power_stats);
    let mut categories: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    categories.insert("intent".into(), intents_set);

    for face in c
        .cards
        .values()
        .flatten()
        .map(|t| &t.face)
        .chain(c.items.values())
    {
        if let Some(values) = face.get("stats").and_then(Value::as_object) {
            for (k, v) in values {
                if v.is_number() {
                    stat_names.insert(k.clone());
                }
            }
        }
        for field in [
            "card_type",
            "rarity",
            "target_type",
            "keywords",
            "card_family",
            "growth_scope",
            "melodies",
            "rider_effect",
            "usage",
            "relic_status",
        ] {
            match face.get(field) {
                Some(Value::String(s)) => {
                    categories.entry(field.into()).or_default().insert(s.clone());
                }
                Some(Value::Array(a)) => {
                    categories
                        .entry(field.into())
                        .or_default()
                        .extend(a.iter().filter_map(Value::as_str).map(String::from));
                }
                _ => {}
            }
        }
    }
    for (key, vars) in &c.event_templates {
        categories
            .entry("variable".into())
            .or_default()
            .extend(vars.iter().cloned());
        if key == "PROCEED.title" || key == "PROCEED.description" {
            categories
                .entry("option".into())
                .or_default()
                .insert("PROCEED".into());
        }
        if key == "TRIAL.trialFormat" {
            categories
                .entry("page_key".into())
                .or_default()
                .insert("TRIAL.trialFormat".into());
        }
        if let Some((name, _)) = key.rsplit_once('.') {
            if name.contains(".options.") {
                categories
                    .entry("option".into())
                    .or_default()
                    .insert(name.into());
            } else if name.contains(".pages.") {
                categories
                    .entry("page_key".into())
                    .or_default()
                    .insert(name.into());
            }
        }
    }
    for (title, cid) in &c.event_names {
        if matches!(
            cid.as_str(),
            "RELIC.BING_BONG" | "RELIC.MR_STRUGGLES" | "RELIC.DAUGHTER_OF_THE_WIND"
        ) {
            categories
                .entry("option".into())
                .or_default()
                .insert(title.clone());
        }
    }
    for def in &def_set {
        if def.starts_with("ENCOUNTER.") {
            categories
                .entry("last_elite".into())
                .or_default()
                .insert(def.clone());
        }
    }

    // 3. Parse & validate mechanisms (if enabled)
    let mechanisms_enabled = overrides.mechanisms_enabled.unwrap_or(true);
    let effects = if mechanisms_enabled {
        match mechanisms_json {
            Some(bytes) => parse_mechanisms(bytes)?,
            None => HashMap::new(),
        }
    } else {
        HashMap::new()
    };

    let mut missing_sources = Vec::new();
    for (source, records) in &effects {
        if !def_set.contains(source) {
            missing_sources.push(source.clone());
        }
        for record in records {
            if let Some(obj) = record.get("object") {
                if !def_set.contains(obj) {
                    return Err(format!(
                        "Effect object {obj:?} on {source} absent from native catalog"
                    ));
                }
            }
            if let Some(param) = record.get("parameter") {
                stat_names.insert(param.clone());
            }
        }
    }
    if !missing_sources.is_empty() {
        missing_sources.sort();
        return Err(format!(
            "Effect sources absent from native catalog: {missing_sources:?}"
        ));
    }

    // 4. Build numeric transforms & anchors (with optional overrides)
    let mut anchors: BTreeMap<String, Vec<f64>> = DEFAULT_ANCHORS
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.to_vec()))
        .collect();
    if let Some(override_anchors) = overrides.anchors {
        for (name, vals) in override_anchors {
            anchors.insert(name, vals);
        }
    }
    for (name, values) in &anchors {
        if values.len() < 2
            || values.iter().any(|x| !x.is_finite())
            || values.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(format!("Invalid two_hot anchor profile {name}"));
        }
    }

    let scaled_log_divisor = overrides
        .scaled_log_divisor
        .unwrap_or(DEFAULT_SCALED_LOG_DIVISOR);
    if !scaled_log_divisor.is_finite() || scaled_log_divisor <= 0.0 {
        return Err("Invalid scaled_log_divisor".into());
    }

    let default_rules: HashMap<&str, &str> = DEFAULT_NUMERIC_RULES.iter().copied().collect();
    let mut numeric: BTreeMap<String, String> = BTreeMap::new();
    for &field in NUMERIC_FIELDS {
        let transform = default_rules
            .get(field)
            .copied()
            .unwrap_or(DEFAULT_TRANSFORM);
        numeric.insert(field.to_string(), transform.to_string());
    }
    for &(_, content, scope) in MEMORY_FIELDS {
        let transform = if content == "run_counter" { DEFAULT_TRANSFORM } else { "linear" };
        numeric.insert(format!("memory.{scope}"), transform.to_string());
    }
    for name in &stat_names {
        let field = format!("stats.{name}");
        let transform = default_rules
            .get(field.as_str())
            .copied()
            .unwrap_or(DEFAULT_TRANSFORM);
        numeric.insert(field, transform.to_string());
    }
    if let Some(override_transforms) = overrides.transforms {
        let mut unknown = Vec::new();
        for key in override_transforms.keys() {
            if !numeric.contains_key(key) {
                unknown.push(key.clone());
            }
        }
        if !unknown.is_empty() {
            unknown.sort();
            return Err(format!("Unknown numeric fields: {unknown:?}"));
        }
        for (k, v) in override_transforms {
            numeric.insert(k, v);
        }
    }
    for (field, transform) in &numeric {
        if let Some(profile) = transform.strip_prefix("two_hot:") {
            if !anchors.contains_key(profile) {
                return Err(format!(
                    "Unknown two_hot anchor profile {profile} for {field}"
                ));
            }
        } else if !matches!(
            transform.as_str(),
            "linear" | "signed_log" | "scaled_signed_log"
        ) {
            return Err(format!("Unknown numeric transform {field}: {transform}"));
        }
    }

    // 5. Build categories & feature symbols
    {
        let page_keys = categories.entry("page_key".into()).or_default();
        for def in &definitions {
            if let Some(ev) = def.strip_prefix("EVENT.") {
                page_keys.insert(format!("{ev}.pages.INITIAL"));
            }
        }
    }
    for &(cat, vals) in ENUM_CATEGORIES {
        let entry = categories.entry(cat.into()).or_default();
        for &v in vals {
            entry.insert(v.into());
        }
    }
    for &flag in FLAGS {
        let entry = categories.entry(flag.into()).or_default();
        entry.clear();
        entry.insert("true".into());
        entry.insert("false".into());
    }

    let na_set: HashSet<&str> = NA_FIELDS.iter().copied().collect();
    let unknown_set: HashSet<&str> = UNKNOWN_FIELDS.iter().copied().collect();

    let mut features: BTreeSet<String> = ENTITY_KINDS
        .iter()
        .map(|k| format!("kind:{k}"))
        .collect();
    for &(kind, _, _) in MEMORY_FIELDS {
        features.insert(format!("kind:{kind}"));
    }
    for (key, vals) in &categories {
        features.insert(format!("cat:{key}:?"));
        for v in vals {
            features.insert(format!("cat:{key}:{v}"));
        }
    }
    for (field, transform) in &numeric {
        features.insert(format!("num:{field}"));
        features.insert(format!("state:{field}:zero"));
        if na_set.contains(field.as_str()) || field.starts_with("memory.") {
            features.insert(format!("state:{field}:na"));
        }
        if unknown_set.contains(field.as_str()) || field.starts_with("memory.") {
            features.insert(format!("state:{field}:unknown"));
        }
        if let Some(profile) = transform.strip_prefix("two_hot:") {
            if let Some(bins) = anchors.get(profile) {
                for k in 0..bins.len() {
                    features.insert(format!("num:{field}:bin:{k}"));
                }
            }
        }
    }
    for records in effects.values() {
        for record in records {
            for (k, v) in record {
                if k != "parameter" && k != "object" {
                    features.insert(format!("effect:{k}:{v}"));
                }
            }
        }
    }

    // 6. Assign 1-indexed IDs (def:* then sorted features)
    let mut ids_map: HashMap<String, u32, SymbolHasher> =
        HashMap::with_capacity_and_hasher(definitions.len() + features.len(), SymbolHasher::default());
    let mut ids_json: Map<String, Value> = Map::new();
    let mut next_id: u32 = 1;
    for def in &definitions {
        let sym = format!("def:{def}");
        ids_map.insert(sym.clone(), next_id);
        ids_json.insert(sym, json!(next_id));
        next_id += 1;
    }
    for feat in &features {
        ids_map.insert(feat.clone(), next_id);
        ids_json.insert(feat.clone(), json!(next_id));
        next_id += 1;
    }
    let table_size = next_id as usize;

    // 7. Compile ScenePolicy & assemble Vocabulary
    let mut scene_policy = default_scene_policy_json();
    if let Some(sp) = overrides.scene_policy {
        if let Some(secs) = sp.combat_hidden_sections {
            scene_policy.combat_hidden_sections =
                resolve_section_names(&secs, "combat_hidden_sections")?;
        }
        if let Some(secs) = sp.noncombat_hidden_sections {
            scene_policy.noncombat_hidden_sections =
                resolve_section_names(&secs, "noncombat_hidden_sections")?;
        }
        if let Some(secs) = sp.count_fold_sections {
            scene_policy.count_fold_sections =
                resolve_section_names(&secs, "count_fold_sections")?;
        }
    }
    let compiled_policy = ScenePolicy::try_from_json(&scene_policy)?;

    let sections_map: HashMap<String, u32, SymbolHasher> = Section::ALL
        .iter()
        .map(|s| (s.as_str().to_string(), s.as_u32()))
        .collect();
    let roles_map: HashMap<String, u32, SymbolHasher> = Role::ALL
        .iter()
        .map(|r| (r.as_str().to_string(), r.as_u32()))
        .collect();
    let relations_map: HashMap<String, u32, SymbolHasher> = Relation::ALL
        .iter()
        .map(|r| (r.as_str().to_string(), r.as_u32()))
        .collect();
    let moves_map: HashMap<String, u32, SymbolHasher> = moves
        .iter()
        .enumerate()
        .map(|(i, m)| (m.clone(), i as u32))
        .collect();
    let verbs_map: HashMap<String, u32, SymbolHasher> = NATIVE_VERBS
        .iter()
        .map(|(v, op)| ((*v).to_string(), op.as_u32()))
        .collect();

    let transforms_map: HashMap<String, String, SymbolHasher> = numeric
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let anchors_map: HashMap<String, Vec<f64>, SymbolHasher> = anchors
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let categories_set: HashSet<String, SymbolHasher> =
        categories.keys().cloned().collect();

    // Canonical metadata JSON (same format as install() payload)
    let effects_btree: BTreeMap<&String, &Vec<BTreeMap<String, String>>> =
        effects.iter().collect();
    let sections_btree: BTreeMap<&str, u32> = Section::ALL
        .iter()
        .map(|s| (s.as_str(), s.as_u32()))
        .collect();
    let roles_btree: BTreeMap<&str, u32> = Role::ALL
        .iter()
        .map(|r| (r.as_str(), r.as_u32()))
        .collect();
    let relations_btree: BTreeMap<&str, u32> = Relation::ALL
        .iter()
        .map(|r| (r.as_str(), r.as_u32()))
        .collect();
    let moves_btree: BTreeMap<&String, u32> = moves
        .iter()
        .enumerate()
        .map(|(i, m)| (m, i as u32))
        .collect();
    let verbs_btree: BTreeMap<&str, u32> = NATIVE_VERBS
        .iter()
        .map(|(v, op)| (*v, op.as_u32()))
        .collect();
    let scene_policy_val = json!({
        "version": scene_policy.version,
        "combat_section": scene_policy.combat_section,
        "map_nodes_section": scene_policy.map_nodes_section,
        "combat_hidden_sections": scene_policy.combat_hidden_sections,
        "noncombat_hidden_sections": scene_policy.noncombat_hidden_sections,
        "map_origin_relation": scene_policy.map_origin_relation,
        "map_child_relation": scene_policy.map_child_relation,
        "target_preview_role": scene_policy.target_preview_role,
        "leaf_fold_kinds": scene_policy.leaf_fold_kinds,
        "owner_bind_kinds": scene_policy.owner_bind_kinds,
        "preview_source_edges": scene_policy.preview_source_edges,
        "preview_target_edges": scene_policy.preview_target_edges,
        "count_fold_sections": scene_policy.count_fold_sections,
        "travel_operation": scene_policy.travel_operation,
        "row_role": scene_policy.row_role,
        "col_role": scene_policy.col_role,
    });
    let plan_val = json!({
        "game": GAME,
        "adapter": ADAPTER,
        "rules": env!("SPIRE_RULESET_SHA256"),
        "ids": Value::Object(ids_json),
        "transforms": numeric,
        "anchors": anchors,
        "scaled_log_divisor": scaled_log_divisor,
        "categories": categories.keys().collect::<Vec<_>>(),
        "effects": effects_btree,
        "sections": sections_btree,
        "roles": roles_btree,
        "relations": relations_btree,
        "moves": moves_btree,
        "verbs": verbs_btree,
        "operations": Operation::NAMES,
        "scene_policy": scene_policy_val,
    });
    let metadata_json =
        serde_json::to_string(&plan_val).map_err(|e| format!("Failed to serialize vocab: {e}"))?;
    let vocabulary_id = sha256_hex(metadata_json.as_bytes());

    let mut compiled_policy = compiled_policy;
    compiled_policy.set_vocab_tables(&ids_map, &roles_map, &relations_map);
    let vocab = Vocabulary {
        identity: Arc::new(()),
        projection: OnceLock::new(),
        compiled_scene_policy: OnceLock::new(),
        game: GAME.to_string(),
        adapter: ADAPTER.to_string(),
        rules: env!("SPIRE_RULESET_SHA256").to_string(),
        ids: ids_map,
        transforms: transforms_map,
        anchors: anchors_map,
        scaled_log_divisor,
        categories: categories_set,
        effects,
        sections: sections_map,
        roles: roles_map,
        relations: relations_map,
        moves: moves_map,
        verbs: verbs_map,
        scene_policy,
    };
    let _ = vocab.compiled_scene_policy.set(Arc::new(compiled_policy));
    vocab.compile_projection()?;

    let summary = VocabularySummary {
        vocabulary_id,
        table_size,
        definitions,
        moves,
        metadata_json,
    };
    Ok((vocab, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn schema_metadata_is_valid_and_deterministic() {
        let raw = schema_metadata_json();
        let val: Value = serde_json::from_str(raw).expect("valid json");
        assert_eq!(val["version"], 1);
        assert_eq!(val["sections"].as_array().unwrap().len(), 31);
        assert_eq!(val["roles"].as_array().unwrap().len(), 19);
        assert_eq!(val["scene_kinds"].as_array().unwrap().len(), 4);
        assert_eq!(val["relations"].as_array().unwrap().len(), 19);
        assert_eq!(val["operations"].as_array().unwrap().len(), 19);
        assert_eq!(val["native_verbs"].as_array().unwrap().len(), 19);
        assert_eq!(val["digest"].as_str().unwrap().len(), 64);
    }

    #[test]
    fn rows_emitted_fields_exist_in_default_vocabulary() {
        let fork_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
            .expect("spire-sim root containing campaign/ and versions/");
        let (vocab, _summary) =
            build_default_vocabulary(fork_dir, None, None).expect("default vocabulary");
        let rows_src = include_str!("rows.rs");

        let extract_field_literals = |needle: &str| -> BTreeSet<String> {
            let mut fields = BTreeSet::new();
            let mut rest = rows_src;
            while let Some(pos) = rest.find(needle) {
                rest = &rest[pos + needle.len()..];
                let trimmed = rest.trim_start();
                if let Some(after_q1) = trimmed.strip_prefix('"') {
                    if let Some(q2) = after_q1.find('"') {
                        let field = &after_q1[..q2];
                        if !field.is_empty() {
                            fields.insert(field.to_string());
                        }
                        rest = &after_q1[q2 + 1..];
                    }
                }
            }
            fields
        };

        let num_fields = extract_field_literals("self.emit_num(p, ");
        let cat_fields = extract_field_literals("self.emit_cat(v, p, ");
        let bool_fields = extract_field_literals("self.emit_bool(v, p, ");

        assert!(!num_fields.is_empty());
        assert!(!cat_fields.is_empty());
        assert!(!bool_fields.is_empty());

        let missing_num: Vec<_> = num_fields
            .iter()
            .filter(|f| !vocab.transforms.contains_key(f.as_str()))
            .cloned()
            .collect();
        let missing_cat: Vec<_> = cat_fields
            .iter()
            .filter(|f| !vocab.categories.contains(f.as_str()))
            .cloned()
            .collect();
        let missing_bool: Vec<_> = bool_fields
            .iter()
            .filter(|f| !vocab.categories.contains(f.as_str()))
            .cloned()
            .collect();

        assert!(
            missing_num.is_empty(),
            "rows.rs emit_num fields missing from default vocabulary: {missing_num:?}"
        );
        assert!(
            missing_cat.is_empty(),
            "rows.rs emit_cat fields missing from default vocabulary: {missing_cat:?}"
        );
        assert!(
            missing_bool.is_empty(),
            "rows.rs emit_bool fields missing from default vocabulary: {missing_bool:?}"
        );
    }
}
