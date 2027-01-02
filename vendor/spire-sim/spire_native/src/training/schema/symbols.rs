//! Declarative Scene & Vocabulary schema enums, default ScenePolicy tables,
//! and static entity/flag/enum/numeric definitions.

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
            pub(crate) const COUNT: usize = Self::ALL.len();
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

impl Role {
    /// Fixed V8 ActionHead slot assignment:
    /// - `0..3`: entity reference slot (`0=source, 1=target, 2=map_node`)
    /// - `3..18`: scalar slot `val - 3` (`0..15`)
    /// - `-1`: ignored (`target_preview`)
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) const fn v8_slot(self) -> i8 {
        match self {
            Self::Source => 0,
            Self::Target => 1,
            Self::MapNode => 2,
            Self::Row => 3,
            Self::Col => 4,
            Self::ActualDamageToTarget => 5,
            Self::ActualHpLossToTarget => 6,
            Self::KillsTarget => 7,
            Self::TotalAoeHpLoss => 8,
            Self::KillsCount => 9,
            Self::GainedBlock => 10,
            Self::NetEnergyDelta => 11,
            Self::CardsDrawn => 12,
            Self::PlayerHpDelta => 13,
            Self::IncomingTotalDamage => 14,
            Self::IncomingUnblockedHpLoss => 15,
            Self::HpAfterEndTurn => 16,
            Self::LethalIfEndTurn => 17,
            Self::TargetPreview => -1,
        }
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
pub(crate) const MEMORY_FIELDS: &[(&str, &str, &str)] = &[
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

// Note: `"preview"` MUST remain in `ENTITY_KINDS` at its exact slot to preserve
// `tableSize` and `recipeVocabularyID` byte-compatibility with V8 checkpoints.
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
