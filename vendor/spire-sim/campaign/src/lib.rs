mod action_inputs;
mod actors_public;
pub mod cards_public;
mod critic;
pub mod items_public;
mod map_public;
mod memory_public;
mod milestones;
mod phase_inputs;
mod privileged;
mod reward_rerolls;
mod section_cache;
mod streams;
pub mod training;
mod values;

use serde_json::{json, Value};
use sts2_content::events::crystal_sphere::{CrystalSphereTool, InteractiveSphere, GRID_SIZE};
use sts2_content::run_callbacks::{
    initialize_run_setup, new_run_manager_for_character_with_ascension,
};
use sts2_core::run_manager::RunMilestone;
use sts2_core::runstate::{RoomType, ScreenReward};
use sts2_core::{
    cards::{card_model_entry, Card},
    potions::CharacterId,
    ActionResult, GameVersion, Phase, RunAction, RunManager,
};

pub const GAME: &str = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d";
/// Use the same public IDs as live rows. Upstream keeps version extensions
/// separate from frozen registries used by its own trained models.
pub fn training_model_ids() -> Vec<String> {
    use sts2_core::{
        card_afflictions::CardAfflictionKind,
        cards::{CardId, EnchantmentId},
        EventId, MonsterKind, PotionKind, PowerKind, RelicId,
    };

    let version = GameVersion::V0_114_0;
    let mut ids = Vec::new();
    for kind in MonsterKind::ALL_KNOWN.iter().chain(MonsterKind::V0113_ONLY) {
        let name = privileged::canonical_monster_class(kind.python_name());
        ids.push(format!("MONSTER.{}", privileged::model_entry(name)));
    }
    for kind in PowerKind::all_for(version) {
        ids.push(actors_public::power_model_id(kind.python_name()));
    }
    for kind in CardId::all_for(version) {
        ids.push(format!("CARD.{}", card_model_entry(kind)));
    }
    for kind in RelicId::all_for(version) {
        ids.push(format!("RELIC.{}", kind.to_python_name()));
    }
    for kind in PotionKind::ALL.into_iter().chain(PotionKind::V0111_ONLY).chain(PotionKind::V0113_ONLY) {
        ids.push(format!("POTION.{}", kind.python_name()));
    }
    for kind in EventId::all().iter().chain(&EventId::V0113_ONLY) {
        ids.push(format!("EVENT.{}", privileged::model_entry(kind.python_name())));
    }
    for kind in EnchantmentId::ALL {
        ids.push(format!("ENCHANTMENT.{}", kind.python_name()));
    }
    for kind in [
        CardAfflictionKind::Bound,
        CardAfflictionKind::Devoured,
        CardAfflictionKind::Entangled,
        CardAfflictionKind::Galvanized,
        CardAfflictionKind::Hexed,
        CardAfflictionKind::Ringing,
        CardAfflictionKind::Smog,
        CardAfflictionKind::Weighted,
        CardAfflictionKind::Tainted,
    ] {
        // Exhaustive match so any newly added upstream variant fails to compile until listed above.
        let _exhaustive = match kind {
            CardAfflictionKind::Bound
            | CardAfflictionKind::Devoured
            | CardAfflictionKind::Entangled
            | CardAfflictionKind::Galvanized
            | CardAfflictionKind::Hexed
            | CardAfflictionKind::Ringing
            | CardAfflictionKind::Smog
            | CardAfflictionKind::Weighted
            | CardAfflictionKind::Tainted => (),
        };
        ids.push(format!("AFFLICTION.{kind:?}").to_uppercase());
    }
    for orb in ["LIGHTNING", "FROST", "PLASMA", "DARK", "GLASS"] {
        ids.push(format!("ORB.{orb}_ORB"));
    }
    ids
}

pub const RULES: &str = "7d6d9e97d5a21e307c4afcd0b2d3eca1c4fecbbb";

#[derive(Clone)]
pub struct Campaign {
    pub cost_lists: sts2_core::energy_cost::ModifierArena,
    pub game: RunManager,
    pub character: String,
    pub seed: String,
    pub ascension: u8,
    history: Vec<usize>,
    reseeds: Vec<(usize, u64)>,
    value: values::Boundary,
    section_cache: std::cell::RefCell<section_cache::SectionCache>,
    selected: Option<RunAction>,
    empty_rewards: bool,
    combat_rewards: bool,
    grant_selected: Vec<usize>,
    deck_selected: Vec<usize>,
    combat_selected: Vec<u8>,
    shop_removal: bool,
    sphere: Option<InteractiveSphere>,
}

#[derive(Clone, Copy)]
enum Candidate {
    Raw(RunAction),
    Select(RunAction),
    Confirm(RunAction),
    RewardCard {
        group: usize,
        index: usize,
    },
    SacrificeReward {
        group: usize,
    },
    RerollReward {
        group: usize,
    },
    LeaveEmpty,
    Grant(usize),
    ConfirmGrant,
    DeckPick(RunAction, usize),
    ConfirmDeck,
    CombatSelect(u8),
    ConfirmCombat,
    BuyRemoval,
    ChestRelic(usize),
    LeaveChest,
    Divine {
        x: i32,
        y: i32,
        tool: CrystalSphereTool,
    },
}
impl Candidate {
    fn view(self) -> Value {
        match self {
            Self::Raw(a) | Self::Select(a) => action(a),
            Self::Confirm(_) => json!("confirm"),
            Self::RewardCard { group, index } => json!({"reward":group,"card":index}),
            Self::RerollReward { group } => json!({"reward":group,"alternative":"REROLL"}),
            Self::SacrificeReward { group } => json!({"reward":group,"alternative":"SACRIFICE"}),
            Self::Grant(i) => json!({"grant":i}),
            Self::ConfirmGrant | Self::ConfirmDeck | Self::ConfirmCombat => json!("confirm"),
            Self::CombatSelect(i) => json!({"choose":i}),
            Self::DeckPick(raw, _) => action(raw),
            Self::Divine { x, y, tool } => json!({"divine":[format!("{tool:?}"),x,y]}),
            Self::BuyRemoval => json!("buy_removal"),
            Self::ChestRelic(i) => json!({"chest_relic":i}),
            Self::LeaveChest => json!("leave_room"),
            Self::LeaveEmpty => json!("leave_rewards"),
        }
    }
}

fn action(a: RunAction) -> Value {
    use RunAction::*;
    match a {
        Move { col } => json!({"move":col}),
        PlayCard { hand_idx, target } => json!({"play":hand_idx,"target":target}),
        EndTurn => json!("end_turn"),
        CombatResolveChoice { option } => json!({"choose":option}),
        CombatResolveChoiceTakeFirst { count } => json!({"take_first":count}),
        DrinkPotion {
            potion_slot,
            target,
        } => json!({"use_potion":potion_slot,"target":target}),
        PickCardReward { idx } => json!({"reward_card":idx}),
        PickRelicReward => json!("take_relic"),
        SkipRelic => json!("skip_relic"),
        PickBossRelic { idx } => json!({"event":idx}),
        LeaveShop => json!("leave_shop"),
        ShopBuyCard { idx } => json!({"buy_card":idx}),
        ShopBuyRelic { idx } => json!({"buy_relic":idx}),
        ShopBuyPotion { idx } => json!({"buy_potion":idx}),
        ShopRemoveCard { deck_idx } => json!({"shop_remove":deck_idx}),
        RestOption { idx } => json!({"rest":idx}),
        SmithCard { idx } => json!({"smith":idx}),
        PotionSwap { discard_slot } => json!({"swap_potion":discard_slot}),
        EventChoice { idx } => json!({"event":idx}),
        CollectTreasure => json!("collect_treasure"),
        SacrificeCardReward => json!("sacrifice_card_reward"),
        RemoveDeckCard { idx } => json!({"remove":idx}),
        UpgradeDeckCard { idx } => json!({"upgrade":idx}),
        TransformDeckCard { idx } => json!({"transform":idx}),
        ConfirmDeckSelection => json!("confirm"),
        EnchantDeckCard { idx } => json!({"enchant":idx}),
        GrantDeckCard { idx } => json!({"grant":idx}),
        BlitzChoice { idx } => json!({"blitz":idx}),
        TakeChestRelic { idx } => json!({"chest_relic":idx}),
        UsePotionOutOfCombat { potion_slot } => json!({"use_potion":potion_slot}),
        DiscardPotion { potion_slot } => json!({"discard_potion":potion_slot}),
        TakeReward { idx } => json!({"reward":idx}),
        SkipReward { idx } => json!({"skip_reward":idx}),
        ProceedRewards => json!("leave_rewards"),
        _ => json!("unsupported"),
    }
}

fn card(c: &Card) -> Value {
    json!({"id":format!("CARD.{}",card_model_entry(c.card_id)),"upgraded":c.upgraded})
}

impl Campaign {
    fn reset(character: &str, seed: &str, ascension: u8) -> Result<Self, String> {
        let who = match character {
            "CHARACTER.IRONCLAD" => CharacterId::Ironclad,
            "CHARACTER.SILENT" => CharacterId::Silent,
            "CHARACTER.DEFECT" => CharacterId::Defect,
            "CHARACTER.REGENT" => CharacterId::Regent,
            "CHARACTER.NECROBINDER" => CharacterId::Necrobinder,
            "CHARACTER.FOOL" => CharacterId::Fool,
            _ => return Err("Unknown character".into()),
        };
        let cost_lists = sts2_core::energy_cost::ModifierArena::default();
        cost_lists.activate();
        let version = GameVersion::V0_114_0;
        let master = version.run_seed_hash(seed);
        let mut game = new_run_manager_for_character_with_ascension(master as i32, who, ascension)
            .with_game_version(version)
            .with_run_seed(master)
            .with_neow_start()
            .with_rolled_act1();
        game.interactive_act_entrances = true;
        game.run_state.set_agent_decisions();
        game.run_state.direct_card_selector = true;
        game.run_state.offer_lethal_event_options = true;
        game.run_state.interactive_card_removal = true;
        game.run_state.interactive_card_upgrade = true;
        game.run_state.interactive_card_transform = true;
        game.run_state.interactive_potion_swap = true;
        game.run_state.ooc_potion_actions = true;
        game.run_state.reward_screen = true;
        initialize_run_setup(&mut game);
        Ok(Self {
            cost_lists,
            game,
            seed: seed.into(),
            character: character.into(),
            ascension,
            history: Vec::new(),
            reseeds: Vec::new(),
            value: values::Boundary::default(),
            section_cache: Default::default(),
            selected: None,
            empty_rewards: false,
            combat_rewards: false,
            grant_selected: Vec::new(),
            deck_selected: Vec::new(),
            combat_selected: Vec::new(),
            shop_removal: false,
            sphere: None,
        })
    }
    fn chest(&self) -> Option<Vec<usize>> {
        let rewards = self.game.reward_screen()?;
        if rewards.is_empty()
            || !rewards
                .iter()
                .all(|e| matches!(e.reward, ScreenReward::ChestRelic(_)))
        {
            return None;
        }
        Some(rewards.iter().map(|e| e.index).collect())
    }
    fn has_pending_interrupt(&self) -> bool {
        let rs = &self.game.run_state;
        !rs.pending_potion_swaps.is_empty()
            || !rs.pending_card_grants.is_empty()
            || rs.pending_claws_selection.is_some()
            || rs.pending_choice.is_some()
            || rs.pending_deck_removals > 0
            || rs.pending_deck_upgrades > 0
            || !rs.pending_deck_transforms.is_empty()
            || !rs.pending_deck_enchants.is_empty()
    }
    fn with_usable_potions(&self, mut options: Vec<Candidate>) -> Vec<Candidate> {
        options.extend(
            self.game
                .get_available_actions()
                .into_iter()
                .filter(|a| {
                    matches!(
                        a,
                        RunAction::UsePotionOutOfCombat { .. } | RunAction::DiscardPotion { .. }
                    )
                })
                .map(Candidate::Raw),
        );
        options
    }
    fn filter_rest_actions(&self, actions: &mut Vec<RunAction>) {
        use sts2_core::runstate::RestSiteOption;
        use sts2_core::RelicId;
        if self.game.phase() != Phase::RestSite {
            return;
        }
        let rs = &self.game.run_state;
        let options = rs.rest_site_options();
        if !actions.iter().any(|a| {
            matches!(a, RunAction::RestOption { idx }
            if matches!(options.get(*idx), Some(RestSiteOption::Smith { enabled: true })))
        }) {
            return;
        }
        let nominal = rs.compute_rest_site_heal_amount(rs.max_hp * 30 / 100);
        if rs.current_hp < rs.max_hp && nominal > 0 {
            return;
        }
        // These v0.114.0 relics add a benefit to Heal independently of HP restored.
        if rs.active_relics().iter().any(|r| {
            matches!(
                r,
                RelicId::DreamCatcher | RelicId::StoneHumidifier | RelicId::TinyMailbox
            )
        }) {
            return;
        }
        actions.retain(|a| {
            !matches!(a, RunAction::RestOption {idx}
            if matches!(options.get(*idx), Some(RestSiteOption::Rest)))
        });
    }

    fn candidates(&self) -> Vec<Candidate> {
        if self.value.completed_map {
            return Vec::new();
        }
        if let Some(s) = &self.sphere {
            let mut moves = Vec::new();
            for x in 0..GRID_SIZE {
                for y in 0..GRID_SIZE {
                    if s.board.is_hidden(x, y) {
                        for tool in [CrystalSphereTool::Small, CrystalSphereTool::Big] {
                            moves.push(Candidate::Divine { x, y, tool });
                        }
                    }
                }
            }
            return moves;
        }
        if let Some(a) = self.selected {
            return vec![Candidate::Confirm(a)];
        }
        if self.empty_rewards && !self.has_pending_interrupt() {
            return self.with_usable_potions(vec![Candidate::LeaveEmpty]);
        }
        if let Some(chest) = self.chest() {
            let mut options = chest
                .into_iter()
                .map(Candidate::ChestRelic)
                .collect::<Vec<_>>();
            options.push(Candidate::LeaveChest);
            return self.with_usable_potions(options);
        }
        let mut available = self.game.get_available_actions();
        if self.game.phase() == Phase::Combat {
            // The search core puts free attack buffs (Rage) first. The native decision
            // enumerates the playable hand by position and then the targets of each card.
            let cards = available.partition_point(|a| matches!(a, RunAction::PlayCard { .. }));
            available[..cards].sort_by_key(|a| match a {
                RunAction::PlayCard { hand_idx, .. } => *hand_idx,
                _ => unreachable!(),
            });
        }
        self.filter_rest_actions(&mut available);
        let belt_full_can_procure = self.game.run_state.potions.len()
            >= self.game.run_state.potion_belt_cap()
            && !sts2_core::run_effects::would_veto_procure_potion(&self.game.run_state);
        available.retain(|a| match a {
            RunAction::UsePotionOutOfCombat { .. } => {
                !matches!(self.game.phase(), Phase::CardReward | Phase::Treasure)
            }
            RunAction::TakeReward { idx } if belt_full_can_procure => {
                !self.game.reward_screen().is_some_and(|entries| {
                    entries
                        .iter()
                        .any(|e| e.index == *idx && matches!(e.reward, ScreenReward::Potion(_)))
                })
            }
            _ => true,
        });
        if self.game.phase() == Phase::Combat {
            if let Some(choice) = self
                .game
                .combat
                .as_ref()
                .and_then(|c| c.pending_choice.as_ref())
            {
                if choice.max_select > 1 {
                    let mut picks = Vec::new();
                    if self.combat_selected.len() < usize::from(choice.max_select) {
                        picks.extend(
                            available
                                .iter()
                                .filter_map(|a| match *a {
                                    RunAction::CombatResolveChoice { option: Some(i) } => {
                                        u8::try_from(i).ok()
                                    }
                                    _ => None,
                                })
                                .filter(|i| !self.combat_selected.contains(i))
                                .map(Candidate::CombatSelect),
                        );
                    }
                    if self.combat_selected.len() >= usize::from(choice.min_select) {
                        picks.push(Candidate::ConfirmCombat);
                    }
                    return picks;
                }
            }
        }
        if available
            .iter()
            .any(|a| matches!(a, RunAction::GrantDeckCard { .. }))
        {
            if let Some(g) = self.game.run_state.pending_card_grants.first() {
                let mut opts = Vec::new();
                if self.grant_selected.len() < g.pick {
                    opts.extend(
                        (0..g.options.len())
                            .filter(|i| !self.grant_selected.contains(i))
                            .map(Candidate::Grant),
                    );
                }
                if self.grant_selected.len() >= g.min_pick {
                    opts.push(Candidate::ConfirmGrant);
                }
                return opts;
            }
        }
        if let Some(&first) = available.first() {
            let rs = &self.game.run_state;
            let optional = matches!(first, RunAction::EnchantDeckCard { .. })
                && rs.pending_deck_enchants.first().is_some_and(|e| e.optional);
            let count = match first {
                RunAction::RemoveDeckCard { .. } => rs.pending_deck_removals as usize,
                RunAction::TransformDeckCard { .. } if rs.pending_claws_selection.is_none() => {
                    let first = &rs.pending_deck_transforms[0];
                    rs.pending_deck_transforms
                        .iter()
                        .enumerate()
                        .take_while(|(n, next)| {
                            if *next == first {
                                return true;
                            }
                            let mut same_batch = first.clone();
                            same_batch.event_stream_roll = first
                                .event_stream_roll
                                .map(|(event, skip)| (event, skip + *n as u32));
                            **next == same_batch
                        })
                        .count()
                }
                RunAction::UpgradeDeckCard { .. } => rs.pending_deck_upgrades as usize,
                RunAction::EnchantDeckCard { .. } => rs
                    .pending_deck_enchants
                    .iter()
                    .take_while(|e| Some(*e) == rs.pending_deck_enchants.first())
                    .count(),
                _ => 0,
            };
            if count > 1
                || optional
                || matches!(first, RunAction::RemoveDeckCard { .. }) && count > 0
            {
                let offers = self.deck_indices(first);
                let count = count.min(offers.len());
                let mut picks = Vec::new();
                if self.deck_selected.len() < count {
                    picks.extend(available.iter().zip(&offers).filter_map(
                        |(action, deck_index)| {
                            (!self.deck_selected.contains(deck_index))
                                .then_some(Candidate::DeckPick(*action, *deck_index))
                        },
                    ));
                }
                if optional || self.deck_selected.len() == count || offers.len() == count {
                    picks.push(Candidate::ConfirmDeck);
                }
                return picks;
            }
        }
        if self.shop_removal {
            return available
                .into_iter()
                .filter(|a| matches!(a, RunAction::ShopRemoveCard { .. }))
                .map(Candidate::Select)
                .collect();
        }
        let confirms = available.contains(&RunAction::ConfirmDeckSelection);
        let mut result = Vec::with_capacity(available.len());
        let mut removal = false;
        for a in available {
            match a {
                RunAction::TakeReward { idx } => {
                    let entry = self
                        .game
                        .reward_screen()
                        .and_then(|r| r.iter().find(|e| e.index == idx));
                    if let Some(ScreenReward::Card(reward)) = entry.map(|e| &e.reward) {
                        result.extend(
                            (0..reward.options.len())
                                .map(|index| Candidate::RewardCard { group: idx, index }),
                        );
                        if self
                            .game
                            .run_state
                            .owns_active_relic(sts2_core::RelicId::Driftwood)
                            && reward.reroll != sts2_core::runstate::CardRewardRoll::Custom
                        {
                            result.push(Candidate::RerollReward { group: idx });
                        }
                        if self
                            .game
                            .run_state
                            .owns_active_relic(sts2_core::RelicId::PaelsWing)
                        {
                            result.push(Candidate::SacrificeReward { group: idx });
                        }
                    } else {
                        result.push(Candidate::Raw(a));
                    }
                }
                RunAction::SkipReward { .. } => (),
                RunAction::SmithCard { .. } => result.push(Candidate::Select(a)),
                RunAction::PickCardReward { idx: Some(_) }
                    if self.game.card_offer_choose_screen() =>
                {
                    result.push(Candidate::Select(a))
                }
                RunAction::PickCardReward { idx: None } if self.game.card_offer_choose_screen() => {
                    result.push(Candidate::Confirm(a))
                }
                RunAction::ShopRemoveCard { .. } => {
                    if !removal {
                        result.push(Candidate::BuyRemoval);
                        removal = true;
                    }
                }
                RunAction::UpgradeDeckCard { .. }
                | RunAction::TransformDeckCard { .. }
                | RunAction::EnchantDeckCard { .. }
                    if !confirms =>
                {
                    result.push(Candidate::Select(a))
                }
                RunAction::CombatResolveChoice { option: Some(_) }
                    if self
                        .game
                        .combat
                        .as_ref()
                        .and_then(|c| c.pending_choice.as_ref())
                        .is_some_and(|p| p.max_select == 1) =>
                {
                    result.push(Candidate::Select(a))
                }
                _ => result.push(Candidate::Raw(a)),
            }
        }
        result
    }
    fn deck_indices(&self, action: RunAction) -> Vec<usize> {
        let rs = &self.game.run_state;
        match action {
            RunAction::RemoveDeckCard { .. } => rs.removal_offer_order(),
            RunAction::TransformDeckCard { .. } => self.game.transform_eligible_deck_indices(),
            RunAction::EnchantDeckCard { .. } => self.game.enchant_eligible_deck_indices(),
            RunAction::UpgradeDeckCard { .. } => rs
                .master_deck
                .iter()
                .enumerate()
                .filter_map(|(i, card)| card.is_upgradable().then_some(i))
                .collect(),
            _ => Vec::new(),
        }
    }
    fn confirm_deck(&mut self) -> Result<(), String> {
        let kind = *self
            .game
            .get_available_actions()
            .first()
            .ok_or("Deck selection closed")?;
        let mut choices = std::mem::take(&mut self.deck_selected);
        let offers = self.deck_indices(kind);
        let batch = self
            .game
            .run_state
            .pending_deck_enchants
            .first()
            .filter(|_| matches!(kind, RunAction::EnchantDeckCard { .. }))
            .cloned();
        let optional = batch.as_ref().is_some_and(|e| e.optional);
        let batch_size = self
            .game
            .run_state
            .pending_deck_enchants
            .iter()
            .take_while(|e| Some(*e) == batch.as_ref())
            .count();
        let partial_choice = optional && choices.len() < batch_size;
        // The native selector can finish immediately when the whole offer is required.
        if !optional
            && choices.len() < offers.len()
            && self
                .candidates()
                .iter()
                .any(|a| matches!(a, Candidate::ConfirmDeck))
        {
            choices = offers;
        }
        for (n, &original) in choices.iter().enumerate() {
            let shifts = matches!(
                kind,
                RunAction::RemoveDeckCard { .. } | RunAction::TransformDeckCard { .. }
            );
            let current = if shifts {
                original - choices[..n].iter().filter(|&&old| old < original).count()
            } else {
                original
            };
            let idx = self
                .deck_indices(kind)
                .iter()
                .position(|&value| value == current)
                .ok_or("Selected deck instance disappeared before confirmation")?;
            let cmd = match kind {
                RunAction::RemoveDeckCard { .. } => RunAction::RemoveDeckCard { idx },
                RunAction::TransformDeckCard { .. } => RunAction::TransformDeckCard { idx },
                RunAction::EnchantDeckCard { .. } => RunAction::EnchantDeckCard { idx },
                RunAction::UpgradeDeckCard { .. } => RunAction::UpgradeDeckCard { idx },
                _ => return Err("Invalid pending deck operation".into()),
            };
            self.apply_rule(cmd)?;
        }
        if partial_choice && self.game.run_state.pending_deck_enchants.first() == batch.as_ref() {
            self.game.decline_optional_deck_enchants();
        }
        Ok(())
    }
    fn apply_rule(&mut self, a: RunAction) -> Result<(), String> {
        if matches!(a, RunAction::Unhandled) {
            return Err("Unhandled campaign action".into());
        }
        let result = self.game.take_action(a);
        if matches!(result, ActionResult::Advanced | ActionResult::RunOver) {
            Ok(())
        } else {
            Err(format!(
                "Rule engine rejected listed action {a:?}: {result:?}"
            ))
        }
    }
    fn advance(&mut self, index: usize) -> Result<training::StepProgress, String> {
        let a = *self
            .candidates()
            .get(index)
            .ok_or("Candidate index out of range")?;
        self.game.emitted_milestones.clear();
        let previous = self.game.phase();
        let map_move = if let Candidate::Raw(RunAction::Move { col }) = a {
            let run = &self.game.run_state;
            Some((
                run.act_index,
                run.visited_map_coords.len(),
                values::Travel {
                    step: self.history.len(),
                    col,
                    row: 0,
                    floor: values::floor(run),
                    owner: values::player(run),
                    observed: values::public_history(run),
                    reseeds: self.reseeds.len(),
                },
            ))
        } else {
            None
        };
        match a {
            Candidate::Raw(RunAction::EventChoice { idx })
                if self.game.run_state.current_event == Some(sts2_core::EventId::CrystalSphere) =>
            {
                self.sphere = Some(
                    InteractiveSphere::begin(&mut self.game.run_state, idx)
                        .ok_or("Invalid sphere option")?,
                );
            }
            Candidate::Divine { x, y, tool } => {
                let board = self.sphere.as_mut().ok_or("Missing sphere")?;
                if let Some(rewards) = board.click(&mut self.game.run_state, x, y, tool) {
                    self.sphere = None;
                    self.game.complete_crystal_sphere(rewards);
                }
            }
            Candidate::Raw(raw) => self.apply_rule(raw)?,
            Candidate::Select(raw) => self.selected = Some(raw),
            Candidate::BuyRemoval => self.shop_removal = true,
            Candidate::ChestRelic(i) => {
                self.apply_rule(RunAction::TakeReward { idx: i })?;
                if self.game.phase() == Phase::Rewards
                    && self.game.reward_screen().is_some_and(|r| r.is_empty())
                {
                    self.apply_rule(RunAction::ProceedRewards)?;
                }
            }
            Candidate::LeaveChest => {
                self.apply_rule(RunAction::ProceedRewards)?;
            }
            Candidate::DeckPick(_, i) => self.deck_selected.push(i),
            Candidate::ConfirmDeck => self.confirm_deck()?,
            Candidate::Grant(i) => self.grant_selected.push(i),
            Candidate::ConfirmGrant => {
                let indices = std::mem::take(&mut self.grant_selected);
                let grants_before = self.game.run_state.pending_card_grants.len();
                for (n, &original) in indices.iter().enumerate() {
                    let removed = indices[..n].iter().filter(|&&i| i < original).count();
                    self.apply_rule(RunAction::GrantDeckCard {
                        idx: original - removed,
                    })?;
                }
                // Optional multi-pick card grants (`min_pick == 0`, e.g. Orobas's Sea Glass)
                // are closed in `sts2_core` via `GrantDeckCard { idx: grant.options.len() }`.
                if self.game.run_state.pending_card_grants.len() == grants_before {
                    if let Some(g) = self.game.run_state.pending_card_grants.first() {
                        if g.min_pick == 0 {
                            let close_idx = g.options.len();
                            self.apply_rule(RunAction::GrantDeckCard { idx: close_idx })?;
                        }
                    }
                }
                if self
                    .game
                    .get_available_actions()
                    .contains(&RunAction::ConfirmDeckSelection)
                {
                    self.apply_rule(RunAction::ConfirmDeckSelection)?;
                }
            }
            Candidate::CombatSelect(i) => self.combat_selected.push(i),
            Candidate::ConfirmCombat => {
                let chosen = self.combat_selected.iter().copied().collect();
                let result = self.game.resolve_combat_choice_selection(chosen);
                if !matches!(result, ActionResult::Advanced | ActionResult::RunOver) {
                    return Err(format!("Rule engine rejected combat selection: {result:?}"));
                }
                self.combat_selected.clear();
            }
            Candidate::Confirm(raw) => {
                self.apply_rule(raw)?;
                self.selected = None;
                self.shop_removal = false;
            }
            Candidate::LeaveEmpty => self.empty_rewards = false,
            Candidate::RerollReward { group } => self
                .game
                .reroll_screen_card(group, reward_rerolls::custom)?,
            Candidate::SacrificeReward { group } => {
                self.apply_rule(RunAction::TakeReward { idx: group })?;
                self.apply_rule(RunAction::SacrificeCardReward)?;
            }
            Candidate::RewardCard { group, index } => {
                self.apply_rule(RunAction::TakeReward { idx: group })?;
                self.apply_rule(RunAction::PickCardReward { idx: Some(index) })?;
            }
        }
        if self.game.phase() == Phase::Rewards
            && previous != Phase::Rewards
            && previous != Phase::CardReward
        {
            self.combat_rewards = previous == Phase::Combat;
        }
        if self.combat_rewards
            && previous == Phase::Rewards
            && self.game.phase() == Phase::MapChoice
            && !matches!(a, Candidate::Raw(RunAction::ProceedRewards))
            && !self.has_pending_interrupt()
        {
            self.empty_rewards = true;
        }
        if self.game.phase() == Phase::Event && self.game.run_state.total_floor > 0 {
            self.game.bind_pending_event();
            self.game.open_fake_merchant_if_bound();
        }
        if let Some(c) = self.game.combat.as_mut() {
            sts2_core::monster_ai::observe_public_boundary(c);
        }
        self.history.push(index);
        let mut progress = training::StepProgress::default();
        if let Some((act, visited, mut travel)) = map_move {
            let run = &self.game.run_state;
            let arrival = run.visited_map_coords.get(visited);
            // The explicit Move onto an Ancient in acts 2 and 3 goes straight
            // to BossRelic. It never appends the row-zero point to the grid log.
            if act == run.act_index
                && (arrival.is_some_and(|p| p.col == travel.col)
                    || self.game.phase() == Phase::BossRelic)
            {
                progress.travel_act = Some(act);
            }
            travel.row = run.visited_map_coords.last().map_or(0, |p| p.row);
            self.value.map_move = Some(travel);
            self.value.map_fight = false;
        }
        for m in &self.game.emitted_milestones {
            match *m {
                RunMilestone::Begin { event, .. } => {
                    progress.battles += 1;
                    self.game.run_state.reloaded_pollinous = false;
                    self.value.map_fight = event.is_none();
                    if self.value.enabled {
                        self.value.entry =
                            Some((self.history.len(), Box::new(self.game.run_state.clone())));
                    }
                }
                // The first A10 act-3 boss emits Win with last=false.
                RunMilestone::Win {
                    act,
                    room: RoomType::Boss,
                    ..
                } => progress.boss_act = Some(act),
                _ => {}
            }
        }
        Ok(progress)
    }
    fn public_deck_index(&self, raw: Option<RunAction>) -> Option<usize> {
        let rs = &self.game.run_state;
        match raw {
            Some(RunAction::RemoveDeckCard { idx }) => rs.removal_offer_order().get(idx).copied(),
            Some(RunAction::UpgradeDeckCard { idx }) => rs
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| c.is_upgradable())
                .nth(idx)
                .map(|(i, _)| i),
            Some(RunAction::EnchantDeckCard { idx }) => {
                self.game.enchant_eligible_deck_indices().get(idx).copied()
            }
            Some(RunAction::TransformDeckCard { idx }) => self
                .game
                .transform_eligible_deck_indices()
                .get(idx)
                .copied(),
            Some(RunAction::ShopRemoveCard { deck_idx }) => Some(deck_idx),
            _ => None,
        }
    }

    fn public_action(&self, index: usize, a: Candidate) -> Value {
        // Alpha host refs use positions in the enabled decision list. The raw
        // rule index still selects the proper option when some options are locked.
        if matches!(a, Candidate::Raw(RunAction::EventChoice { .. })) {
            return json!({"event":index});
        }
        if let Candidate::Raw(RunAction::PickCardReward { idx: Some(i) }) = a {
            if self.game.card_reward_bundles().is_some() {
                return json!({"bundle":i});
            }
        }
        let mut value = a.view();
        let rs = &self.game.run_state;
        let raw = match a {
            Candidate::Raw(r) | Candidate::Select(r) => Some(r),
            Candidate::DeckPick(raw, _) => Some(raw),
            _ => None,
        };
        let deck_idx = self.public_deck_index(raw);
        if let Some(i) = deck_idx {
            value["deck_index"] = json!(i);
        }
        if let Some(RunAction::SmithCard { idx }) = raw {
            if let Some(c) = rs.pending_choice.as_ref().and_then(|p| p.options.get(idx)) {
                value["option"] = json!({"id": format!("CARD.{}", card_model_entry(c.card_id)), "upgraded":c.upgraded});
            }
        }
        if let Some(RunAction::PickCardReward { idx: Some(idx) }) = raw {
            if self.game.card_offer_choose_screen() {
                if let Some(id) = self.game.card_reward_options().get(idx) {
                    value["option"] = json!({"id":format!("CARD.{}", card_model_entry(*id)),
                                            "upgraded":self.game.card_reward_upgraded_flags().get(idx).copied().unwrap_or(false)});
                }
            }
        }
        if let Candidate::Grant(i) = a {
            if let Some(c) = rs
                .pending_card_grants
                .first()
                .and_then(|g| g.options.get(i))
            {
                value["option"] = card(c);
            }
        }
        if let Some(shop) = self.game.shop_inventory() {
            let active_relics = self.game.run_state.active_relics();
            match raw {
                Some(RunAction::ShopBuyCard { idx }) => {
                    if let Some(e) = shop.cards.iter().chain(&shop.colorless_cards).nth(idx) {
                        if let Some(c) = e.card {
                            value["item"] = json!(format!("CARD.{}", card_model_entry(c.card_id)));
                        }
                        value["price"] = json!(shop.cost(&active_relics, e.price));
                    }
                }
                Some(RunAction::ShopBuyRelic { idx }) => {
                    if let Some(e) = shop.relics.get(idx) {
                        if let Some(r) = e.relic_id {
                            value["item"] = json!(format!("RELIC.{}", r.to_python_name()));
                        }
                        value["price"] = json!(shop.cost(&active_relics, e.price));
                    }
                }
                Some(RunAction::ShopBuyPotion { idx }) => {
                    if let Some(e) = shop.potions.get(idx) {
                        if let Some(r) = e.potion_kind {
                            value["item"] = json!(format!("POTION.{}", r.python_name()));
                        }
                        value["price"] = json!(shop.cost(&active_relics, e.price));
                    }
                }
                _ => (),
            }
        }
        if let Some(RunAction::CombatResolveChoice { option: None }) = raw {
            return json!("confirm");
        }
        if let Some(c) = self
            .game
            .combat
            .as_ref()
            .filter(|_| self.game.phase() == Phase::Combat)
        {
            if let Some(i) = value["target"].as_u64() {
                if let Some(uid) = c.enemy_uids.get(i as usize) {
                    if let Some(live) = c.active_enemy_uids().iter().position(|x| x == uid) {
                        value["target"] = json!(live);
                    }
                }
            }
            for key in ["use_potion", "discard_potion"] {
                if let Some(i) = value[key].as_u64() {
                    if let Some(slot) = c.player.potion_slot_indices.get(i as usize) {
                        value[key] = json!(slot);
                    }
                }
            }
        } else {
            for key in ["use_potion", "discard_potion", "swap_potion"] {
                if let Some(i) = value[key].as_u64() {
                    if let Some(slot) = self.game.run_state.potion_slot_indices.get(i as usize) {
                        value[key] = json!(slot);
                    }
                }
            }
        }
        value
    }
    fn visible_deck(&self, mut describe: impl FnMut(&Card) -> Value) -> Vec<Value> {
        let deck = &self.game.run_state.master_deck;
        let mut stolen = Vec::new();
        if let Some(c) = self
            .game
            .combat
            .as_ref()
            .filter(|_| self.game.phase() == Phase::Combat)
        {
            for theft in &c.swipe_stolen {
                if let Some(index) = sts2_core::resolve_stolen_deck_index(deck, theft, &stolen) {
                    stolen.push(index);
                }
            }
        }
        deck.iter()
            .enumerate()
            .filter_map(|(i, c)| (!stolen.contains(&i)).then(|| describe(c)))
            .collect()
    }

    fn decision_phase(&self, actions: &[Candidate]) -> &'static str {
        let phase = self.game.phase();
        let rs = &self.game.run_state;
        if self.sphere.is_some() {
            "crystal_sphere"
        } else if self.chest().is_some() {
            "treasure"
        } else if !rs.pending_potion_swaps.is_empty() {
            "rewards"
        } else if rs.pending_claws_selection.is_some() {
            "card_select"
        } else if self.game.card_reward_bundles().is_some() {
            "bundle_select"
        } else if self.empty_rewards && !self.has_pending_interrupt() {
            "rewards"
        } else if actions.first().is_some_and(|a| {
            matches!(
                a,
                Candidate::Select(_)
                    | Candidate::Confirm(_)
                    | Candidate::Grant(_)
                    | Candidate::ConfirmGrant
                    | Candidate::DeckPick(_, _)
                    | Candidate::ConfirmDeck
                    | Candidate::CombatSelect(_)
                    | Candidate::ConfirmCombat
            )
        }) {
            "card_select"
        } else {
            match phase {
                Phase::MapChoice => "map",
                Phase::Combat => "combat",
                Phase::Event => "event",
                Phase::RunOver => "terminal",
                Phase::Rewards => "rewards",
                Phase::CardReward => "card_reward",
                Phase::Shop => "shop",
                Phase::RestSite => "rest_site",
                Phase::BossRelic => "event",
                Phase::Treasure => "treasure",
            }
        }
    }

    fn frame(&self) -> Value {
        let rs = &self.game.run_state;
        let actions = self.candidates();
        let (mut hp, mut max_hp, mut gold) = (rs.current_hp, rs.max_hp, rs.gold);
        let combat=self.game.combat.as_ref().filter(|_|self.game.phase()==Phase::Combat).map(|c|{
            hp=c.player.current_hp;
            max_hp=c.player.max_hp;
            gold=c.gold;
            let hand:Vec<_>=c.player.hand.iter().map(|&u|card(sts2_core::card_by_uid(&c.cards,u).expect("Card in hand"))).collect();
            let foes:Vec<_>=c.active_enemy_uids().iter().filter_map(|uid|c.creatures.iter().find(|e|e.id==uid.0)).map(|e|json!({"kind":crate::privileged::canonical_monster_class(e.monster_id.0),"hp":(!e.is_beaten_sentinel()).then_some(e.current_hp),"max_hp":(!e.is_beaten_sentinel()).then_some(e.max_hp),"block":e.block})).collect();
            let choices=c.pending_choice.as_ref().map(|p|p.options.iter().map(|o|json!({"id":format!("CARD.{}",card_model_entry(o.card_id)),"upgraded":o.upgraded})).collect::<Vec<_>>());
            json!({"selection":choices,"round":c.round,"energy":c.player.energy,"block":c.player.block,"stars":c.player.stars,
                "hand":hand,"enemies":foes,"draw_count":c.player.draw.len(),"discard_count":c.player.discard.len(),"exhaust_count":c.player.exhaust.len()})
        });
        let phase = self.game.phase();
        let phase_name = self.decision_phase(&actions);
        let mut frame = self.room_facts(&actions);
        frame["phase"] = json!(phase_name);
        frame["character"] = json!(self.character);
        frame["outcome"] = if phase == Phase::RunOver {
            json!({"victory":rs.player_won,"hp":hp,"max_hp":max_hp})
        } else {
            Value::Null
        };
        frame["hp"] = json!(hp);
        frame["max_hp"] = json!(max_hp);
        frame["gold"] = json!(gold);
        frame["floor"] = json!(if rs.act_index == 1 {rs.game_floor()} else {rs.act_floor});
        frame["total_floor"] = json!(rs.game_floor() - i32::from(rs.act_index > 1 && rs.act_floor == 0));
        frame["act"] = json!(rs.act_index);
        frame["deck"] = Value::Array(self.visible_deck(card));
        frame["relics"] = json!(rs.relics.iter().map(|v|format!("RELIC.{}",v.to_python_name())).collect::<Vec<_>>());
        frame["potions"] = json!(self.game.combat.as_ref().filter(|_|phase==Phase::Combat).map_or(rs.potions.as_slice(), |c|c.player.potions.as_slice()).iter().map(|v|format!("POTION.{}",v.python_name())).collect::<Vec<_>>());
        frame["combat"] = combat.unwrap_or_default();
        frame
    }

    fn room_facts(&self, actions: &[Candidate]) -> Value {
        let rs = &self.game.run_state;
        let phase = self.game.phase();
        let sphere = self.sphere.as_ref().map(|s| {
            let view = s.board.view(s.total);
            use sts2_content::events::crystal_sphere_digger::ItemClass;
            let mut items = [[None; GRID_SIZE as usize]; GRID_SIZE as usize];
            for ((x,y), item) in view.shown { items[x as usize][y as usize] = Some(item); }
            let mut cells = Vec::new();
            for x in 0..GRID_SIZE {
                for y in 0..GRID_SIZE {
                    let revealed = !s.board.is_hidden(x,y);
                    let mut cell = json!({"ref":format!("cell:{x}:{y}"),"entity_type":"board_cell","x":x,"y":y,"revealed":revealed,"known":revealed});
                    if revealed {
                        let name = match items[x as usize][y as usize] {
                            Some(ItemClass::Card) => "CrystalSphereCardReward",
                            Some(ItemClass::Relic) => "CrystalSphereRelic",
                            Some(ItemClass::Potion) => "CrystalSpherePotion",
                            Some(ItemClass::Curse) => "CrystalSphereCurse",
                            Some(ItemClass::Gold) => "CrystalSphereGold",
                            None => "empty",
                        };
                        cell["content_id"] = json!(name);
                    }
                    cells.push(cell);
                }
            }
            json!({"remaining":view.remaining,"total":view.total,"cells":cells})
        });
        let options = if phase == Phase::Event && rs.total_floor == 0 {
            rs.neow_offers.as_ref().map(|o| {
                [
                    o.positive_1.snake_case_id(),
                    o.positive_2.snake_case_id(),
                    o.cursed.snake_case_id(),
                ]
            })
        } else {
            None
        };
        let ancient = (phase == Phase::BossRelic)
            .then(|| {
                rs.generated_rooms
                    .get(usize::from(rs.act_index) - 1)?
                    .ancient
            })
            .flatten();
        let ancient_offers = ancient.map(|_| {
            self.game
                .boss_relic_options()
                .iter()
                .map(|r| format!("RELIC.{}", r.to_python_name()))
                .collect::<Vec<_>>()
        });
        let rest_options = (phase == Phase::RestSite).then(|| {
            rs.rest_site_options()
                .iter()
                .map(|o| o.option_id())
                .collect::<Vec<_>>()
        });
        let rewards = if let Some(&swap_kind) = rs.pending_potion_swaps.first() {
            Some(vec![json!({
                "index": 0,
                "content": {"potion": format!("POTION.{}", swap_kind.python_name())}
            })])
        } else {
            self.game.reward_screen().map(|r|r.iter().map(|v|{
            let content=match &v.reward {
                ScreenReward::Gold(gold)=>json!({"gold":gold}),
                ScreenReward::Potion(p)=>json!({"potion":format!("POTION.{}",p.python_name())}),
                ScreenReward::Card(cards)=>json!({"cards":cards.options.iter().enumerate().map(|(i,id)|json!({"id":format!("CARD.{}",card_model_entry(*id)), "upgraded":cards.upgraded.get(i).copied().unwrap_or(false)})).collect::<Vec<_>>()}),
                ScreenReward::SpecialCard(c)=>json!({"special_card":cards_public::instance(c, self.game.game_version)}),
                ScreenReward::Relic{relic,..}|ScreenReward::ChestRelic(relic)=>json!({"relic":format!("RELIC.{}",relic.to_python_name())}),
                ScreenReward::CardRemoval(count)=>json!({"remove_cards":count}),
            };
            json!({"index":v.index,"content":content})
            }).collect::<Vec<_>>())
        };
        let mut facts = json!({"sphere":sphere, "event":ancient.map(|a|format!("{a:?}")).or_else(|| rs.current_event.as_ref().map(|x|format!("{x:?}"))),
            "ancient_offers":ancient_offers,"rest_options":rest_options,"neow":options,"rewards":rewards});
        facts["legal"] = Value::Array(actions.iter().enumerate().map(|(i,&a)|self.public_action(i,a)).collect());
        facts
    }
}

pub fn init_registries() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        sts2_core::monster_ai::set_public_intents(memory_public::intents);
        sts2_content::cards::dispatch::install_default_registry();
        sts2_content::relics::dispatch::ensure_installed();
        sts2_content::potions::dispatch::ensure_installed();
    });
}

pub fn handle(
    current: &mut Option<Campaign>,
    slots: &mut std::collections::HashMap<u64, Campaign>,
    req: &Value,
) -> Result<Value, String> {
    if let Some(game) = current.as_ref() {
        game.cost_lists.activate();
    }
    let cmd = req["cmd"].as_str().ok_or("Missing command")?;
    if cmd == "info" {
        return Ok(json!({"game":GAME, "ascension":10, "rules":RULES,
                         "ruleset":env!("SPIRE_RULESET_SHA256"), "save_format":2}));
    }
    if matches!(
        cmd,
        "checkpoint" | "restore_checkpoint" | "release_checkpoint"
    ) {
        let slot = req["slot"]
            .as_u64()
            .ok_or("Expected a nonnegative checkpoint slot")?;
        if cmd == "checkpoint" {
            slots.insert(slot, current.as_ref().ok_or("No active campaign")?.clone());
            return Ok(json!({"slot":slot}));
        }
        if cmd == "release_checkpoint" {
            slots.remove(&slot).ok_or("Unknown checkpoint slot")?;
            return Ok(json!({"slot":slot}));
        }
        let checkpoint = slots.get(&slot).ok_or("Unknown checkpoint slot")?;
        checkpoint.cost_lists.activate();
        let mut restored = checkpoint.clone();
        if let Some(value) = req.get("seed") {
            let seed = value.as_u64().ok_or("Expected an unsigned 64-bit seed")?;
            streams::reseed(&mut restored.game, seed);
            restored.reseeds.push((restored.history.len(), seed));
        }
        let frame = restored.observation(req)?;
        *current = Some(restored);
        return Ok(frame);
    }
    let continuation = matches!(cmd, "resume_map" | "resume_fight" | "value_map");
    if cmd == "reset" || cmd == "restore" || continuation {
        let source = if continuation {
            values::standalone(&req["save"])?
        } else if cmd == "restore" {
            &req["save"]
        } else {
            req
        };
        let ascension = source["ascension"]
            .as_u64()
            .filter(|&a| a <= 10)
            .ok_or("Unsupported game or ascension")? as u8;
        if source["game"] != GAME {
            return Err("Unsupported game or ascension".into());
        }
        let mut game = Campaign::reset(
            source["character"].as_str().ok_or("Missing character")?,
            source["seed"].as_str().ok_or("Missing seed")?,
            ascension,
        )?;
        game.value.enabled =
            req["value_boundaries"].as_bool().unwrap_or(false) || cmd == "value_map";
        if cmd == "restore" || continuation {
            let format = source["format"].as_u64().ok_or("Missing save format")?;
            if !matches!(format, 1 | 2 | 3 | 4)
                || source["rules"] != RULES
                || (format >= 2 && source["ruleset"] != env!("SPIRE_RULESET_SHA256"))
            {
                return Err("Incompatible campaign save or ruleset".into());
            }
            let actions = source["actions"].as_array().ok_or("Missing actions")?;
            let reseeds: Vec<(usize, u64)> = if format >= 2 {
                serde_json::from_value(source["reseeds"].clone())
                    .map_err(|_| "Invalid saved reseeds")?
            } else {
                Vec::new()
            };
            if reseeds.windows(2).any(|pair| pair[0].0 > pair[1].0)
                || reseeds
                    .last()
                    .is_some_and(|(index, _)| *index > actions.len())
            {
                return Err("Saved reseed is outside its action sequence".into());
            }
            let room_seeds: Vec<(usize, u64)> = if format >= 3 && !source["room_reseeds"].is_null()
            {
                serde_json::from_value(source["room_reseeds"].clone())
                    .map_err(|_| "Invalid practice seeds")?
            } else {
                Vec::new()
            };
            if room_seeds.windows(2).any(|p| p[0].0 >= p[1].0)
                || room_seeds.last().is_some_and(|e| e.0 >= actions.len())
            {
                return Err("Saved practice seed is outside the actions".into());
            }
            let loads: Vec<usize> = if format == 4 {
                serde_json::from_value(source["map_loads"].clone())
                    .map_err(|_| "Invalid map load sequence")?
            } else {
                Vec::new()
            };
            if loads.windows(2).any(|w| w[0] >= w[1])
                || loads.last().is_some_and(|&i| i > actions.len())
            {
                return Err("Saved map load is outside its action sequence".into());
            }
            let mut map_loads = loads.into_iter().peekable();
            let mut room = room_seeds.iter().peekable();
            let mut events = reseeds.iter().peekable();
            for index in 0..=actions.len() {
                if map_loads.next_if_eq(&index).is_some() {
                    values::install_map(&mut game);
                }
                while let Some(&&(_, seed)) = events.peek().filter(|e| e.0 == index) {
                    streams::reseed(&mut game.game, seed);
                    game.reseeds.push((index, seed));
                    events.next();
                }
                if let Some(&&(_, seed)) = room.peek().filter(|e| e.0 == index) {
                    game.game.practice_reseed = Some((seed, streams::refill));
                    game.value.room_seeds.push((index, seed));
                    room.next();
                }
                if let Some(step) = actions.get(index) {
                    game.advance(
                        serde_json::from_value(step.clone())
                            .map_err(|_| "Invalid saved candidate")?,
                    )?;
                }
            }

            if continuation {
                values::resume(&mut game, cmd, req)?;
            }
        }
        let frame = game.observation(req)?;
        *current = Some(game);
        return Ok(frame);
    }
    let game = current.as_mut().ok_or("No active campaign")?;
    match cmd {
        "observe" => game.observation(req),
        "public_memory" => Ok(memory_public::snapshot(&game.game)),
        "phase_inputs" => Ok(phase_inputs::for_game(game)),
        "action_inputs" => Ok(action_inputs::for_game(game)),
        "combat_pile_instances" => Ok(cards_public::combat_piles(&game.game)),
        "deck_instances" => Ok(json!(
            game.visible_deck(|c| cards_public::instance(c, game.game.game_version))
        )),
        "audit_privileged" => Ok(match privileged::rows(&game.game)? {
            Some(rows) => json!({"privileged":rows}),
            None => json!({}),
        }),
        "public_actors" => Ok(actors_public::rows(&game.game, &game.character)),
        "persistent_player" => Ok(values::player(&game.game.run_state)),
        "map_checkpoint" => values::checkpoint(game),
        "enable_value_boundaries" => {
            game.value.enabled = true;
            game.value.entry = None;
            Ok(json!({"type":"ok"}))
        }
        "fight_value_boundary" => {
            values::finish(game, req["died"].as_bool().ok_or("Expected died")?)
        }
        "fight_value_boundary_frames" => values::finish_frames(
            game,
            req["died"].as_bool().ok_or("Expected died")?,
            req["need_context_save"].as_bool().unwrap_or(false),
        ),
        "public_map" => Ok(map_public::snapshot(&game.game)),
        "milestones" => Ok(json!(milestones::events(&game.game)?)),
        "audit_items" => Ok(items_public::inventory(&game.game)),
        "audit_rng" => Ok(streams::audit(&mut game.game)),
        "reseed" => {
            let seed = req["seed"]
                .as_u64()
                .ok_or("Expected an unsigned 64-bit seed")?;
            let reply = streams::reseed(&mut game.game, seed);
            game.reseeds.push((game.history.len(), seed));
            Ok(reply)
        }
        "save" => Ok(values::action_save(
            game,
            game.history.len(),
            game.reseeds.len(),
        )),
        "step" => {
            let index = if let Some(i) = req["index"].as_u64() {
                usize::try_from(i).map_err(|_| "Invalid index")?
            } else {
                game.candidates()
                    .into_iter()
                    .enumerate()
                    .position(|(i, a)| game.public_action(i, a) == req["action"])
                    .ok_or("Illegal campaign action")?
            };
            game.advance(index)?;
            game.observation(req)
        }
        _ => Err("Unknown command".into()),
    }
}

#[cfg(test)]
mod meat_lifecycle_test;

#[cfg(test)]
mod confirm_grant_test {
    use super::*;
    use sts2_core::cards::{Card, CardId};
    use sts2_core::runstate::PendingCardGrant;
    use sts2_core::CardUid;

    fn mk_card(uid: u32, id: CardId) -> Card {
        Card {
            uid: CardUid(std::num::NonZeroU32::new(uid).unwrap()),
            card_id: id,
            ..Card::pod_defaults()
        }
    }

    #[test]
    fn confirm_grant_closes_optional_partial_and_empty_selections() {
        let mut c = Campaign::reset("CHARACTER.IRONCLAD", "confirm-grant-test", 9).expect("campaign");
        let deck_before = c.game.run_state.master_deck.len();
        c.game.run_state.pending_card_grants.push(PendingCardGrant {
            options: vec![
                mk_card(9001, CardId::StrikeIronclad),
                mk_card(9002, CardId::DefendIronclad),
                mk_card(9003, CardId::Bash),
            ],
            pick: 3,
            min_pick: 0,
        });
        // Pick 1 of 3 then confirm -> should add 1 card and close the optional grant.
        let pick_idx = c
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::Grant(1)))
            .expect("grant option 1");
        c.advance(pick_idx).expect("pick 1");
        let confirm_idx = c
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::ConfirmGrant))
            .expect("confirm grant");
        c.advance(confirm_idx).expect("confirm partial");
        assert!(c.game.run_state.pending_card_grants.is_empty());
        assert_eq!(c.game.run_state.master_deck.len(), deck_before + 1);

        // Push two optional grants; confirming 0 picks closes only the first grant.
        for base in [9100u32, 9200u32] {
            c.game.run_state.pending_card_grants.push(PendingCardGrant {
                options: vec![mk_card(base, CardId::Bash), mk_card(base + 1, CardId::Bash)],
                pick: 2,
                min_pick: 0,
            });
        }
        let confirm0 = c
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::ConfirmGrant))
            .expect("confirm empty");
        c.advance(confirm0).expect("confirm 0 picks");
        assert_eq!(c.game.run_state.pending_card_grants.len(), 1);
        assert_eq!(c.game.run_state.master_deck.len(), deck_before + 1);
    }

    #[test]
    fn value_map_clears_transient_overlays_and_pending_choices() {
        use sts2_core::runstate::ScreenReward;
        use sts2_core::{EventId, PotionKind, RelicId};

        let mut base =
            Campaign::reset("CHARACTER.NECROBINDER", "48DC6943D81B3A70", 9).expect("campaign");
        base.value.enabled = true;
        // Advance past Neow so the act 1 map is active.
        while base.game.phase() != Phase::MapChoice {
            base.advance(0).expect("advance to map");
        }

        let cases: Vec<(&str, Box<dyn Fn(&mut Campaign)>)> = vec![
            (
                "pending_deck_upgrades",
                Box::new(|c| {
                    c.game.run_state.pending_deck_upgrades = 1;
                    c.game.run_state.current_event = Some(EventId::BattlewornDummy);
                }),
            ),
            (
                "pending_card_grants",
                Box::new(|c| {
                    c.game.run_state.pending_card_grants.push(PendingCardGrant {
                        options: vec![mk_card(9301, CardId::StrikeIronclad)],
                        pick: 1,
                        min_pick: 0,
                    });
                }),
            ),
            (
                "chest_relic_reward_screen",
                Box::new(|c| {
                    c.game
                        .debug_open_reward_screen(vec![ScreenReward::ChestRelic(RelicId::Anchor)]);
                }),
            ),
            (
                "pending_potion_swaps",
                Box::new(|c| {
                    c.game.debug_queue_potion_swap(PotionKind::FirePotion);
                }),
            ),
        ];

        for (label, mutate) in cases {
            let mut c = base.clone();
            c.value.entry = Some((c.history.len(), Box::new(c.game.run_state.clone())));
            c.game.run_state.current_hp -= 1;
            mutate(&mut c);
            let res = values::finish_frames(&mut c, false, false).expect("finish_frames");
            for key in ["before_packet", "after_packet"] {
                let pkt = &res[key];
                assert_eq!(
                    pkt["core"]["phase"].as_str(),
                    Some("map"),
                    "{label} ({key}): expected phase=map, got {}",
                    pkt["core"]["phase"]
                );
                assert!(
                    pkt["core"]["rewards"].is_null(),
                    "{label} ({key}): expected null rewards on value_map"
                );
                assert!(
                    pkt["core"]["event"].is_null(),
                    "{label} ({key}): expected null event on value_map"
                );
                let legal = pkt["core"]["legal"].as_array().expect("legal array");
                assert!(
                    !legal.is_empty(),
                    "{label} ({key}): expected non-empty map legal moves"
                );
                for act in legal {
                    assert!(
                        act.get("move").is_some(),
                        "{label} ({key}): unexpected non-map action on value_map: {act}"
                    );
                }
            }
        }
    }

    #[test]
    fn potion_discard_open_out_of_combat_and_in_combat_with_physical_slots() {
        use sts2_core::{PotionKind, RelicId};

        let mut c = Campaign::reset("CHARACTER.IRONCLAD", "potion-discard-test", 0).expect("campaign");
        while c.game.phase() != Phase::MapChoice {
            c.advance(0).expect("advance to map");
        }
        c.game.run_state.potions = vec![PotionKind::FirePotion, PotionKind::BlockPotion];
        c.game.run_state.potion_slot_indices = vec![0, 2];
        let frame = c.frame();
        let legal = frame["legal"].as_array().expect("legal");
        assert!(legal.contains(&json!({"discard_potion": 0})), "missing slot 0 discard on map: {legal:?}");
        assert!(legal.contains(&json!({"discard_potion": 2})), "missing slot 2 discard on map: {legal:?}");

        c.game.debug_queue_potion_swap(PotionKind::SpeedPotion);
        let swap_frame = c.frame();
        assert_eq!(swap_frame["phase"].as_str(), Some("rewards"));
        assert_eq!(
            swap_frame["rewards"][0]["content"]["potion"].as_str(),
            Some("POTION.SPEED_POTION")
        );
        let swap_legal = swap_frame["legal"].as_array().expect("swap legal");
        assert!(swap_legal.contains(&json!({"swap_potion": null})));
        assert!(swap_legal.contains(&json!({"swap_potion": 0})));
        assert!(swap_legal.contains(&json!({"swap_potion": 2})));

        let decline_idx = swap_legal
            .iter()
            .position(|a| *a == json!({"swap_potion": null}))
            .expect("decline swap");
        c.advance(decline_idx).expect("decline swap");
        assert!(c.game.run_state.pending_potion_swaps.is_empty());

        let move_idx = c
            .frame()["legal"]
            .as_array()
            .unwrap()
            .iter()
            .position(|a| a.get("move").is_some())
            .expect("map move");
        c.advance(move_idx).expect("enter room");
        if c.game.phase() == Phase::Combat {
            let combat_legal = c.frame()["legal"].as_array().unwrap().clone();
            assert!(
                combat_legal.contains(&json!({"discard_potion": 2})),
                "combat discard must remap physical slot 2: {combat_legal:?}"
            );
        }

        c.game.run_state.relics.push(RelicId::BurningBlood);
        c.game.run_state.melted_relics.insert(RelicId::BurningBlood);
        let items = items_public::inventory(&c.game);
        let bb = items["relics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"].as_str() == Some("RELIC.BURNING_BLOOD"))
            .expect("burning blood");
        assert_eq!(bb["melted"].as_bool(), Some(true));
        let vp = values::player(&c.game.run_state);
        let vbb = vp["relics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"].as_str() == Some("RELIC.BURNING_BLOOD"))
            .expect("value burning blood");
        assert_eq!(vbb["melted"].as_bool(), Some(true));
    }

    #[test]
    fn pending_claws_selection_reports_card_select_and_deck_choices() {
        use sts2_core::runstate::PendingClawsSelection;

        let mut c = Campaign::reset("CHARACTER.IRONCLAD", "claws-test", 0).expect("campaign");
        while c.game.phase() != Phase::MapChoice {
            c.advance(0).expect("advance to map");
        }
        let maul = mk_card(9500, CardId::StrikeIronclad);
        c.game.run_state.pending_claws_selection = Some(PendingClawsSelection {
            candidates: vec![(0, maul.clone()), (1, maul)],
            selected: vec![0],
            max_count: 2,
        });
        let frame = c.frame();
        assert_eq!(frame["phase"].as_str(), Some("card_select"));
        let actions = action_inputs::for_game(&c);
        let sel = &actions["selection"];
        assert_eq!(sel["method"].as_str(), Some("FromDeckForTransformation"));
        assert_eq!(sel["minimum"].as_u64(), Some(0));
        assert_eq!(sel["maximum"].as_u64(), Some(2));
        assert_eq!(sel["picked"], json!([0]));
        assert_eq!(sel["deck_options"], json!([0, 1]));
    }
}
