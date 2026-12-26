mod action_inputs;
pub(crate) mod actors_public;
pub mod cards_public;
mod critic;
pub mod items_public;
mod memory_public;
mod phase_inputs;
pub(crate) mod privileged;
mod section_cache;
pub mod training;

use serde_json::{json, Value};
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

pub(super) fn floor(rs: &sts2_core::runstate::RunState) -> i32 {
    if rs.act_index == 1 {
        rs.game_floor()
    } else {
        rs.act_floor
    }
}

/// Use the same public IDs as live rows. Upstream keeps version extensions
/// separate from frozen registries used by its own trained models.
pub fn training_model_ids() -> Vec<String> {
    use sts2_core::{
        card_afflictions::CardAfflictionKind,
        cards::{CardId, EnchantmentId},
        EventId, MonsterKind, PotionKind, PowerKind, RelicId,
    };

    let version = GameVersion::V0_115_0;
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

#[derive(Clone)]
pub struct Campaign {
    pub cost_lists: sts2_core::energy_cost::ModifierArena,
    pub game: RunManager,
    pub character: String,
    section_cache: std::cell::RefCell<section_cache::SectionCache>,
    cached_candidates: std::cell::RefCell<Option<Vec<Candidate>>>,
    selected: Option<RunAction>,
    empty_rewards: bool,
    combat_rewards: bool,
    grant_selected: Vec<usize>,
    deck_selected: Vec<usize>,
    combat_selected: Vec<u8>,
    shop_removal: bool,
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
        let version = GameVersion::V0_115_0;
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
        game.run_state.card_reward_reroll = true;
        game.run_state.reward_screen = true;
        initialize_run_setup(&mut game);
        Ok(Self {
            cost_lists,
            game,
            character: character.into(),
            section_cache: Default::default(),
            cached_candidates: Default::default(),
            selected: None,
            empty_rewards: false,
            combat_rewards: false,
            grant_selected: Vec::new(),
            deck_selected: Vec::new(),
            combat_selected: Vec::new(),
            shop_removal: false,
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
        let computed = self.compute_candidates();
        *self.cached_candidates.borrow_mut() = Some(computed.clone());
        computed
    }

    fn compute_candidates(&self) -> Vec<Candidate> {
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
            let count = self.pending_deck_count(first);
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
                        if self.game.run_state.card_reward_reroll
                            && self
                                .game
                                .run_state
                                .owns_active_relic(sts2_core::RelicId::Driftwood)
                            && !reward.options.is_empty()
                            && reward.reroll.is_some()
                        {
                            result.push(Candidate::RerollReward { group: idx });
                        }
                        if self
                            .game
                            .run_state
                            .owns_active_relic(sts2_core::RelicId::PaelsWing)
                            && !reward.options.is_empty()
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
            RunAction::TransformDeckCard { .. } => self.game.transform_pick_deck_indices(),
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
    fn pending_deck_count(&self, first: RunAction) -> usize {
        let rs = &self.game.run_state;
        match first {
            RunAction::RemoveDeckCard { .. } => rs.pending_deck_removals as usize,
            RunAction::TransformDeckCard { .. } if rs.pending_claws_selection.is_none() => {
                let first = &rs.pending_deck_transforms[0];
                rs.pending_deck_transforms
                    .iter()
                    .take_while(|next| first.same_select(next))
                    .count()
            }
            RunAction::UpgradeDeckCard { .. } => rs.pending_deck_upgrades as usize,
            RunAction::EnchantDeckCard { .. } => rs
                .pending_deck_enchants
                .iter()
                .take_while(|e| Some(*e) == rs.pending_deck_enchants.first())
                .count(),
            _ => 0,
        }
    }
    fn resolve_deck_confirmation_order(
        &self,
        mut choices: Vec<usize>,
        offers: &[usize],
        optional: bool,
        required: usize,
    ) -> Vec<usize> {
        // The native selector can finish immediately when the whole offer is required.
        // Preserve any already-selected prefix order and only append remaining offers.
        if !optional && choices.len() < offers.len() && offers.len() == required {
            for &deck_idx in offers {
                if !choices.contains(&deck_idx) {
                    choices.push(deck_idx);
                }
            }
        }
        choices
    }
    fn confirm_deck(&mut self) -> Result<(), String> {
        let kind = *self
            .game
            .get_available_actions()
            .first()
            .ok_or("Deck selection closed")?;
        let selected = std::mem::take(&mut self.deck_selected);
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
        let partial_choice = optional && selected.len() < batch_size;
        let required = self.pending_deck_count(kind).min(offers.len());
        let mut remaining =
            self.resolve_deck_confirmation_order(selected, &offers, optional, required);
        while !remaining.is_empty() {
            let current = remaining.remove(0);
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
            let picked_before = self.game.run_state.deck_select_picked.len();
            self.apply_rule(cmd)?;
            let immediate_removal = matches!(
                kind,
                RunAction::RemoveDeckCard { .. } | RunAction::TransformDeckCard { .. }
            ) && self.game.run_state.deck_select_picked.len() == picked_before;
            if immediate_removal {
                for pending in &mut remaining {
                    if *pending > current {
                        *pending -= 1;
                    }
                }
            }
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
        let candidates = self
            .cached_candidates
            .get_mut()
            .take()
            .unwrap_or_else(|| self.compute_candidates());
        let a = *candidates
            .get(index)
            .ok_or("Candidate index out of range")?;
        self.game.emitted_milestones.clear();
        let previous = self.game.phase();
        let map_move = if let Candidate::Raw(RunAction::Move { col }) = a {
            let run = &self.game.run_state;
            Some((run.act_index, run.visited_map_coords.len(), col))
        } else {
            None
        };
        match a {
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
            Candidate::RerollReward { group } => {
                self.apply_rule(RunAction::TakeReward { idx: group })?;
                self.apply_rule(RunAction::RerollCardReward)?;
            }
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
        let mut progress = training::StepProgress::default();
        if let Some((act, visited, col)) = map_move {
            let run = &self.game.run_state;
            let arrival = run.visited_map_coords.get(visited);
            // The explicit Move onto an Ancient in acts 2 and 3 goes straight
            // to BossRelic. It never appends the row-zero point to the grid log.
            if act == run.act_index
                && (arrival.is_some_and(|p| p.col == col)
                    || self.game.phase() == Phase::BossRelic)
            {
                progress.travel_act = Some(act);
            }
        }
        for m in &self.game.emitted_milestones {
            match *m {
                RunMilestone::Begin { .. } => {
                    progress.battles += 1;
                    self.game.run_state.reloaded_pollinous = false;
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
                .transform_pick_deck_indices()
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
        if self.chest().is_some() {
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

    fn room_facts(&self, actions: &[Candidate]) -> Value {
        let rs = &self.game.run_state;
        let phase = self.game.phase();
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
        let mut facts = json!({"event":ancient.map(|a|format!("{a:?}")).or_else(|| rs.current_event.as_ref().map(|x|format!("{x:?}"))),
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
    fn potion_discard_open_out_of_combat_and_in_combat_with_physical_slots() {
        use sts2_core::{PotionKind, RelicId};

        let mut c = Campaign::reset("CHARACTER.IRONCLAD", "potion-discard-test", 0).expect("campaign");
        while c.game.phase() != Phase::MapChoice {
            c.advance(0).expect("advance to map");
        }
        c.game.run_state.potions = vec![PotionKind::FirePotion, PotionKind::BlockPotion];
        c.game.run_state.potion_slot_indices = vec![0, 2];
        let actions = c.compute_candidates();
        let legal: Vec<_> = actions.iter().enumerate().map(|(i, &a)| c.public_action(i, a)).collect();
        assert!(legal.contains(&json!({"discard_potion": 0})), "missing slot 0 discard on map: {legal:?}");
        assert!(legal.contains(&json!({"discard_potion": 2})), "missing slot 2 discard on map: {legal:?}");

        c.game.debug_queue_potion_swap(PotionKind::SpeedPotion);
        *c.cached_candidates.borrow_mut() = None;
        let dec = c.training_decision(c.game.run_state.master_deck.len()).expect("swap decision");
        assert_eq!(dec.phase, "rewards");
        assert_eq!(
            dec.room_facts["rewards"][0]["content"]["potion"].as_str(),
            Some("POTION.SPEED_POTION")
        );
        let swap_legal = dec.room_facts["legal"].as_array().expect("swap legal");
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
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::Raw(RunAction::Move { .. })))
            .expect("map move");
        c.advance(move_idx).expect("enter room");
        if c.game.phase() == Phase::Combat {
            let combat_actions = c.candidates();
            let combat_legal: Vec<_> = combat_actions
                .iter()
                .enumerate()
                .map(|(i, &a)| c.public_action(i, a))
                .collect();
            assert!(
                combat_legal.contains(&json!({"discard_potion": 2})),
                "combat discard must remap physical slot 2: {combat_legal:?}"
            );
        }

        c.game.run_state.relics.push(RelicId::BurningBlood);
        c.game.run_state.melted_relics.insert(RelicId::BurningBlood);
        let items = items_public::facts(&c.game);
        let bb = items
            .relics()
            .find(|r| r.content_id() == "RELIC.BURNING_BLOOD")
            .expect("burning blood");
        assert!(bb.melted);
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
        let dec = c.training_decision(c.game.run_state.master_deck.len()).expect("decision");
        assert_eq!(dec.phase, "card_select");
        let sel = dec.bindings.selection.as_ref().expect("selection");
        assert_eq!(sel["method"].as_str(), Some("FromDeckForTransformation"));
        assert_eq!(sel["minimum"].as_u64(), Some(0));
        assert_eq!(sel["maximum"].as_u64(), Some(2));
        assert_eq!(sel["picked"], json!([0]));
        assert_eq!(sel["deck_options"], json!([0, 1]));
    }

    #[test]
    fn campaign_reset_enables_crystal_sphere_digger_without_screen() {
        let c = Campaign::reset("CHARACTER.IRONCLAD", "digger-flag-test", 0).expect("campaign");
        assert!(c.game.run_state.crystal_sphere_digger);
        assert!(!c.game.run_state.crystal_sphere_screen);
        assert!(c.game.run_state.card_reward_reroll);
    }

    #[test]
    fn campaign_driftwood_reroll_executes_without_invalid_for_phase() {
        use sts2_core::runstate::{CardRerollRecipe, CardReward, RoomType, ScreenReward};
        use sts2_core::RelicId;

        init_registries();
        let mut c =
            Campaign::reset("CHARACTER.IRONCLAD", "driftwood-reroll-test", 0).expect("campaign");
        c.game.run_state.relics.push(RelicId::Driftwood);
        let mut reward = CardReward::from_options(vec![
            CardId::StrikeIronclad,
            CardId::DefendIronclad,
            CardId::Bash,
        ]);
        reward.reroll = Some(CardRerollRecipe::ForRoom(RoomType::Monster));
        c.game.debug_open_reward_screen(vec![ScreenReward::Card(reward)]);
        *c.cached_candidates.borrow_mut() = None;

        let reroll_idx = c
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::RerollReward { .. }))
            .expect("Driftwood reward screen should expose Candidate::RerollReward");
        c.advance(reroll_idx)
            .expect("RerollReward must advance cleanly without InvalidForPhase");
        assert!(!c.game.card_reward_options().is_empty());
    }

    #[test]
    fn campaign_deferred_multi_transform_with_gap_confirms_without_losing_indices() {
        use sts2_core::runstate::PendingDeckTransform;

        init_registries();
        for pick_order in [[0usize, 2usize], [3usize, 0usize]] {
            let mut c =
                Campaign::reset("CHARACTER.IRONCLAD", "multi-transform-gap", 0).expect("campaign");
            while c.game.phase() != Phase::MapChoice {
                c.advance(0).expect("advance to map");
            }
            // Deck layout with an ineligible non-Basic card at index 1 creating a gap:
            // eligible basic indices = [0, 2, 3].
            c.game.run_state.master_deck = vec![
                mk_card(9601, CardId::StrikeIronclad),
                mk_card(9602, CardId::Anger),
                mk_card(9603, CardId::DefendIronclad),
                mk_card(9604, CardId::Bash),
            ];
            let entry = PendingDeckTransform {
                basic_only: true,
                fixed_target: Some(mk_card(9699, CardId::PommelStrike)),
                event_stream_roll: None,
                post_hp_loss: 0,
                upgrade: false,
            };
            c.game.run_state.pending_deck_transforms = vec![entry.clone(), entry];
            *c.cached_candidates.borrow_mut() = None;

            for target_deck_idx in pick_order {
                let idx = c
                    .candidates()
                    .iter()
                    .position(|a| matches!(a, Candidate::DeckPick(_, d) if *d == target_deck_idx))
                    .expect("expected DeckPick candidate");
                c.advance(idx).expect("pick deck card");
            }
            let confirm_idx = c
                .candidates()
                .iter()
                .position(|a| matches!(a, Candidate::ConfirmDeck))
                .expect("expected ConfirmDeck");
            c.advance(confirm_idx)
                .expect("deferred pick-2 transform with gap must confirm cleanly");
            assert!(c.game.run_state.pending_deck_transforms.is_empty());
            assert!(c.game.run_state.deck_select_picked.is_empty());
            let transformed_count = c
                .game
                .run_state
                .master_deck
                .iter()
                .filter(|card| card.card_id == CardId::PommelStrike)
                .count();
            assert_eq!(transformed_count, 2);
        }
    }

    #[test]
    fn early_confirm_when_all_required_preserves_selected_prefix_order_for_cook_and_unordered_sets()
    {
        init_registries();

        // 1. Ordered selection (COOK 2-of-2 deck removal): selecting [1] then confirming must
        // preserve prefix [1] and only append unselected [0] -> submission order [1, 0].
        let mut c = Campaign::reset("CHARACTER.IRONCLAD", "cook-early-confirm", 0).expect("campaign");
        while c.game.phase() != Phase::MapChoice {
            c.advance(0).expect("advance to map");
        }
        c.game.run_state.master_deck = vec![
            mk_card(9701, CardId::StrikeIronclad),
            mk_card(9702, CardId::DefendIronclad),
        ];
        c.game.run_state.pending_deck_removals = 2;
        c.game.run_state.cook_select_open = true;
        c.game.run_state.pending_post_removal_max_hp_gain = 5;
        let max_hp_before = c.game.run_state.max_hp;
        *c.cached_candidates.borrow_mut() = None;

        // Pick index 1 first
        let pick_one = c
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::DeckPick(_, 1)))
            .expect("expected DeckPick for deck index 1");
        c.advance(pick_one).expect("pick index 1");
        assert_eq!(c.deck_selected, vec![1]);

        // Verify resolved confirmation order preserves prefix [1] and appends [0] -> [1, 0]
        let offers = c.deck_indices(RunAction::RemoveDeckCard { idx: 0 });
        assert_eq!(offers, vec![0, 1]);
        let required = c.pending_deck_count(RunAction::RemoveDeckCard { idx: 0 }).min(offers.len());
        assert_eq!(
            c.resolve_deck_confirmation_order(c.deck_selected.clone(), &offers, false, required),
            vec![1, 0]
        );
        // Empty prefix still resolves to [0, 1]
        assert_eq!(
            c.resolve_deck_confirmation_order(Vec::new(), &offers, false, required),
            vec![0, 1]
        );

        // Confirm early with [1] selected -> completes COOK removal cleanly and clears cache
        let confirm_idx = c
            .candidates()
            .iter()
            .position(|a| matches!(a, Candidate::ConfirmDeck))
            .expect("expected early ConfirmDeck when offers == required");
        c.advance(confirm_idx).expect("confirm COOK early");
        assert!(c.cached_candidates.borrow().is_none());
        assert_eq!(c.game.run_state.pending_deck_removals, 0);
        assert!(c.game.run_state.master_deck.is_empty());
        assert_eq!(c.game.run_state.max_hp, max_hp_before + 5);

        // 2. Unordered selection set (2-of-2 deck upgrade): picking [0, 1], [1, 0], or [1]+confirm
        // yields the exact same upgraded deck set regardless of pick order.
        let mut upgraded_decks = Vec::new();
        for picks in [vec![0usize, 1], vec![1usize, 0], vec![1usize]] {
            let mut u =
                Campaign::reset("CHARACTER.IRONCLAD", "unordered-upgrade-set", 0).expect("campaign");
            while u.game.phase() != Phase::MapChoice {
                u.advance(0).expect("advance to map");
            }
            u.game.run_state.master_deck = vec![
                mk_card(9801, CardId::StrikeIronclad),
                mk_card(9802, CardId::DefendIronclad),
            ];
            u.game.run_state.pending_deck_upgrades = 2;
            u.game.run_state.deck_pick_manual_confirm = true;
            *u.cached_candidates.borrow_mut() = None;
            for target in picks {
                let idx = u
                    .candidates()
                    .iter()
                    .position(|a| matches!(a, Candidate::DeckPick(_, d) if *d == target))
                    .expect("expected upgrade DeckPick");
                u.advance(idx).expect("pick upgrade card");
            }
            let confirm = u
                .candidates()
                .iter()
                .position(|a| matches!(a, Candidate::ConfirmDeck))
                .expect("expected ConfirmDeck");
            u.advance(confirm).expect("confirm upgrades");
            assert_eq!(u.game.run_state.pending_deck_upgrades, 0);
            let state: Vec<(CardId, bool)> = u
                .game
                .run_state
                .master_deck
                .iter()
                .map(|card| (card.card_id, card.upgraded))
                .collect();
            upgraded_decks.push(state);
        }
        assert_eq!(upgraded_decks[0], upgraded_decks[1]);
        assert_eq!(upgraded_decks[0], upgraded_decks[2]);
        assert!(upgraded_decks[0].iter().all(|(_, up)| *up));
    }
}
