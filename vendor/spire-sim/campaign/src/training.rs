//! Build every observed section after resolving one decision in the same state.
use crate::{
    action_inputs, actors_public, cards_public, items_public, map_public, milestones, privileged,
    Campaign,
};
use serde_json::{json, Value};

pub use crate::action_inputs::{Bindings, HandBinding};

impl Campaign {
    pub(super) fn observation(&self, request: &Value) -> Result<Value, String> {
        let frame = self.frame();
        if request.get("observation").is_none() {
            return Ok(frame);
        }
        if request["observation"] != "training" {
            return Err("Unknown observation format".into());
        }
        let notices = milestones::events(&self.game)?;
        let mut packet = json!({});
        packet["core"] = frame;
        packet["events"] = Value::Array(notices);
        if self.game.phase() == sts2_core::Phase::RunOver {
            return Ok(packet);
        }
        let version = self.game.game_version;
        packet["actors"] = actors_public::rows(&self.game, &self.character);

        packet["piles"] = cards_public::combat_piles(&self.game);
        packet["memory"] = crate::memory_public::snapshot(&self.game);
        packet["room"] = crate::phase_inputs::for_game(self);
        packet["actions"] = action_inputs::for_game(self);

        packet["items"] = items_public::inventory(&self.game);
        let deck = || json!(self.visible_deck(|c| cards_public::instance(c, version)));
        let with_critic = request["privileged"].as_bool().unwrap_or(false);
        if let Some(known) = request.get("known_sections") {
            let mut cache = self.section_cache.borrow_mut();
            let deck_id = cache.deck(&self.game);
            let map_id = cache.map(&self.game.run_state);
            if known["deck"].as_u64() != Some(deck_id) {
                packet["deck"] = deck();
            }
            if known["map"].as_u64() != Some(map_id) {
                packet["map"] = map_public::snapshot(&self.game);
            }
            packet["versions"] = json!({"deck":deck_id,"map":map_id});
            if with_critic {
                let future = cache.future(&self.game.run_state);
                packet["versions"]["future"] = json!(future);
                if known["future"].as_u64() != Some(future) {
                    packet["future"] = Value::Array(privileged::future_rows(&self.game));
                }
                packet["privileged"] = Value::Array(privileged::combat_rows(&self.game)?);
            }
        } else {
            packet["deck"] = deck();
            packet["map"] = map_public::snapshot(&self.game);
            if with_critic {
                packet["privileged"] = json!(privileged::rows(&self.game)?);
            }
        }
        Ok(packet)
    }
}

pub use crate::privileged::CriticRow;
use crate::Candidate;
use sts2_core::{Phase, RunAction};

/// Indices here are public ordinals, including the removal of corpses from
/// target positions and the conversion of inventory indices to potion slots.
#[derive(Debug)]
pub enum Legal {
    Play(usize, Option<usize>),
    EndTurn,
    Potion(usize, Option<usize>),
    Discard(usize),
    Travel(i32, i32),
    Select(usize),
    Deck(usize),
    Confirm,
    Room,
}

pub struct Decision {
    pub phase: &'static str,
    pub legal: Vec<Legal>,
    pub bindings: Bindings,
    // Only room-specific presentations (e.g. shops and events) need these.
    pub room_facts: Value,
    pub room_inputs: Value,
}

pub struct Versions {
    pub deck: u64,
    pub map: u64,
    pub future: Option<u64>,
}

impl Campaign {
    pub fn reset_training(
        character: &str,
        seed: &str,
        ascension: u8,
        value_boundaries: bool,
    ) -> Result<Self, String> {
        if ascension > 10 {
            return Err("Unsupported game or ascension".into());
        }
        let mut game = Self::reset(character, seed, ascension)?;
        game.value.enabled = value_boundaries;
        Ok(game)
    }

    pub fn advance_training(&mut self, index: usize) -> Result<(), String> {
        self.cost_lists.activate();
        self.advance(index)
    }

    pub fn training_versions(&self, privileged: bool) -> Versions {
        let mut cache = self.section_cache.borrow_mut();
        Versions {
            deck: cache.deck(&self.game),
            map: cache.map(&self.game.run_state),
            future: privileged.then(|| cache.future(&self.game.run_state)),
        }
    }

    pub fn training_deck(&self) -> Vec<Value> {
        self.visible_deck(|card| cards_public::instance(card, self.game.game_version))
    }

    pub fn training_map(&self) -> Value {
        map_public::snapshot(&self.game)
    }

    pub fn training_position(&self) -> Result<(u32, u32), String> {
        let run = &self.game.run_state;
        let floor = crate::values::floor(run)
            .try_into()
            .map_err(|_| "Expected unsigned floor")?;
        Ok((u32::from(run.act_index), floor))
    }

    pub fn training_actors(&self) -> Vec<Value> {
        actors_public::public_rows(&self.game, &self.character)
    }

    pub fn training_events(&self) -> Result<Vec<Value>, String> {
        milestones::events(&self.game)
    }

    pub fn training_memory(&self) -> (Vec<Value>, Vec<Value>) {
        crate::memory_public::public_rows(&self.game)
    }

    pub fn training_critic(&self) -> Result<Vec<CriticRow>, String> {
        privileged::combat(&self.game)
    }

    pub fn training_future(&self) -> Vec<CriticRow> {
        privileged::future(&self.game)
    }

    pub fn training_decision(&self, deck_len: usize) -> Result<Decision, String> {
        let candidates = self.candidates();
        let phase = self.decision_phase(&candidates);
        let rs = &self.game.run_state;
        let combat = self
            .game
            .combat
            .as_ref()
            .filter(|_| self.game.phase() == Phase::Combat);
        let active = combat.map(|c| c.active_enemy_uids());
        let target = |index: u32| {
            let index = index as usize;
            combat
                .and_then(|c| c.enemy_uids.get(index))
                .and_then(|uid| active.as_ref()?.iter().position(|u| u == uid))
                .unwrap_or(index)
        };
        let slot = |index: usize| {
            let slots = combat.map_or(rs.potion_slot_indices.as_slice(), |c| {
                c.player.potion_slot_indices.as_slice()
            });
            slots.get(index).copied().map_or(index, usize::from)
        };
        let mut legal = Vec::with_capacity(candidates.len());
        for &candidate in &candidates {
            use RunAction::*;
            legal.push(match candidate {
                Candidate::Confirm(_)
                | Candidate::ConfirmCombat
                | Candidate::ConfirmDeck
                | Candidate::ConfirmGrant => Legal::Confirm,
                Candidate::Grant(i) => Legal::Select(i),
                Candidate::CombatSelect(i) => Legal::Select(i as usize),
                Candidate::DeckPick(_, index) => Legal::Deck(index),
                Candidate::Raw(action) | Candidate::Select(action) => match action {
                    PlayCard {
                        hand_idx,
                        target: dst,
                    } => Legal::Play(hand_idx, dst.map(target)),
                    DrinkPotion {
                        potion_slot,
                        target: dst,
                    } => Legal::Potion(slot(potion_slot), dst.map(target)),
                    UsePotionOutOfCombat { potion_slot } => Legal::Potion(slot(potion_slot), None),
                    DiscardPotion { potion_slot } => Legal::Discard(if combat.is_some() {
                        potion_slot
                    } else {
                        slot(potion_slot)
                    }),
                    EndTurn => Legal::EndTurn,
                    Move { col } => Legal::Travel(col, crate::values::floor(rs)),
                    CombatResolveChoice { option: None } | ConfirmDeckSelection => Legal::Confirm,
                    CombatResolveChoice { option: Some(idx) }
                    | SmithCard { idx }
                    | GrantDeckCard { idx } => Legal::Select(idx),
                    PickCardReward { idx: Some(idx) } if phase == "card_select" => {
                        Legal::Select(idx)
                    }
                    RemoveDeckCard { .. }
                    | UpgradeDeckCard { .. }
                    | TransformDeckCard { .. }
                    | EnchantDeckCard { .. }
                    | ShopRemoveCard { .. } => Legal::Deck(
                        self.public_deck_index(Some(action))
                            .ok_or("Missing deck option")?,
                    ),
                    _ => Legal::Room,
                },
                _ => Legal::Room,
            });
        }
        // A forced command still needs its exact public action for the execution
        // event. Only instance choices, plays and potions need live bindings.
        if let [only] = legal.as_slice() {
            let bindings = match only {
                Legal::Play(..) | Legal::Potion(..) | Legal::Select(_) | Legal::Deck(_) => {
                    action_inputs::bindings(self, deck_len)
                }
                _ => Bindings::default(),
            };
            let room_facts = if matches!(only, Legal::Room) {
                json!({"phase": phase, "legal": [self.public_action(0, candidates[0])]})
            } else {
                Value::Null
            };
            return Ok(Decision {
                phase,
                legal,
                bindings,
                room_facts,
                room_inputs: Value::Null,
            });
        }
        let room = !matches!(phase, "combat" | "map" | "card_select");
        let mut room_facts = Value::Null;
        if room {
            room_facts = self.room_facts(&candidates);
            room_facts["phase"] = Value::from(phase);
            if phase == "event" {
                room_facts["hp"] = Value::from(rs.current_hp);
                room_facts["deck"] = Value::Array(self.visible_deck(crate::card));
                room_facts["relics"] = Value::Array(
                    rs.relics
                        .iter()
                        .map(|id| Value::from(format!("RELIC.{}", id.to_python_name())))
                        .collect(),
                );
            }
        }
        // Optional transforms such as Claws keep their room phase while
        // publishing a deck operation alongside ConfirmDeckSelection.
        let selection = phase == "card_select"
            || legal
                .iter()
                .any(|a| matches!(a, Legal::Deck(_) | Legal::Select(_)));
        let bindings = if combat.is_some() || selection {
            action_inputs::bindings(self, deck_len)
        } else {
            Bindings::default()
        };
        let room_inputs = if room
            || bindings
                .selection
                .as_ref()
                .is_some_and(|s| s["kind"] == "MonsterCurseSelect")
        {
            crate::phase_inputs::for_game(self)
        } else {
            Value::Null
        };
        Ok(Decision {
            phase,
            legal,
            bindings,
            room_facts,
            room_inputs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_end_turn_skips_live_bindings_with_cards_still_in_hand() {
        crate::init_registries();
        let mut campaign =
            Campaign::reset_training("CHARACTER.SILENT", "GRP-97730-3-2", 0, false).unwrap();
        for _ in 0..128 {
            let decision = campaign
                .training_decision(campaign.game.run_state.master_deck.len())
                .unwrap();
            if matches!(decision.legal.as_slice(), [Legal::EndTurn])
                && !campaign
                    .game
                    .combat
                    .as_ref()
                    .unwrap()
                    .player
                    .hand
                    .is_empty()
            {
                assert!(decision.bindings.hand.is_empty());
                assert!(decision.bindings.enemy_refs.is_empty());
                assert!(decision.bindings.selection.is_none());
                assert!(decision.room_inputs.is_null());
                assert!(decision.room_facts.is_null());
                return;
            }
            campaign.advance_training(0).unwrap();
        }
        panic!("Expected a forced end turn in the opening fights");
    }
}
