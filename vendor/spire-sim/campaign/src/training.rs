//! Build every observed section after resolving one decision in the same state.
use crate::{
    action_inputs, actors_public, cards_public, items_public, map_public, milestones, privileged,
    Campaign,
};
use serde_json::{json, Value};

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
