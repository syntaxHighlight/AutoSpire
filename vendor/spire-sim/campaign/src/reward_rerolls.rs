//! CardCreationOptions stored by custom CardReward offers and reused by Driftwood.
use sts2_content::cards::spec_index::{
    card_pod_from_id, reward_rarity_to_card_rarity, roll_colorless_reward_options_no_upgrade,
    roll_noncombat_card_reward_cards_no_upgrade, roll_uniform_rarity_reward_cards_with,
};
use sts2_core::runstate::{CardReward, CardRewardPreset, RunState};

pub(super) fn custom(
    rs: &mut RunState,
    preset: CardRewardPreset,
) -> Result<CardReward, &'static str> {
    use CardRewardPreset::*;
    // Each model constructs CardReward(..., 3, player), even when the first pool
    // contains fewer than three choices. The count belongs to the source model.
    let count = 3;
    let cards = match preset {
        BrainLeech => roll_colorless_reward_options_no_upgrade(rs, count)
            .into_iter()
            .filter_map(|id| card_pod_from_id(id, false))
            .collect(),
        Trial => roll_noncombat_card_reward_cards_no_upgrade(rs, count),
        Philosophers(pool, rarity) => roll_uniform_rarity_reward_cards_with(
            rs,
            pool,
            reward_rarity_to_card_rarity(rarity),
            count,
            false,
            true,
            None,
        ),
        GlassEye(rarity) => roll_uniform_rarity_reward_cards_with(
            rs,
            rs.character_id,
            reward_rarity_to_card_rarity(rarity),
            count,
            true,
            false,
            None,
        ),
        CrystalSphere(rarity) => {
            let mut rng = rs
                .sphere_reward_rng
                .take()
                .ok_or("Crystal Sphere reward has no event RNG")?;
            let cards = roll_uniform_rarity_reward_cards_with(
                rs,
                rs.character_id,
                reward_rarity_to_card_rarity(rarity),
                count,
                true,
                true,
                Some(&mut rng),
            );
            rs.sphere_reward_rng = Some(rng);
            cards
        }
        PotionTrade(rarity, kind) => {
            let cards = sts2_content::events::act2_hive_wave_b::future_of_potions_cards(
                rs,
                reward_rarity_to_card_rarity(rarity),
                kind,
            );
            // The event's AfterGenerated handler upgrades these cards after the normal reward hooks.
            return Ok(CardReward::from_cards(&cards).with_reroll(preset));
        }
    };
    let cards = rs.offer_card_slate(cards, true);
    Ok(CardReward::from_cards(&cards).with_reroll(preset))
}
