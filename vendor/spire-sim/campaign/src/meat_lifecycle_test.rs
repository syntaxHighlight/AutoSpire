use super::*;
use sts2_core::{cards::CardId, potions::PotionKind, RelicId};

fn start_fight(hp: i32, potions: &[PotionKind]) -> Campaign {
    sts2_core::monster_ai::set_public_intents(memory_public::intents);
    sts2_content::cards::dispatch::install_default_registry();
    sts2_content::relics::dispatch::ensure_installed();
    sts2_content::potions::dispatch::ensure_installed();
    let mut game = Campaign::reset("CHARACTER.SILENT", "2A87306761C06CD0", 10).unwrap();
    game.advance(0).unwrap();
    let state = &mut game.game.run_state;
    state.current_hp = hp;
    state.max_hp = 72;
    state.relics.extend([RelicId::Storybook, RelicId::MeatOnTheBone]);
    let card = sts2_content::cards::spec_index::card_pod_from_id(CardId::BrightestFlame, false).unwrap();
    state.master_deck.push(card);
    state.potions = potions.to_vec();
    state.potion_slot_indices = (0..potions.len() as u8).collect();
    values::install_map(&mut game);
    game.game.practice_reseed = Some((1, streams::refill));
    let index = game.candidates().iter().position(|candidate| {
        matches!(candidate, Candidate::Raw(RunAction::Move { col: 2 }))
    }).unwrap();
    game.advance(index).unwrap();
    game
}

fn status(game: &Campaign) -> (i32, i32, i32) {
    let state = &game.game.run_state;
    let (hp, max_hp) = game.game.combat.as_ref()
        .filter(|_| game.game.phase() == Phase::Combat)
        .map_or((state.current_hp, state.max_hp), |combat| {
            (combat.player.current_hp, combat.player.max_hp)
        });
    let facts = items_public::inventory(&game.game);
    let meat = facts["relics"].as_array().unwrap().iter()
        .find(|relic| relic["id"] == "RELIC.MEAT_ON_THE_BONE").unwrap();
    (hp, max_hp, meat["counter"].as_i64().unwrap() as i32)
}

#[test]
fn brightest_flame_does_not_refresh_meat_on_the_bone() {
    let mut game = start_fight(36, &[PotionKind::FirePotion, PotionKind::FirePotion]);
    assert_eq!(status(&game), (36,72,1));
    for action in [6,7,7,0,4] {
        game.advance(action).unwrap();
        assert_eq!(status(&game), (36,70,1));
    }
    assert_eq!(game.game.phase(), Phase::MapChoice);
    values::install_map(&mut game);
    assert_eq!(status(&game), (36,70,0));
}

#[test]
fn current_hp_gain_and_loss_refresh_meat_on_the_bone() {
    let mut game = start_fight(36, &[PotionKind::FruitJuice, PotionKind::FirePotion]);
    game.advance(6).unwrap();
    assert_eq!(status(&game), (36,70,1));
    game.advance(7).unwrap();
    assert_eq!(status(&game), (41,75,0));

    let mut game = start_fight(40, &[PotionKind::FirePotion, PotionKind::FirePotion]);
    assert_eq!(status(&game), (40,72,0));
    for action in [6, 9, 7] {
        game.advance(action).unwrap();
    }
    assert_eq!(status(&game), (32,70,1));
}

#[test]
fn victory_heal_clears_meat_even_when_player_stays_below_half_hp() {
    let mut game = start_fight(15, &[PotionKind::FirePotion, PotionKind::FirePotion]);
    for action in [7, 7, 0] {
        game.advance(action).unwrap();
    }
    assert_eq!(status(&game), (27,72,0));
}
