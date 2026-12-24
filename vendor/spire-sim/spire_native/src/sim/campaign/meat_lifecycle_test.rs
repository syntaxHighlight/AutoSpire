use super::*;
use sts2_core::{cards::CardId, dotnet_rng::Rng, potions::PotionKind, run_rng_set::RunRngSet, RelicId};

fn install_map(game: &mut Campaign) {
    let rs = &mut game.game.run_state;
    if let Some(map) = rs.current_act_map.as_mut() {
        map.restored = true;
    }
    rs.spoils_quest_coord = None;
    rs.relic_counters.remove(&RelicId::MeatOnTheBone);
    rs.reloaded_lava_rock = rs.relic_counters.get(&RelicId::LavaRock).copied().unwrap_or(0) != 0;
    rs.reloaded_pollinous = rs.relics.contains(&RelicId::PollinousCore);
}

fn refill(rng: &mut RunRngSet, seed: u64) {
    const NAMES: [(&str, &str); 16] = [
        ("up_front", "run:UpFront"),
        ("shuffle", "run:Shuffle"),
        ("unknown_map_point", "run:UnknownMapPoint"),
        ("combat_card_generation", "run:CombatCardGeneration"),
        ("combat_potion_generation", "run:CombatPotionGeneration"),
        ("combat_card_selection", "run:CombatCardSelection"),
        ("combat_energy_costs", "run:CombatEnergyCosts"),
        ("combat_targets", "run:CombatTargets"),
        ("monster_ai", "run:MonsterAi"),
        ("niche", "run:Niche"),
        ("combat_orbs", "run:CombatOrbs"),
        ("treasure_room_relics", "run:TreasureRoomRelics"),
        ("rewards", "player0:Rewards"),
        ("shops", "player0:Shops"),
        ("transformations", "player0:Transformations"),
        ("non_combat_generation", "player0:NonCombatGeneration"),
    ];
    for (name, salt) in NAMES {
        let fresh = Rng::with_name_for(rng.game_version, seed, salt);
        let target = if name == "treasure_room_relics" {
            &mut rng.treasure_room
        } else {
            rng.stream_mut(name).expect("native random stream")
        };
        target.load_words_from(&fresh);
    }
}

fn start_fight(hp: i32, potions: &[PotionKind]) -> Campaign {
    init_registries();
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
    install_map(&mut game);
    game.game.practice_reseed = Some((1, refill));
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
    let facts = items_public::facts(&game.game);
    let meat = facts.relics()
        .find(|relic| relic.content_id() == "RELIC.MEAT_ON_THE_BONE").unwrap();
    (hp, max_hp, meat.counter)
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
    install_map(&mut game);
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
