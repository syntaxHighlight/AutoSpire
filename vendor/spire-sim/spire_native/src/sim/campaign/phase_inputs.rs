//! Live event presentation and merchant offers. Reading the snapshot does not consume the event RNG.
use super::{cards_public, Campaign, Candidate};
use serde_json::{json, Value};
use sts2_core::{EventVar, RunAction};
fn vars(pairs:&[(&str,EventVar)]) -> Value {
    json!(pairs.iter().map(|(name,v)|(*name,match v {EventVar::Int(i)=>json!(i),EventVar::Text(s)=>json!(s)})).collect::<Vec<_>>())
}
pub(super) fn for_game(campaign:&Campaign, candidates:&[Candidate])->Value{
    let game=&campaign.game;
    let rs=&game.run_state;
    let mut inputs=json!({});
    if game.phase() == sts2_core::Phase::CardReward && game.card_reward_bundles().is_none() && !game.card_offer_choose_screen() {
        let upgraded = game.card_reward_upgraded_flags();
        let enchantments = game.card_reward_enchantments();
        inputs["open_reward_cards"] = json!(game.card_reward_options().iter().enumerate().map(|(i,id)| {
            let enchants = enchantments.get(i).map(|en| en.iter().map(|(kind,n)|
                json!([format!("ENCHANTMENT.{}",kind.python_name()),n])).collect::<Vec<_>>()).unwrap_or_default();
            json!({"id":format!("CARD.{}", sts2_core::cards::card_model_entry(*id)),
                   "upgraded":upgraded.get(i).copied().unwrap_or(false),"enchants":enchants})
        }).collect::<Vec<_>>());
    }
    if game.phase() == sts2_core::Phase::CardReward {
        if let Some(relic) = rs.relic_rewards.last() {
            inputs["relic_reward"] = json!(format!("RELIC.{}", relic.relic_id.to_python_name()));
        }
    }
    if let Some(bundles) = game.card_reward_bundles() {
        inputs["bundles"] = json!(bundles.iter().map(|pack| pack.iter()
            .map(|id| format!("CARD.{}", sts2_core::cards::card_model_entry(*id)))
            .collect::<Vec<_>>()).collect::<Vec<_>>());
    }
    if let Some(id)=rs.dusty_tome_setup_card {
        inputs["dusty_card"]=json!(format!("CARD.{}",sts2_core::cards::card_model_entry(id)));
    }
    if let Some(rewards)=game.reward_screen() {
        let enchanted:serde_json::Map<_,_>=rewards.iter().filter_map(|g|{
            if let sts2_core::runstate::ScreenReward::Card(r)=&g.reward {
                let options:Vec<_>=r.enchantments.iter().map(|en|en.iter().map(|(kind,n)|
                    json!([format!("ENCHANTMENT.{}",kind.python_name()),n])).collect::<Vec<_>>()).collect();
                return Some((g.index.to_string(),json!(options)));
            }
            None
        }).collect();
        inputs["reward_enchants"]=Value::Object(enchanted);
    }
    if let Some(c)=&game.combat { inputs["knowledge_demon_curse"]=json!(c.pending_curse_choice); }
    if let Some(shop)=game.shop_inventory(){
        let relics=rs.active_relics();
        let mut entries=serde_json::Map::new();
        for (i,cand) in candidates.iter().enumerate(){
            let (price,card)=match *cand{
                Candidate::BuyRemoval=>(shop.removal_cost,None),
                Candidate::Raw(RunAction::ShopBuyCard{idx})=>{
                    let Some(item)=shop.cards.iter().chain(&shop.colorless_cards).nth(idx) else{continue;};
                    (item.price,item.card)
                }
                Candidate::Raw(RunAction::ShopBuyPotion{idx})=>{
                    let Some(item)=shop.potions.get(idx) else {continue;};(item.price,None)
                }
                Candidate::Raw(RunAction::ShopBuyRelic{idx})=>{
                    let Some(item)=shop.relics.get(idx) else{continue;};(item.price,None)
                }
                _=>continue,
            };
            entries.insert(i.to_string(),json!({"price":shop.cost(&relics,price),
                "card":card.as_ref().map(|c|cards_public::instance(c,game.game_version))}));
        }
        inputs["shop"]=Value::Object(entries);
        let shop_potions: Vec<Value> = shop
            .potions
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| {
                let kind = item.potion_kind?;
                Some(json!({
                    "idx": idx,
                    "item": format!("POTION.{}", kind.python_name()),
                    "price": shop.cost(&relics, item.price),
                }))
            })
            .collect();
        inputs["shop_potions"] = Value::Array(shop_potions);
    }
    if let Some(ids)=sts2_content::events::dispatch::present(rs){
        let mut options=Vec::new();
        for &c in candidates{
            if let Candidate::Raw(RunAction::EventChoice{idx})=c{
                if let Some(o)=ids.get(idx){
                    options.push(json!({"key":o.loc_key,"id":o.option_id,"label":o.label,"vars":vars(&o.vars),"title_vars":vars(&o.title_vars)}));
                }
            }
        }
        let mut overrides=json!({});
        match rs.current_event {
            Some(sts2_core::events::EventId::SlipperyBridge)=>{
                // The core keeps a rolled deck index on later pages. On the initial
                // page the option text has only a model key and drops its upgrade.
                let pos=rs.event_state.scratch.first().and_then(|n|usize::try_from(*n).ok()).or_else(||{
                    let mut preview=game.clone();
                    preview.take_action(RunAction::EventChoice{idx:0});
                    let after=&preview.run_state.master_deck;
                    if after.len()+1!=rs.master_deck.len(){return None;}
                    (0..rs.master_deck.len()).find(|&i|rs.master_deck[..i]==after[..i] && rs.master_deck[i+1..]==after[i..])
                });
                if let Some(card)=pos.and_then(|i|rs.master_deck.get(i)){
                    overrides["RandomCard"]=if card.upgraded{Value::Null}else{json!(format!("CARD.{}",sts2_core::cards::card_model_entry(card.card_id)))};
                }
            }
            Some(sts2_core::events::EventId::JungleMazeAdventure)=>{
                let mut rng=rs.rng.named("JUNGLE_MAZE_ADVENTURE");
                for (key,base) in [("SoloGold",150),("JoinForcesGold",50)]{
                    let swing=rng.next_float_range(-15.0,15.0) as f32;
                    overrides[key]=json!([base,format!("{swing:.6e}")]);
                }
            }
            Some(sts2_core::events::EventId::DenseVegetation)=>{
                let whole=rs.max_hp*3/10;
                let adjusted=rs.compute_rest_site_heal_amount(whole);
                overrides["Heal"]=json!((rs.max_hp*3+(adjusted-whole)*10) as f64/10.0);
            }
            Some(sts2_core::events::EventId::SpiralingWhirlpool)=>{overrides["Heal"]=json!((rs.max_hp*33) as f64/100.0);}
            _=>(),
        }
        inputs["event"]=json!({"page":rs.event_state.page, "options":options, "overrides":overrides});
    }
    inputs
}
