//! The original offer is stable across buffered choices. Legal candidates can narrow after every pick.
use super::*;
use super::super::Campaign;
use sts2_core::RunAction;

pub(super) fn noncombat(campaign: &Campaign) -> Option<Value> {
    use RunAction::*;
    let game = &campaign.game;
    let rs = &game.run_state;
    if let Some(claws) = rs.pending_claws_selection.as_ref() {
        let indices: Vec<usize> = claws
            .candidates
            .iter()
            .map(|(master_idx, _)| *master_idx)
            .collect();
        let mut result = json!({"deck_options": indices});
        result["method"] = json!("FromDeckForTransformation");
        result["minimum"] = json!(0);
        result["maximum"] = json!(claws.max_count);
        result["picked"] = json!(claws.selected);
        result["cancelable"] = json!(false);
        return Some(result);
    }
    let offered = game.get_available_actions();
    let first = offered.iter().copied().find(|a|matches!(a,
        SmithCard{..} | RemoveDeckCard{..} | UpgradeDeckCard{..} | TransformDeckCard{..}
        | EnchantDeckCard{..} | GrantDeckCard{..} | PickCardReward{idx:Some(_)}))
        .or_else(||offered.iter().copied().find(|a|campaign.shop_removal && matches!(a,ShopRemoveCard{..})))?;
    let mut selected = Vec::new();
    let mut min = 1;
    let mut max = 1;
    let mut cancelable = false;
    let (method, binding) = match first {
        SmithCard {..} => {
            if let Some(SmithCard{idx}) = campaign.selected {selected.push(idx);}
            cancelable = true;
            let indices:Vec<_>=rs.master_deck.iter().enumerate().filter_map(|(idx,c)|c.is_upgradable().then_some(idx)).collect();
            ("FromDeckForUpgrade",json!({"deck_options":indices}))
        }
        ShopRemoveCard {..} => {
            let indices:Vec<_>=offered.iter().filter_map(|a|match *a {ShopRemoveCard{deck_idx}=>Some(deck_idx), _=>None}).collect();
            if let Some(ShopRemoveCard{deck_idx})=campaign.selected {selected.push(indices.iter().position(|i|*i==deck_idx)?);}
            cancelable = true;
            ("FromDeckForRemoval",json!({"deck_options":indices}))
        }
        GrantDeckCard{..} => {
            let grant=rs.pending_card_grants.first()?;
            min=grant.min_pick;
            max=grant.pick;
            selected.clone_from(&campaign.grant_selected);
            let cards:Vec<_>=grant.options.iter().enumerate().map(|(i,c)|(i,super::super::card(c))).collect();
            ("FromSimpleGrid",json!({"new_cards":cards}))
        }
        PickCardReward{..} if game.card_offer_choose_screen() => {
            if let Some(PickCardReward{idx:Some(i)})=campaign.selected { selected.push(i); }
            min=usize::from(!offered.contains(&PickCardReward{idx:None}));
            let cards:Vec<_>=game.card_reward_options().iter().enumerate().map(|(i,id)|
                (i,json!({"id":format!("CARD.{}",card_model_entry(*id)),
                          "upgraded":game.card_reward_upgraded_flags().get(i).copied().unwrap_or(false)}))).collect();
            ("FromChooseACardScreen",json!({"new_cards":cards}))
        }
        RemoveDeckCard{..}|UpgradeDeckCard{..}|TransformDeckCard{..}|EnchantDeckCard{..} => {
            let indices=campaign.deck_indices(first);
            let method=match first {
                RemoveDeckCard{..} => {max=rs.pending_deck_removals as usize; "FromDeckForRemoval"}
                UpgradeDeckCard{..} => {max=rs.pending_deck_upgrades as usize; "FromDeckForUpgrade"}
                EnchantDeckCard{..} => {
                    max=rs.pending_deck_enchants.iter().take_while(|e|Some(*e)==rs.pending_deck_enchants.first()).count();
                    "FromDeckForEnchantment"
                }
                _ => {
                    if let Some(first)=rs.pending_deck_transforms.first(){
                        max=rs.pending_deck_transforms.iter().enumerate().take_while(|(n,next)|{
                            let mut pending=first.clone();
                            pending.event_stream_roll=first.event_stream_roll.map(|(event,skip)|(event,skip+*n as u32));
                            *next==first || **next==pending
                        }).count();
                    }
                    "FromDeckForTransformation"
                }
            };
            min=if matches!(first,EnchantDeckCard{..}) && rs.pending_deck_enchants.first().is_some_and(|p|p.optional){0}else{max};
            if let Some(s)=campaign.selected {
                match s {
                    RemoveDeckCard{idx}|UpgradeDeckCard{idx}|TransformDeckCard{idx}|EnchantDeckCard{idx}=>selected.push(idx),
                    _=>(),
                }
            } else if !campaign.deck_selected.is_empty() {
                selected=campaign.deck_selected.iter().map(|master|indices.iter().position(|n|n==master)).collect::<Option<Vec<_>>>()?;
            } else {
                selected.extend_from_slice(game.deck_select_picked());
            }
            (method,json!({"deck_options":indices}))
        }
        _=>return None,
    };
    let mut result=binding;
    result["method"]=json!(method);
    result["minimum"]=json!(min);
    result["maximum"]=json!(max);
    result["picked"]=json!(selected);
    result["cancelable"]=json!(cancelable);
    Some(result)
}
