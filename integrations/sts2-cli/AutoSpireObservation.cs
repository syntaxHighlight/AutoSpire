using System.Runtime.CompilerServices;
using System.Globalization;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Map;

namespace Sts2Headless;

public partial class RunSimulator
{
    private static int Exact(decimal value)
    {
        if (value != decimal.Truncate(value)) throw new InvalidOperationException("Nonintegral observable requires a new numeric field schema");
        return checked((int)value);
    }
    private sealed class ObservationIdentity
    {
        public string Value { get; } = Guid.NewGuid().ToString("N");
    }

    private readonly ConditionalWeakTable<object, ObservationIdentity> _observationIds = new();
    private string ObservationRef(object value) => _observationIds.GetOrCreateValue(value).Value;

    // The initiating visible action survives follow-up selections. This is causal context,
    // not a claim that every nested effect was produced directly by this model.
    private string _observationTrigger = "unknown";
    public void NoteObservationAction(string action, Dictionary<string, object?>? args)
    {
        if (action is "select_cards" or "skip_select" or "select_card_reward" or "select_reward_alternative" or "skip_card_reward" or "select_bundle") return;
        _observationTrigger = action;
        if (_runState == null || args == null) return;
        var player = _runState.Players[0];
        if (action == "play_card" && args.TryGetValue("card_index", out var ci) && ci is int cardIndex
            && player.PlayerCombatState != null && cardIndex >= 0 && cardIndex < player.PlayerCombatState.Hand.Cards.Count)
            _observationTrigger = player.PlayerCombatState.Hand.Cards[cardIndex].Id.ToString();
        if (action == "use_potion" && args.TryGetValue("potion_index", out var pi) && pi is int potionIndex)
        {
            var potions = player.Potions.ToList();
            if (potionIndex >= 0 && potionIndex < potions.Count && potions[potionIndex] != null)
                _observationTrigger = potions[potionIndex]!.Id.ToString();
        }
    }

    private static Dictionary<string, object?> LegalAction(string action, string[] references, Dictionary<string, object?> args)
        => new()
        {
            ["tokens"] = new[] { action }.Concat(references).ToArray(),
            ["command"] = new Dictionary<string, object?> { ["cmd"] = "action", ["action"] = action, ["args"] = args },
        };

    private string MapRef(MapPoint point) => $"map:{_runState!.CurrentActIndex}:{point.coord.row}:{point.coord.col}";

    private List<MapPoint> TravelablePoints()
    {
        var map = _runState!.Map!;
        if (!_runState.CurrentMapCoord.HasValue) return new() { map.StartingMapPoint };
        var coord = _runState.CurrentMapCoord.Value;
        if (coord == map.BossMapPoint.coord && map.SecondBossMapPoint != null)
            return new() { map.SecondBossMapPoint };
        if (coord.row == map.GetRowCount() - 1) return new() { map.BossMapPoint };
        var point = map.GetPoint(coord) ?? throw new InvalidOperationException("Unknown current map coordinate");
        return MapTravel.GetTravelablePointsFrom(_runState, point).ToList();
    }

    private List<Dictionary<string, object?>> ObservationMap()
    {
        var map = _runState!.Map;
        if (map == null) return new();
        var all = map.GetAllMapPoints().Concat(new[] { map.StartingMapPoint, map.BossMapPoint });
        if (map.SecondBossMapPoint != null) all = all.Append(map.SecondBossMapPoint);
        return all.DistinctBy(p => p.coord).Select(p => new Dictionary<string, object?>
        {
            ["ref"] = MapRef(p), ["kind"] = p.PointType.ToString(), ["row"] = (int)p.coord.row, ["col"] = (int)p.coord.col,
            ["visited"] = _runState.VisitedMapCoords.Contains(p.coord), ["current"] = _runState.CurrentMapCoord == p.coord,
            ["children"] = p.Children.Select(MapRef).ToArray(),
        }).ToList();
    }

    // IDs are opaque references only; random allocation cannot encode hidden draw order.
    private Dictionary<string, object?> ObservationCard(CardModel card, string zone, int? index)
    {
        var cost = card.EnergyCost?.CostsX == true
            ? card.EnergyCost.GetResolved()
            : card.EnergyCost?.GetWithModifiers(CostModifiers.All);
        var starCost = card.GetStarCostWithModifiers();
        return new()
        {
            ["ref"] = ObservationRef(card),
            ["kind"] = card.Id.ToString(),
            ["zone"] = zone,
            ["index"] = index,
            ["upgrade"] = card.CurrentUpgradeLevel,
            ["cost"] = cost >= 0 ? cost : null,
            ["cost_kind"] = card.EnergyCost?.CostsX == true ? "x" : cost < 0 ? "unplayable" : "fixed",
            ["star_cost"] = starCost >= 0 ? starCost : (int?)null,
            ["card_type"] = card.Type.ToString(),
            ["rarity"] = card.Rarity.ToString(),
            ["target_type"] = card.TargetType.ToString(),
            ["can_play"] = zone == "hand" ? card.CanPlay(out _, out _) : null,
            ["star_cost_kind"] = card.HasStarCostX ? "x" : starCost < 0 ? "not_applicable" : "fixed",
            ["stats"] = card.DynamicVars.Values.ToDictionary(v => v.Name.ToLowerInvariant(), v => v.BaseValue.ToString(CultureInfo.InvariantCulture)),
            ["keywords"] = card.Keywords.Where(k => k != CardKeyword.None).Select(k => k.ToString()).OrderBy(k => k).ToArray(),
            ["exhaust_on_next_play"] = card.ExhaustOnNextPlay,
            ["retain_this_turn"] = card.ShouldRetainThisTurn,
            ["sly_this_turn"] = card.IsSlyThisTurn,
            ["enchantment"] = card.Enchantment == null ? null : new Dictionary<string, object?>
            {
                ["ref"] = ObservationRef(card.Enchantment), ["kind"] = card.Enchantment.Id.ToString(), ["amount"] = Exact(card.Enchantment.Amount),
            },
            ["affliction"] = card.Affliction == null ? null : new Dictionary<string, object?>
            {
                ["ref"] = ObservationRef(card.Affliction), ["kind"] = card.Affliction.Id.ToString(), ["amount"] = Exact(card.Affliction.Amount),
            },
        };
    }

    public void AddAutoSpireObservation(Dictionary<string, object?> result)
    {
        if (_observationPickupTask?.IsFaulted == true) _observationPickupTask.GetAwaiter().GetResult();
        if (_runState == null || !result.ContainsKey("decision")) return;
        var bundleMethod = typeof(MegaCrit.Sts2.Core.Commands.CardSelectCmd).GetMethod("FromChooseABundleScreen");
        if (Environment.Version.Major != 9 || bundleMethod == null
            || !(HarmonyLib.Harmony.GetPatchInfo(bundleMethod)?.Prefixes.Any(p => p.PatchMethod.Name == "BundleScreenPrefix") ?? false))
            throw new InvalidOperationException("AutoSpire requires .NET 9 and an active bundle-selection patch; refusing automatic choices");
        var player = _runState.Players[0];
        // Pending selections suspend the action, but do not hide the visible combat state.
        if (result["decision"]?.ToString() is "card_select" or "card_reward" or "bundle_select" && CombatManager.Instance.IsInProgress)
        {
            var visible = CombatPlayState(player);
            foreach (var key in new[] { "hand", "enemies", "energy", "max_energy", "round" })
                if (visible.TryGetValue(key, out var value)) result[key] = value;
        }
        var cards = new List<Dictionary<string, object?>>();
        cards.AddRange(player.Deck.Cards.Select(c => ObservationCard(c, "deck", null)));
        var pcs = result["decision"]?.ToString() == "game_over" ? null : player.PlayerCombatState;
        if (pcs != null)
        {
            cards.AddRange(pcs.Hand.Cards.Select((c, i) => ObservationCard(c, "hand", i)));
            // Canonicalize before exporting: the draw order is never exposed.
            cards.AddRange(pcs.DrawPile.Cards.Select(c => ObservationCard(c, "draw", null))
                .OrderBy(c => c["ref"]));
            cards.AddRange(pcs.DiscardPile.Cards.Select(c => ObservationCard(c, "discard", null)));
            cards.AddRange(pcs.ExhaustPile.Cards.Select(c => ObservationCard(c, "exhaust", null)));
            cards.AddRange(pcs.PlayPile.Cards.Select(c => ObservationCard(c, "play", null)));
        }
        var state = result["decision"]?.ToString() != "game_over" && CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;
        var enemies = state?.Enemies.Where(e => e != null && e.IsAlive).Select((e, i) => new Dictionary<string, object?>
        {
            ["index"] = i,
            ["ref"] = ObservationRef(e),
            ["kind"] = e.Monster?.Id.ToString(),
        }).ToList();
        var potions = player.Potions.Select((p, i) => p == null ? null : new Dictionary<string, object?>
        {
            ["ref"] = ObservationRef(p), ["kind"] = p.Id.ToString(), ["index"] = i,
            ["target_type"] = p.TargetType.ToString(), ["usage"] = p.Usage.ToString(),
        }).Where(p => p != null).ToList();
        var effects = new List<Dictionary<string, object?>>();
        void AddPowers(IEnumerable<PowerModel> powers, string owner)
        {
            effects.AddRange(powers.Where(p => p.IsVisible).Select(p => new Dictionary<string, object?>
            {
                ["ref"] = ObservationRef(p), ["kind"] = p.Id.ToString(), ["owner"] = owner,
                ["amount"] = p.DisplayAmount, ["stack_type"] = p.StackType.ToString(),
                ["power_type"] = p.TypeForCurrentAmount.ToString(),
                ["stats"] = p.DynamicVars.Values.ToDictionary(v => v.Name.ToLowerInvariant(), v => v.BaseValue.ToString(CultureInfo.InvariantCulture)),
            }));
        }
        AddPowers(player.Creature.Powers, "player");
        if (state != null)
            foreach (var enemy in state.Enemies.Where(e => e != null && e.IsAlive)) AddPowers(enemy.Powers, ObservationRef(enemy));
        var pets = pcs?.Pets.Where(p => p.IsAlive).Select(p => new Dictionary<string, object?>
        {
            ["ref"] = ObservationRef(p), ["kind"] = p.Monster?.Id.ToString(),
            ["hp"] = p.CurrentHp, ["max_hp"] = p.MaxHp, ["block"] = p.Block,
        }).ToList();
        if (pcs != null)
            foreach (var pet in pcs.Pets.Where(p => p.IsAlive)) AddPowers(pet.Powers, ObservationRef(pet));
        var relics = player.Relics.Select(r => new Dictionary<string, object?>
        {
            ["ref"] = ObservationRef(r), ["kind"] = r.Id.ToString(),
            ["counter"] = r.ShowCounter ? r.DisplayAmount : (int?)null,
            ["status"] = r.Status.ToString(), ["stack_count"] = r.StackCount,
            ["stats"] = r.DynamicVars.Values.ToDictionary(v => v.Name.ToLowerInvariant(), v => v.BaseValue.ToString(CultureInfo.InvariantCulture)),
        }).ToList();
        var orbs = pcs?.OrbQueue.Orbs.Select((o, i) => new Dictionary<string, object?>
        {
            ["ref"] = ObservationRef(o), ["kind"] = o.Id.ToString(), ["position"] = i,
            ["passive"] = Exact(o.PassiveVal), ["evoke"] = Exact(o.EvokeVal),
        }).ToList();
        var legal = new List<Dictionary<string, object?>>();
        var choices = ObservationChoices(result["decision"]!.ToString()!, cards, legal);
        Dictionary<string, object?>? prompt = null;
        if (result["decision"]?.ToString() == "bundle_select" && _pendingBundles != null)
        {
            var bundles = _pendingBundles.Select((bundle, i) => new Dictionary<string, object?>
            {
                ["ref"] = ObservationRef(bundle), ["index"] = i,
                ["cards"] = bundle.Select(ObservationRef).ToList(),
            }).ToList();
            foreach (var bundle in _pendingBundles)
                foreach (var card in bundle)
                    if (!cards.Any(c => c["ref"]?.ToString() == ObservationRef(card)))
                        cards.Add(ObservationCard(card, "offer", null));
            for (int i = 0; i < bundles.Count; i++)
                legal.Add(LegalAction("select_bundle", new[] { bundles[i]["ref"]!.ToString()! }, new() { ["bundle_index"] = i }));
            prompt = new()
            {
                ["kind"] = "bundle_select", ["source"] = _observationTrigger,
                ["min_select"] = 1, ["max_select"] = 1, ["candidates"] = bundles,
            };
        }
        if (result["decision"]?.ToString() == "card_reward" && _cardSelector.HasPendingReward)
        {
            var candidates = _cardSelector.PendingRewardCards!;
            for (int i = 0; i < candidates.Count; i++)
            {
                var card = candidates[i].Card;
                if (!cards.Any(c => c["ref"]?.ToString() == ObservationRef(card)))
                    cards.Add(ObservationCard(card, "offer", null));
                legal.Add(LegalAction("select_card_reward", new[] { ObservationRef(card) }, new() { ["card_index"] = i }));
            }
            var alternatives = _cardSelector.PendingRewardAlternatives!;
            for (int i = 0; i < alternatives.Count; i++)
                legal.Add(LegalAction("select_reward_alternative", new[] { ObservationRef(alternatives[i]) }, new() { ["alternative_index"] = i }));
            prompt = new()
            {
                ["kind"] = "card_reward", ["source"] = _observationTrigger,
                ["min_select"] = 1, ["max_select"] = 1,
                ["candidates"] = candidates.Select((c, i) => new Dictionary<string, object?>
                {
                    ["ref"] = ObservationRef(c.Card), ["index"] = i,
                }).ToList(),
                ["alternatives"] = alternatives.Select((a, i) => new Dictionary<string, object?>
                {
                    ["ref"] = ObservationRef(a), ["index"] = i,
                    ["kind"] = a.OptionId, ["after_selected"] = a.AfterSelected.ToString(),
                }).ToList(),
            };
            result["can_skip"] = alternatives.Any(a => a.OptionId.Equals("Skip", StringComparison.OrdinalIgnoreCase));
        }
        if (result["decision"]?.ToString() == "card_select" && _cardSelector.HasPending)
        {
            var candidates = _cardSelector.PendingOptions!;
            foreach (var card in candidates)
                if (!cards.Any(c => c["ref"]?.ToString() == ObservationRef(card)))
                    cards.Add(ObservationCard(card, "offer", null));
            prompt = new()
            {
                ["kind"] = "card_select", ["source"] = _observationTrigger,
                ["min_select"] = _cardSelector.PendingMinSelect,
                ["max_select"] = _cardSelector.PendingMaxSelect,
                ["candidates"] = candidates.Select((c, i) => new Dictionary<string, object?>
                {
                    ["ref"] = ObservationRef(c), ["index"] = i,
                }).ToList(),
            };
        }
        if (result["decision"]?.ToString() == "map_select")
        {
            var travelable = TravelablePoints();
            foreach (var node in travelable)
                legal.Add(LegalAction("select_map_node", new[] { MapRef(node) },
                    new() { ["col"] = (int)node.coord.col, ["row"] = (int)node.coord.row }));
            result["choices"] = travelable.Select(p => new Dictionary<string, object?>
            {
                ["col"] = (int)p.coord.col, ["row"] = (int)p.coord.row, ["type"] = p.PointType.ToString(),
            }).ToList();
        }
        if (result["decision"]?.ToString() == "combat_play" && IsPlayPhase() && pcs != null)
        {
            var targets = state!.Enemies.Where(e => e != null && e.IsAlive).ToList();
            for (int i = 0; i < pcs.Hand.Cards.Count; i++)
            {
                var card = pcs.Hand.Cards[i];
                if (card.CanPlayTargeting(null))
                    legal.Add(LegalAction("play_card", new[] { ObservationRef(card) }, new() { ["card_index"] = i }));
                for (int j = 0; j < targets.Count; j++)
                    if (card.CanPlayTargeting(targets[j]))
                        legal.Add(LegalAction("play_card", new[] { ObservationRef(card), ObservationRef(targets[j]) },
                            new() { ["card_index"] = i, ["target_index"] = j }));
            }
            legal.Add(LegalAction("end_turn", Array.Empty<string>(), new()));
            var potionList = player.Potions.ToList();
            for (int i = 0; i < potionList.Count; i++)
            {
                var potion = potionList[i];
                if (potion == null || potion.IsQueued || !player.CanUseOrRemovePotions || !player.Creature.IsAlive) continue;
                legal.Add(LegalAction("discard_potion", new[] { ObservationRef(potion) }, new() { ["potion_index"] = i }));
                if (potion.Usage.ToString() == "Automatic" || potion.Usage.ToString() == "None" || !potion.PassesCustomUsabilityCheck) continue;
                if (potion.IsValidTarget(null) || potion.IsValidTarget(player.Creature))
                    legal.Add(LegalAction("use_potion", new[] { ObservationRef(potion) }, new() { ["potion_index"] = i }));
                for (int j = 0; j < targets.Count; j++)
                    if (potion.IsValidTarget(targets[j]))
                        legal.Add(LegalAction("use_potion", new[] { ObservationRef(potion), ObservationRef(targets[j]) },
                            new() { ["potion_index"] = i, ["target_index"] = j }));
            }
        }
        if (state == null && result["decision"]?.ToString() is "map_select" or "shop" or "event_choice" or "rest_site" or "reward_screen")
        {
            var potionList = player.Potions.ToList();
            for (int i = 0; i < potionList.Count; i++)
            {
                var potion = potionList[i];
                if (potion.IsQueued || !player.CanUseOrRemovePotions || !player.Creature.IsAlive) continue;
                legal.Add(LegalAction("discard_potion", new[] { ObservationRef(potion) }, new() { ["potion_index"] = i }));
                if (potion.Usage.ToString() == "AnyTime" && potion.PassesCustomUsabilityCheck
                    && (potion.IsValidTarget(null) || potion.IsValidTarget(player.Creature)))
                    legal.Add(LegalAction("use_potion", new[] { ObservationRef(potion) }, new() { ["potion_index"] = i }));
            }
        }
        result["autospire"] = new Dictionary<string, object?>
        {
            ["schema"] = "autospire-observation-v1",
            ["character"] = player.Character.Id.ToString(),
            ["cards"] = cards,
            ["enemies"] = enemies,
            ["potions"] = potions,
            ["legal_actions"] = legal,
            ["revision"] = Guid.NewGuid().ToString("N"),
            ["effects"] = effects, ["pets"] = pets, ["relics"] = relics, ["orbs"] = orbs,
            ["orb_slots"] = pcs?.OrbQueue.Capacity,
            ["stars"] = player.Character.Id.Entry == "REGENT" || pcs?.Stars > 0
                || (pcs?.AllCards.Any(c => c.HasStarCostX || c.CurrentStarCost >= 0) ?? false) ? pcs?.Stars : null,
            ["player_turn"] = pcs?.TurnNumber,
            ["map"] = ObservationMap(),
        };
        if (result["decision"]?.ToString() == "reward_screen")
            ((Dictionary<string, object?>)result["autospire"]!)["rewards"] = ObservationRewards(legal);
        if (prompt != null)
            ((Dictionary<string, object?>)result["autospire"]!)["prompt"] = prompt;
        if (result["decision"]?.ToString() is "shop" or "event_choice" or "rest_site" or "reward_screen")
            ((Dictionary<string, object?>)result["autospire"]!)["choices"] = choices;
    }
}
