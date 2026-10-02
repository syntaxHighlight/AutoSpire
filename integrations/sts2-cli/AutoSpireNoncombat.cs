using System.Globalization;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

public partial class RunSimulator
{
    private Task<bool>? _noncombatTask;

    private Dictionary<string, object?> WaitNoncombatDecision()
    {
        for (int i = 0; i < 1000; i++)
        {
            _syncCtx.Pump();
            if (_noncombatTask!.IsCompleted)
            {
                _noncombatTask.GetAwaiter().GetResult();
                _noncombatTask = null;
                return DetectDecisionPoint();
            }
            if (_cardSelector.HasPending || _cardSelector.HasPendingReward || _pendingBundles != null)
                return DetectDecisionPoint();
            Thread.Sleep(10);
        }
        return Error("Noncombat operation failed to reach a decision within 10 seconds");
    }

    private Dictionary<string, object?>? ExecuteNoncombatAction(string action, Dictionary<string, object?>? args)
    {
        if (_runState == null) return null;
        if (_noncombatTask != null && action == "select_cards")
        {
            if (!_cardSelector.HasPending || args?.GetValueOrDefault("indices") is not string text)
                return Error("No pending noncombat card selection");
            var indices = text.Length == 0 ? Array.Empty<int>() : text.Split(',').Select(int.Parse).ToArray();
            if (indices.Distinct().Count() != indices.Length || indices.Length < _cardSelector.PendingMinSelect
                || indices.Length > _cardSelector.PendingMaxSelect
                || indices.Any(i => i < 0 || i >= _cardSelector.PendingOptions!.Count))
                return Error("Invalid noncombat selection indices");
            _cardSelector.ResolvePendingByIndices(indices);
            return WaitNoncombatDecision();
        }
        if (_noncombatTask != null && action == "select_bundle")
        {
            var result = ExecuteAction(action, args);
            return result.GetValueOrDefault("type")?.ToString() == "error" ? result : WaitNoncombatDecision();
        }
        if (action == "choose_option")
        {
            if (_noncombatTask != null) return Error("An operation is already pending");
            if (args?.GetValueOrDefault("option_index") is not int index || index < 0)
                return Error("Invalid option index");
            if (_runState.CurrentRoom is RestSiteRoom rest)
            {
                if (index >= rest.Options.Count || !rest.Options[index].IsEnabled) return Error("Disabled rest option");
                _noncombatTask = Task.Run(() => RunManager.Instance.RestSiteSynchronizer.ChooseLocalOption(index));
            }
            else if (_runState.CurrentRoom is EventRoom)
            {
                var ev = RunManager.Instance.EventSynchronizer.GetLocalEvent()!;
                if (index >= ev.CurrentOptions.Count || ev.CurrentOptions[index].IsLocked) return Error("Locked event option");
                var option = ev.CurrentOptions[index];
                _observationTrigger = option.TextKey ?? "choose_option";
                _noncombatTask = Task.Run(async () => { await option.Chosen(); return true; });
            }
            else return Error("No visible option decision");
            return WaitNoncombatDecision();
        }
        if (action is "buy_card" or "buy_relic" or "buy_potion" or "remove_card")
        {
            if (_noncombatTask != null || _runState.CurrentRoom is not MerchantRoom shop)
                return Error("No available shop operation");
            var inventory = shop.GetLocalInventory();
            MerchantEntry? entry = null;
            if (action == "remove_card") entry = inventory.CardRemovalEntry;
            else
            {
                var key = action == "buy_card" ? "card_index" : action == "buy_relic" ? "relic_index" : "potion_index";
                if (args?.GetValueOrDefault(key) is not int index || index < 0) return Error("Invalid shop index");
                var entries = action == "buy_card" ? inventory.CharacterCardEntries.Concat(inventory.ColorlessCardEntries).Cast<MerchantEntry>().ToList()
                    : action == "buy_relic" ? inventory.RelicEntries.Cast<MerchantEntry>().ToList()
                    : inventory.PotionEntries.Cast<MerchantEntry>().ToList();
                if (index >= entries.Count) return Error("Shop index outside inventory");
                entry = entries[index];
            }
            if (entry == null || !entry.IsStocked || !entry.EnoughGold) return Error("Unavailable shop entry");
            if (action == "buy_potion" && !_runState.Players[0].HasOpenPotionSlots) return Error("No free potion slot");
            _noncombatTask = Task.Run(async () =>
            {
                var success = await entry.OnTryPurchaseWrapper(inventory);
                // The graphical merchant normally marks this through NMerchantInventory.
                if (success && action == "remove_card") inventory.CardRemovalEntry.SetUsed();
                return success;
            });
            return WaitNoncombatDecision();
        }
        return null;
    }

    private List<Dictionary<string, object?>> ObservationChoices(
        string phase, List<Dictionary<string, object?>> cards, List<Dictionary<string, object?>> legal)
    {
        var choices = new List<Dictionary<string, object?>>();
        var player = _runState!.Players[0];
        var choiceContext = phase;
        void Add(object identity, string kind, string action, string? argument, int index,
            bool enabled, int? price = null, string? card = null,
            Dictionary<string, string>? stats = null)
        {
            var reference = ObservationRef(identity);
            choices.Add(new()
            {
                ["ref"] = reference, ["kind"] = kind, ["action"] = action,
                ["context"] = choiceContext,
                ["argument"] = argument, ["index"] = index, ["enabled"] = enabled,
                ["price"] = price, ["card"] = card, ["stats"] = stats ?? new(),
            });
            if (enabled)
                legal.Add(LegalAction(action, new[] { reference },
                    argument == null ? new() : new() { [argument] = index }));
        }
        if (phase == "event_choice")
        {
            var ev = RunManager.Instance.EventSynchronizer.GetLocalEvent()!;
            choiceContext = ev.Id + ":" + ev.Description?.LocEntryKey;
            for (int i = 0; i < ev.CurrentOptions.Count; i++)
            {
                var option = ev.CurrentOptions[i];
                var stats = new Dictionary<string, string>();
                // Only expose dynamic values referenced by the currently visible description.
                var visible = option.Description == null ? "" : _loc.Bilingual(option.Description.LocTable, option.Description.LocEntryKey);
                visible += ev.Description == null ? "" : _loc.Bilingual(ev.Description.LocTable, ev.Description.LocEntryKey);
                foreach (var variable in ev.DynamicVars.Values)
                    if (Regex.IsMatch(visible, @"\{" + Regex.Escape(variable.Name) + @"(?:[}:\.])"))
                        stats[variable.Name.ToLowerInvariant()] = variable.BaseValue.ToString(CultureInfo.InvariantCulture);
                if (option.Description != null)
                    foreach (var (name, value) in option.Description.Variables)
                    {
                        if (!Regex.IsMatch(visible, @"\{" + Regex.Escape(name) + @"(?:[}:\.])")) continue;
                        if (value is decimal number) stats[name.ToLowerInvariant()] = number.ToString(CultureInfo.InvariantCulture);
                        else if (value is int integer) stats[name.ToLowerInvariant()] = integer.ToString(CultureInfo.InvariantCulture);
                        else if (value is DynamicVar variable) stats[name.ToLowerInvariant()] = variable.BaseValue.ToString(CultureInfo.InvariantCulture);
                        else if (value is bool boolean) stats[name.ToLowerInvariant()] = boolean ? "1" : "0";
                    }
                Add(option, option.TextKey ?? throw new InvalidOperationException("Event option lacks semantic key"),
                    "choose_option", "option_index", i, !option.IsLocked, stats: stats);
            }
        }
        if (phase == "rest_site" && _runState.CurrentRoom is RestSiteRoom rest)
            for (int i = 0; i < rest.Options.Count; i++)
            {
                var option = rest.Options[i];
                var stats = new Dictionary<string, string>();
                foreach (var (name, value) in option.Description.Variables)
                    if (value is decimal number) stats[name.ToLowerInvariant()] = number.ToString(CultureInfo.InvariantCulture);
                    else if (value is int integer) stats[name.ToLowerInvariant()] = integer.ToString(CultureInfo.InvariantCulture);
                    else if (value is DynamicVar variable) stats[name.ToLowerInvariant()] = variable.BaseValue.ToString(CultureInfo.InvariantCulture);
                Add(option, option.OptionId, "choose_option", "option_index", i, option.IsEnabled, stats: stats);
            }
        if (phase == "shop" && _runState.CurrentRoom is MerchantRoom shop)
        {
            var inventory = shop.GetLocalInventory();
            var cardEntries = inventory.CharacterCardEntries.Concat(inventory.ColorlessCardEntries).ToList();
            for (int i = 0; i < cardEntries.Count; i++)
            {
                var entry = cardEntries[i];
                var card = entry.CreationResult?.Card;
                if (card == null || !entry.IsStocked) continue;
                if (!cards.Any(c => c["ref"]?.ToString() == ObservationRef(card)))
                    cards.Add(ObservationCard(card, "offer", null));
                Add(entry, card.Id.ToString(), "buy_card", "card_index", i,
                    entry.EnoughGold, entry.Cost, ObservationRef(card));
            }
            for (int i = 0; i < inventory.RelicEntries.Count; i++)
            {
                var entry = inventory.RelicEntries[i];
                if (!entry.IsStocked) continue;
                Add(entry, entry.Model.Id.ToString(), "buy_relic", "relic_index", i,
                    entry.EnoughGold, entry.Cost, stats: entry.Model.DynamicVars.Values.ToDictionary(v => v.Name.ToLowerInvariant(), v => v.BaseValue.ToString(CultureInfo.InvariantCulture)));
            }
            for (int i = 0; i < inventory.PotionEntries.Count; i++)
            {
                var entry = inventory.PotionEntries[i];
                if (!entry.IsStocked) continue;
                Add(entry, entry.Model.Id.ToString(), "buy_potion", "potion_index", i,
                    entry.EnoughGold && player.HasOpenPotionSlots, entry.Cost,
                    stats: entry.Model.DynamicVars.Values.ToDictionary(v => v.Name.ToLowerInvariant(), v => v.BaseValue.ToString(CultureInfo.InvariantCulture)));
            }
            var removal = inventory.CardRemovalEntry;
            if (removal != null)
                Add(removal, "remove_card", "remove_card", null, 0,
                    removal.IsStocked && removal.EnoughGold && player.Deck.Cards.Any(c => c.IsRemovable), removal.Cost);
            Add(shop, "leave_room", "leave_room", null, 0, true);
        }
        return choices;
    }
}
