using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;

namespace Sts2Headless;

public partial class RunSimulator
{
    private Task? _observationPickupTask;

    public Dictionary<string, object?> DebugObservationObtainRelic(string id)
    {
        if (_runState == null) return Error("No run in progress");
        if (_observationPickupTask != null && !_observationPickupTask.IsCompleted)
            return Error("A debug relic pickup is still pending");
        var model = MegaCrit.Sts2.Core.Models.ModelDb.GetById<MegaCrit.Sts2.Core.Models.RelicModel>(
            new MegaCrit.Sts2.Core.Models.ModelId("RELIC", id));
        var player = _runState.Players[0];
        _observationTrigger = model.Id.ToString();
        _observationPickupTask = Task.Run(() => MegaCrit.Sts2.Core.Commands.RelicCmd.Obtain(model.ToMutable(), player));
        for (int i = 0; i < 1000; i++)
        {
            _syncCtx.Pump();
            if (_observationPickupTask.IsCompleted)
            {
                _observationPickupTask.GetAwaiter().GetResult();
                return DetectDecisionPoint();
            }
            if (_pendingBundles != null || _cardSelector.HasPending || _cardSelector.HasPendingReward)
                return DetectDecisionPoint();
            Thread.Sleep(10);
        }
        return Error("Debug relic pickup failed to reach a decision");
    }

    private Task<bool>? _observationRewardTask;
    private Reward? _activeObservationReward;

    private Dictionary<string, object?> ObservationRewardScreen(Player player) => new()
    {
        ["type"] = "decision", ["decision"] = "reward_screen",
        ["context"] = RunContext(), ["player"] = PlayerSummary(player),
    };

    private List<Dictionary<string, object?>> ObservationRewards(List<Dictionary<string, object?>> legal)
    {
        if (_pendingRewards == null) throw new InvalidOperationException("No pending rewards");
        var entries = new List<Dictionary<string, object?>>();
        for (int i = 0; i < _pendingRewards.Count; i++)
        {
            var reward = _pendingRewards[i];
            var kind = reward switch
            {
                GoldReward => "gold", PotionReward => "potion", RelicReward => "relic", CardReward => "card",
                _ => throw new InvalidOperationException($"Unsupported reward type: {reward.GetType().Name}"),
            };
            if (!reward.IsPopulated) throw new InvalidOperationException("Unpopulated visible reward");
            var modelId = reward switch
            {
                PotionReward potion => potion.Potion!.Id.ToString(),
                RelicReward relic => relic.Relic!.Id.ToString(),
                _ => "none",
            };
            var enabled = reward is not PotionReward || reward.Player.HasOpenPotionSlots;
            var reference = ObservationRef(reward);
            entries.Add(new()
            {
                ["ref"] = reference, ["index"] = i, ["kind"] = kind,
                ["model_id"] = modelId, ["reward_type"] = kind,
                ["amount"] = reward is GoldReward gold ? gold.Amount : (int?)null,
                ["enabled"] = enabled,
            });
            if (enabled) legal.Add(LegalAction("take_reward", new[] { reference }, new() { ["reward_index"] = i }));
            legal.Add(LegalAction("skip_reward", new[] { reference }, new() { ["reward_index"] = i }));
        }
        legal.Add(LegalAction("leave_rewards", Array.Empty<string>(), new()));
        return entries;
    }

    public Dictionary<string, object?> DebugObservationRewards(int gold, string potion, string relic)
    {
        if (_pendingRewards == null || _observationRewardTask != null || _runState == null)
            return Error("Debug rewards require an idle reward screen");
        if (gold < 0) return Error("Invalid debug gold reward");
        var player = _runState.Players[0];
        foreach (var reward in _pendingRewards) reward.OnSkipped();
        _pendingRewards = new()
        {
            new GoldReward(gold, player),
            new PotionReward(ModelDb.GetById<PotionModel>(new ModelId("POTION", potion)).ToMutable(), player),
            new RelicReward(ModelDb.GetById<RelicModel>(new ModelId("RELIC", relic)).ToMutable(), player),
        };
        return ObservationRewardScreen(player);
    }

    private Dictionary<string, object?>? ExecuteRewardAction(string action, Dictionary<string, object?>? args)
    {
        if (action is not ("take_reward" or "skip_reward" or "leave_rewards")) return null;
        if (_pendingRewards == null || _observationRewardTask != null || _runState == null)
            return Error("No idle reward screen");
        if (action == "leave_rewards")
        {
            foreach (var reward in _pendingRewards) reward.OnSkipped();
            _pendingRewards = null;
            _rewardsProcessed = true;
            return DetectDecisionPoint();
        }
        if (args?.GetValueOrDefault("reward_index") is not int index || index < 0 || index >= _pendingRewards.Count)
            return Error("Invalid reward index");
        var selected = _pendingRewards[index];
        if (action == "skip_reward")
        {
            selected.OnSkipped();
            _pendingRewards.RemoveAt(index);
            return ObservationRewardScreen(_runState.Players[0]);
        }
        if (selected is PotionReward && !selected.Player.HasOpenPotionSlots) return Error("No free potion slot");
        if (selected is not (GoldReward or PotionReward or RelicReward or CardReward))
            return Error("Unsupported reward type");
        _activeObservationReward = selected;
        _observationTrigger = selected switch
        {
            RelicReward relic => relic.Relic!.Id.ToString(),
            PotionReward potion => potion.Potion!.Id.ToString(),
            _ => "take_reward",
        };
        _observationRewardTask = Task.Run(() => selected.SelectUnsynchronized());
        return WaitObservationRewardDecision();
    }

    private Dictionary<string, object?> WaitObservationRewardDecision()
    {
        for (int i = 0; i < 1000; i++)
        {
            _syncCtx.Pump();
            if (_observationRewardTask!.IsCompleted)
            {
                var selected = _activeObservationReward!;
                var success = _observationRewardTask.GetAwaiter().GetResult();
                _observationRewardTask = null;
                _activeObservationReward = null;
                _pendingCardReward = null;
                if (success) _pendingRewards!.Remove(selected);
                return DetectDecisionPoint();
            }
            if (_cardSelector.HasPendingReward || _cardSelector.HasPending || _pendingBundles != null)
                return DetectDecisionPoint();
            Thread.Sleep(10);
        }
        return Error("Native reward failed to reach a decision within 10 seconds");
    }

    private Dictionary<string, object?> AutoSpireCardRewardState(Player player)
    {
        if (_pendingCardReward == null) return Error("No pending native card reward");
        if (_observationRewardTask == null)
        {
            var reward = _pendingCardReward;
            _activeObservationReward = reward;
            _observationRewardTask = Task.Run(() => reward.SelectUnsynchronized());
        }
        return WaitObservationRewardDecision();
    }

    public Dictionary<string, object?> ExecuteObservationAction(string action, Dictionary<string, object?>? args)
    {
        var rewardAction = ExecuteRewardAction(action, args);
        if (rewardAction != null) return rewardAction;
        if (_observationRewardTask != null && action is "select_cards" or "select_bundle")
        {
            if (action == "select_cards")
            {
                if (!_cardSelector.HasPending || args?.GetValueOrDefault("indices") is not string text)
                    return Error("No pending reward card selection");
                var indices = text.Length == 0 ? Array.Empty<int>() : text.Split(',').Select(int.Parse).ToArray();
                if (indices.Distinct().Count() != indices.Length || indices.Length < _cardSelector.PendingMinSelect
                    || indices.Length > _cardSelector.PendingMaxSelect
                    || indices.Any(i => i < 0 || i >= _cardSelector.PendingOptions!.Count))
                    return Error("Invalid reward card selection");
                _cardSelector.ResolvePendingByIndices(indices);
            }
            else
            {
                var result = ExecuteAction(action, args);
                if (result.GetValueOrDefault("type")?.ToString() == "error") return result;
                if (_observationRewardTask == null) return result;
            }
            return WaitObservationRewardDecision();
        }
        var noncombat = ExecuteNoncombatAction(action, args);
        if (noncombat != null) return noncombat;
        if (action == "select_bundle" && _observationPickupTask != null)
        {
            var result = ExecuteAction(action, args);
            if (result.GetValueOrDefault("type")?.ToString() == "error") return result;
            for (int i = 0; i < 1000; i++)
            {
                _syncCtx.Pump();
                if (_observationPickupTask.IsCompleted)
                {
                    _observationPickupTask.GetAwaiter().GetResult();
                    return DetectDecisionPoint();
                }
                if (_pendingBundles != null || _cardSelector.HasPending || _cardSelector.HasPendingReward)
                    return DetectDecisionPoint();
                Thread.Sleep(10);
            }
            return Error("Bundle pickup did not resume within 10 seconds");
        }
        if (action is not ("select_card_reward" or "select_reward_alternative"))
            return ExecuteAction(action, args);
        if (!_cardSelector.HasPendingReward) return Error("No pending native card reward selection");
        var cards = _cardSelector.PendingRewardCards!;
        var alternatives = _cardSelector.PendingRewardAlternatives!;
        var key = action == "select_card_reward" ? "card_index" : "alternative_index";
        if (args == null || !args.TryGetValue(key, out var value) || value is not int index)
            return Error("Missing reward selection index");
        var count = action == "select_card_reward" ? cards.Count : alternatives.Count;
        if (index < 0 || index >= count) return Error("Invalid reward selection index");
        _cardSelector.ResolveReward(action == "select_card_reward" ? index : cards.Count + index);
        for (int i = 0; i < 1000; i++)
        {
            _syncCtx.Pump();
            if (!ReferenceEquals(cards, _cardSelector.PendingRewardCards))
            {
                WaitForActionExecutor();
                if (_noncombatTask != null) return WaitNoncombatDecision();
                return DetectDecisionPoint();
            }
            Thread.Sleep(10);
        }
        return Error("Native reward selection did not resume within 10 seconds");
    }
}
