using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Bridge.Core;

/// <summary>
/// Executes legal CandidateAction descriptors against live RunManager / CombatManager.
/// Shared by Sts2Bridge.Headless and Sts2Bridge.LiveMod.
/// </summary>
public static class GameActionExecutor
{
    public static (bool Ok, string? Error) Execute(
        RunState runState,
        CandidateAction action,
        Action<Task>? pump = null)
    {
        var task = ExecuteAsync(runState, action);
        if (pump != null)
        {
            pump(task);
        }
        return task.GetAwaiter().GetResult();
    }

    public static async Task<(bool Ok, string? Error)> ExecuteAsync(RunState runState, CandidateAction action)
    {
        if (runState.Players.Count == 0)
            return (false, "RunState has no players");

        var player = runState.Players[0];
        var combat = CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;

        switch (action.Kind)
        {
            case BridgeProtocolConstants.ActionKind.PlayCard:
            {
                if (combat == null || player.PlayerCombatState == null)
                    return (false, "Not in combat");
                var pcs = player.PlayerCombatState;
                var hand = pcs.Hand.Cards;
                var cardIdx = action.OptionIndex ?? BridgeProtocolConstants.ParseTrailingIndex(action.SourceRef);
                if (cardIdx < 0 || cardIdx >= hand.Count)
                    return (false, $"Invalid hand index: {cardIdx}");
                var card = hand[cardIdx];
                if (!string.IsNullOrEmpty(action.CardId) &&
                    !string.Equals(card.Id.ToString(), action.CardId, StringComparison.Ordinal))
                    return (false, $"Card mismatch at hand:{cardIdx}: expected {action.CardId}, found {card.Id}");
                if (!card.CanPlay())
                    return (false, $"Card {card.Id} is not playable");

                Creature? target = null;
                switch (card.TargetType)
                {
                    case TargetType.AnyEnemy:
                    {
                        var (resolved, err) = ResolveEnemyTarget(combat, action.TargetRef, action.TargetId);
                        if (resolved == null) return (false, err);
                        if (!card.CanPlayTargeting(resolved))
                            return (false, $"Card {card.Id} cannot target {action.TargetRef}");
                        target = resolved;
                        break;
                    }
                    case TargetType.Osty:
                    {
                        var (resolved, err) = ResolvePetTarget(pcs, action.TargetRef, action.TargetId);
                        if (resolved == null) return (false, err);
                        if (!card.CanPlayTargeting(resolved))
                            return (false, $"Card {card.Id} cannot target {action.TargetRef}");
                        target = resolved;
                        break;
                    }
                    case TargetType.AnyAlly:
                    {
                        if (string.Equals(action.TargetRef, BridgeProtocolConstants.RefPrefix.Player, StringComparison.Ordinal))
                        {
                            target = player.Creature;
                        }
                        else
                        {
                            var (resolved, err) = ResolvePetTarget(pcs, action.TargetRef, action.TargetId);
                            if (resolved == null) return (false, err);
                            target = resolved;
                        }
                        if (!card.CanPlayTargeting(target))
                            return (false, $"Card {card.Id} cannot target {action.TargetRef}");
                        break;
                    }
                    case TargetType.AnyPlayer:
                    {
                        target = player.Creature;
                        if (!card.CanPlayTargeting(target))
                            return (false, $"Card {card.Id} cannot target player");
                        break;
                    }
                }

                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new PlayCardAction(card, target));
                return (true, null);
            }
            case BridgeProtocolConstants.ActionKind.EndTurn:
            {
                if (combat == null)
                    return (false, "Not in combat");
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                    new EndPlayerTurnAction(player, combat.RoundNumber));
                return (true, null);
            }
            case BridgeProtocolConstants.ActionKind.UsePotion:
            {
                var slot = action.PotionSlot ?? BridgeProtocolConstants.ParseTrailingIndex(action.SourceRef);
                if (slot < 0 || slot >= player.PotionSlots.Count)
                    return (false, $"Invalid potion slot: {slot}");
                var pot = player.PotionSlots[slot];
                if (pot == null)
                    return (false, $"Empty potion slot: {slot}");
                if (!string.IsNullOrEmpty(action.CardId) &&
                    !string.Equals(pot.Id.ToString(), action.CardId, StringComparison.Ordinal))
                    return (false, $"Potion mismatch at slot {slot}: expected {action.CardId}, found {pot.Id}");

                Creature? target = null;
                if (pot.TargetType == TargetType.AnyEnemy)
                {
                    if (combat == null) return (false, "Not in combat");
                    var (resolved, err) = ResolveEnemyTarget(combat, action.TargetRef, action.TargetId);
                    if (resolved == null) return (false, err);
                    target = resolved;
                }
                else if (pot.TargetType is TargetType.AnyPlayer or TargetType.AnyAlly or TargetType.Self)
                {
                    target = player.Creature;
                }

                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                    new UsePotionAction(pot, target, combat != null));
                return (true, null);
            }
            case BridgeProtocolConstants.ActionKind.DiscardPotion:
            {
                var slot = action.PotionSlot ?? BridgeProtocolConstants.ParseTrailingIndex(action.SourceRef);
                if (slot < 0 || slot >= player.PotionSlots.Count)
                    return (false, $"Invalid potion slot: {slot}");
                var pot = player.PotionSlots[slot];
                if (pot == null)
                    return (false, $"Empty potion slot: {slot}");
                if (!string.IsNullOrEmpty(action.CardId) &&
                    !string.Equals(pot.Id.ToString(), action.CardId, StringComparison.Ordinal))
                    return (false, $"Potion mismatch at slot {slot}: expected {action.CardId}, found {pot.Id}");

                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                    new DiscardPotionGameAction(player, (uint)slot, combat != null));
                return (true, null);
            }
            case BridgeProtocolConstants.ActionKind.ChooseEventOption:
            {
                if (runState.CurrentRoom is not EventRoom eventRoom)
                    return (false, "Not in an event room");
                var ev = RunManager.Instance.EventSynchronizer.GetLocalEvent() ?? eventRoom.LocalMutableEvent;
                if (ev == null || ev.IsFinished)
                    return (false, "Event is not active");
                var optIdx = action.OptionIndex ?? BridgeProtocolConstants.ParseTrailingIndex(action.SourceRef);
                if (optIdx < 0 || optIdx >= ev.CurrentOptions.Count)
                    return (false, $"Invalid event option index: {optIdx}");
                if (ev.CurrentOptions[optIdx].IsLocked)
                    return (false, $"Event option {optIdx} is locked");

                RunManager.Instance.EventSynchronizer.ChooseLocalOption(optIdx);
                await RunManager.Instance.EventSynchronizer.AwaitPendingOptionTasks();
                return (true, null);
            }
            case BridgeProtocolConstants.ActionKind.MoveToNode:
            {
                if (combat != null)
                    return (false, "Cannot move on map during combat");
                var room = runState.CurrentRoom;
                if (room != null && room is not MapRoom && !room.IsPreFinished)
                {
                    var isFinishedEvent = room is EventRoom er &&
                        (RunManager.Instance.EventSynchronizer.GetLocalEvent() ?? er.LocalMutableEvent)?.IsFinished != false;
                    if (!isFinishedEvent)
                        return (false, $"Cannot move on map while in active room: {room.RoomType}");
                }
                if (action.Coord is not { Length: 2 })
                    return (false, "Missing map coordinates");
                var coord = new MapCoord(action.Coord[0], action.Coord[1]);
                await RunManager.Instance.EnterMapCoord(coord);
                return (true, null);
            }
            default:
                return (false, $"Unsupported action kind: {action.Kind}");
        }
    }

    private static (Creature? Target, string? Error) ResolveEnemyTarget(
        CombatState combat,
        string? targetRef,
        string? expectedId)
    {
        if (string.IsNullOrEmpty(targetRef) || !targetRef.StartsWith(BridgeProtocolConstants.RefPrefix.Enemy, StringComparison.Ordinal))
            return (null, $"Invalid enemy target ref: {targetRef}");
        var enemies = (combat.HittableEnemies ?? combat.Enemies).Where(e => e.IsAlive).ToList();
        var tIdx = BridgeProtocolConstants.ParseTrailingIndex(targetRef);
        if (tIdx < 0 || tIdx >= enemies.Count)
            return (null, $"Invalid enemy target: {targetRef}");
        var enemy = enemies[tIdx];
        if (!string.IsNullOrEmpty(expectedId) &&
            !string.Equals(enemy.Monster?.Id.ToString(), expectedId, StringComparison.Ordinal))
            return (null, $"Enemy mismatch at {targetRef}: expected {expectedId}, found {enemy.Monster?.Id}");
        return (enemy, null);
    }

    private static (Creature? Target, string? Error) ResolvePetTarget(
        MegaCrit.Sts2.Core.Entities.Players.PlayerCombatState pcs,
        string? targetRef,
        string? expectedId)
    {
        if (string.IsNullOrEmpty(targetRef) || !targetRef.StartsWith(BridgeProtocolConstants.RefPrefix.Pet, StringComparison.Ordinal))
            return (null, $"Invalid pet target ref: {targetRef}");
        var pIdx = BridgeProtocolConstants.ParseTrailingIndex(targetRef);
        if (pcs.Pets == null || pIdx < 0 || pIdx >= pcs.Pets.Count)
            return (null, $"Invalid pet target: {targetRef}");
        var pet = pcs.Pets[pIdx];
        if (!pet.IsAlive)
            return (null, $"Pet target is not alive: {targetRef}");
        if (!string.IsNullOrEmpty(expectedId) &&
            !string.Equals(pet.Monster?.Id.ToString(), expectedId, StringComparison.Ordinal))
            return (null, $"Pet mismatch at {targetRef}: expected {expectedId}, found {pet.Monster?.Id}");
        return (pet, null);
    }
}
