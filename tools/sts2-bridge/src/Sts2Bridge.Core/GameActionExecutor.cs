using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Bridge.Core;

/// <summary>
/// Executes legal CandidateAction descriptors against live RunManager / CombatManager.
/// Shared by Sts2Bridge.Headless and Sts2Bridge.LiveMod.
/// </summary>
public static class GameActionExecutor
{
    public static (bool Ok, string? Error) Execute(RunState runState, CandidateAction action) =>
        ExecuteAsync(runState, action).GetAwaiter().GetResult();

    public static async Task<(bool Ok, string? Error)> ExecuteAsync(RunState runState, CandidateAction action)
    {
        var player = runState.Players[0];
        var combat = CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;

        switch (action.Kind)
        {
            case "play_card":
            {
                if (combat == null || player.PlayerCombatState == null)
                    return (false, "Not in combat");
                var hand = player.PlayerCombatState.Hand.Cards;
                var cardIdx = action.OptionIndex ?? -1;
                if (cardIdx < 0 || cardIdx >= hand.Count)
                    return (false, $"Invalid hand index: {cardIdx}");
                var card = hand[cardIdx];
                if (!card.CanPlay())
                    return (false, $"Card {card.Id} is not playable");

                MegaCrit.Sts2.Core.Entities.Creatures.Creature? target = null;
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    var enemies = combat.Enemies.Where(e => e.IsAlive).ToList();
                    var tIdx = ParseTrailingIndex(action.TargetRef);
                    if (tIdx < 0 || tIdx >= enemies.Count)
                        return (false, $"Invalid enemy target: {action.TargetRef}");
                    target = enemies[tIdx];
                }
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new PlayCardAction(card, target));
                return (true, null);
            }
            case "end_turn":
            {
                if (combat == null)
                    return (false, "Not in combat");
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                    new EndPlayerTurnAction(player, combat.RoundNumber));
                return (true, null);
            }
            case "choose_map_node":
            {
                if (action.Coord is not { Length: 2 })
                    return (false, "Missing map coordinates");
                var coord = new MapCoord { col = (byte)action.Coord[0], row = (byte)action.Coord[1] };
                await RunManager.Instance.EnterMapCoord(coord);
                return (true, null);
            }
            default:
                return (false, $"Unsupported action kind: {action.Kind}");
        }
    }

    private static int ParseTrailingIndex(string? r)
    {
        if (string.IsNullOrEmpty(r)) return -1;
        var sep = r.LastIndexOf(':');
        return sep >= 0 && int.TryParse(r[(sep + 1)..], out var idx) ? idx : -1;
    }
}
