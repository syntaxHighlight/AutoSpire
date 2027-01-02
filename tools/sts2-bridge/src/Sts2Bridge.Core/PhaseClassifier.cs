using MegaCrit.Sts2.Core.Rooms;

namespace Sts2Bridge.Core;

public enum ExportPhaseKind
{
    Terminal,
    Combat,
    Event,
    Map,
    Paused,
}

public sealed record PhaseClassification(
    ExportPhaseKind Kind,
    string Phase,
    bool Paused,
    string? PauseReason
);

/// <summary>
/// Classifies the current room/engine state into an actionable phase or an explicit paused state.
/// Unsupported or non-interactive phases never emit MAP travel candidates.
/// </summary>
internal static class PhaseClassifier
{
    public static PhaseClassification Classify(
        bool isGameOver,
        bool isChangingRooms,
        bool isActionRunning,
        bool hasCardSelector,
        bool inCombat,
        bool combatIsOverOrEnding,
        bool isPlayerTurn,
        bool combatActionsDisabled,
        RoomType? roomType,
        bool roomIsPreFinished,
        bool hasActiveEvent,
        bool eventIsFinished,
        int activeEventOptionCount,
        int unlockedEventOptionCount)
    {
        if (isGameOver)
            return new PhaseClassification(ExportPhaseKind.Terminal, "game_over", false, null);

        if (isChangingRooms)
            return new PhaseClassification(ExportPhaseKind.Paused, "transition", true, "room_transition");

        if (isActionRunning)
            return new PhaseClassification(ExportPhaseKind.Paused, inCombat ? "combat" : "transition", true, "action_executing");

        if (hasCardSelector)
            return new PhaseClassification(ExportPhaseKind.Paused, "card_select", true, "unsupported_phase:card_selection");

        if (inCombat)
        {
            if (combatIsOverOrEnding)
                return new PhaseClassification(ExportPhaseKind.Paused, "combat", true, "combat_ending");
            if (!isPlayerTurn)
                return new PhaseClassification(ExportPhaseKind.Paused, "combat", true, "enemy_turn");
            if (combatActionsDisabled)
                return new PhaseClassification(ExportPhaseKind.Paused, "combat", true, "combat_actions_disabled");
            return new PhaseClassification(ExportPhaseKind.Combat, "combat", false, null);
        }

        if (roomType is null or RoomType.Map)
            return new PhaseClassification(ExportPhaseKind.Map, "map", false, null);

        if (roomType == RoomType.Event)
        {
            if (hasActiveEvent && !eventIsFinished)
            {
                if (activeEventOptionCount <= 0)
                    return new PhaseClassification(ExportPhaseKind.Paused, "event", true, "unsupported_phase:event_pending");
                if (unlockedEventOptionCount <= 0)
                    return new PhaseClassification(ExportPhaseKind.Paused, "event", true, "unsupported_phase:event_no_unlocked_options");
                return new PhaseClassification(ExportPhaseKind.Event, "event", false, null);
            }
            if (roomIsPreFinished || eventIsFinished || !hasActiveEvent)
                return new PhaseClassification(ExportPhaseKind.Map, "map", false, null);
        }

        if (roomIsPreFinished)
            return new PhaseClassification(ExportPhaseKind.Map, "map", false, null);

        return roomType switch
        {
            RoomType.Monster or RoomType.Elite or RoomType.Boss =>
                new PhaseClassification(ExportPhaseKind.Paused, "rewards", true, "unsupported_phase:rewards"),
            RoomType.RestSite =>
                new PhaseClassification(ExportPhaseKind.Paused, "rest_site", true, "unsupported_phase:rest_site"),
            RoomType.Shop =>
                new PhaseClassification(ExportPhaseKind.Paused, "shop", true, "unsupported_phase:shop"),
            RoomType.Treasure =>
                new PhaseClassification(ExportPhaseKind.Paused, "treasure", true, "unsupported_phase:treasure"),
            _ =>
                new PhaseClassification(
                    ExportPhaseKind.Paused,
                    roomType.Value.ToString().ToLowerInvariant(),
                    true,
                    $"unsupported_phase:{roomType.Value.ToString().ToLowerInvariant()}"),
        };
    }
}
