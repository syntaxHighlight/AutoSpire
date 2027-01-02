namespace Sts2Bridge.Core;

/// <summary>
/// Canonical string constants and reference-parsing helpers shared across
/// state projection, candidate generation, and live action execution.
/// </summary>
public static class BridgeProtocolConstants
{
    public static class ActionKind
    {
        public const string PlayCard = "PLAY_CARD";
        public const string EndTurn = "END_TURN";
        public const string UsePotion = "USE_POTION";
        public const string DiscardPotion = "DISCARD_POTION";
        public const string ChooseEventOption = "CHOOSE_EVENT_OPTION";
        public const string MoveToNode = "MOVE_TO_NODE";
    }

    public static class EntityType
    {
        public const string Player = "player";
        public const string Relic = "relic";
        public const string Potion = "potion";
        public const string Enemy = "enemy";
        public const string Intent = "intent";
        public const string PreviousIntent = "previous_intent";
        public const string Power = "power";
        public const string OrbSlots = "orb_slots";
        public const string Orb = "orb";
        public const string Summon = "summon";
        public const string Card = "card";
        public const string Event = "event";
        public const string EventOption = "event_option";
        public const string HistoryRule = "history_rule";
        public const string MapNode = "map_node";
        public const string MapSummary = "map_summary";
    }

    public static class RelationKind
    {
        public const string Relic = "relic";
        public const string Potion = "potion";
        public const string Intent = "intent";
        public const string Power = "power";
        public const string Orb = "orb";
        public const string Pet = "pet";
        public const string MapChild = "map_child";
        public const string MapOrigin = "map_origin";
    }

    public static class RefPrefix
    {
        public const string Player = "player";
        public const string Relic = "relic:";
        public const string Potion = "potion:";
        public const string Enemy = "enemy:";
        public const string Intent = "intent:";
        public const string Power = "power:";
        public const string Orb = "orb:";
        public const string OrbSlots = "orb_slots";
        public const string Pet = "pet:";
        public const string Hand = "hand:";
        public const string Draw = "draw:";
        public const string Discard = "discard:";
        public const string Exhaust = "exhaust:";
        public const string Deck = "deck:";
        public const string Event = "event";
        public const string Option = "option:";
        public const string Map = "map:";
        public const string MapSummary = "map_summary";
    }

    public static int ParseTrailingIndex(string? reference)
    {
        if (string.IsNullOrEmpty(reference)) return -1;
        var sep = reference.LastIndexOf(':');
        return sep >= 0 && int.TryParse(reference[(sep + 1)..], out var idx) ? idx : -1;
    }
}
