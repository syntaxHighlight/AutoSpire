using System.Text.Json.Serialization;

namespace Sts2Bridge.Core;

public sealed record ProgressPayload(
    [property: JsonPropertyName("character")] string Character,
    [property: JsonPropertyName("ascension")] int Ascension,
    [property: JsonPropertyName("act")] int Act,
    [property: JsonPropertyName("floor")] int Floor,
    [property: JsonPropertyName("hp")] int Hp,
    [property: JsonPropertyName("max_hp")] int MaxHp,
    [property: JsonPropertyName("gold")] int Gold
);

public sealed record CandidateAction(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("label")] string Label,
    [property: JsonPropertyName("source_ref")] string? SourceRef = null,
    [property: JsonPropertyName("card_ref")] string? CardRef = null,
    [property: JsonPropertyName("target_ref")] string? TargetRef = null,
    [property: JsonPropertyName("map_node_ref")] string? MapNodeRef = null,
    [property: JsonPropertyName("card_id")] string? CardId = null,
    [property: JsonPropertyName("target_id")] string? TargetId = null,
    [property: JsonPropertyName("potion_slot")] int? PotionSlot = null,
    [property: JsonPropertyName("option_index")] int? OptionIndex = null,
    [property: JsonPropertyName("coord")] int[]? Coord = null
);

public sealed record PublicStatePayload(
    [property: JsonPropertyName("type")] string Type,
    [property: JsonPropertyName("phase")] string Phase,
    [property: JsonPropertyName("in_combat")] bool InCombat,
    [property: JsonPropertyName("terminal")] bool Terminal,
    [property: JsonPropertyName("victory")] bool? Victory,
    [property: JsonPropertyName("progress")] ProgressPayload Progress,
    [property: JsonPropertyName("entities")] List<Dictionary<string, object?>> Entities,
    [property: JsonPropertyName("relations")] List<object[]> Relations,
    [property: JsonPropertyName("selection")] Dictionary<string, object?>? Selection,
    [property: JsonPropertyName("candidates")] List<CandidateAction> Candidates,
    [property: JsonPropertyName("deck")] List<Dictionary<string, object?>> Deck,
    [property: JsonPropertyName("map")] Dictionary<string, object?>? Map
);
