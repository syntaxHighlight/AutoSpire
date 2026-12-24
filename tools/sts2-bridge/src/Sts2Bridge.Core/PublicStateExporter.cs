using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Bridge.Core;

/// <summary>
/// Projects live RunState / CombatState into the canonical public state JSON contract
/// shared with Rust spire_native's encode_public_frame.
/// </summary>
public static class PublicStateExporter
{
    public static PublicStatePayload Export(RunState runState, string phaseOverride = "")
    {
        var player = runState.Players[0];
        var creature = player.Creature;
        var room = runState.CurrentRoom;
        var combat = CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;
        var inCombat = combat != null && room is CombatRoom;

        var progress = new ProgressPayload(
            Character: player.Character.Id.ToString(),
            Ascension: runState.AscensionLevel,
            Act: runState.CurrentActIndex + 1,
            Floor: runState.TotalFloor,
            Hp: creature.CurrentHp,
            MaxHp: creature.MaxHp,
            Gold: player.Gold
        );

        var entities = new List<Dictionary<string, object?>>();
        var relations = new List<object[]>();
        var candidates = new List<CandidateAction>();

        // 1. Player entity
        var pcs = player.PlayerCombatState;
        entities.Add(new Dictionary<string, object?>
        {
            ["ref"] = "player",
            ["entity_type"] = "player",
            ["content_id"] = player.Character.Id.ToString(),
            ["hp"] = creature.CurrentHp,
            ["max_hp"] = creature.MaxHp,
            ["block"] = creature.Block,
            ["gold"] = player.Gold,
            ["energy"] = pcs?.Energy ?? 0,
            ["max_energy"] = pcs?.MaxEnergy ?? 0,
            ["stars"] = pcs?.Stars ?? 0,
            ["round"] = combat?.RoundNumber ?? 0,
        });

        // 2. Relics
        for (int i = 0; i < player.Relics.Count; i++)
        {
            var r = player.Relics[i];
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = $"relic:{i}",
                ["entity_type"] = "relic",
                ["content_id"] = r.Id.ToString(),
                ["counter"] = r.DisplayAmount,
            });
        }

        // 3. Potions
        for (int i = 0; i < player.PotionSlots.Count; i++)
        {
            var pot = player.PotionSlots[i];
            if (pot == null) continue;
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = $"potion:{i}",
                ["entity_type"] = "potion",
                ["content_id"] = pot.Id.ToString(),
                ["slot"] = i,
            });
        }

        // 4. Combat entities (enemies + hand/draw/discard/exhaust) and legal actions
        if (inCombat && combat != null && pcs != null)
        {
            var enemies = combat.Enemies.Where(e => e.IsAlive).ToList();
            for (int i = 0; i < enemies.Count; i++)
            {
                var e = enemies[i];
                var eref = $"enemy:{i}";
                entities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = eref,
                    ["entity_type"] = "enemy",
                    ["content_id"] = e.Monster?.Id.ToString() ?? "MONSTER.UNKNOWN",
                    ["hp"] = e.CurrentHp,
                    ["max_hp"] = e.MaxHp,
                    ["block"] = e.Block,
                    ["slot"] = i,
                });
                foreach (var p in e.Powers)
                {
                    var pref = $"power:{eref}:{p.Id}";
                    entities.Add(new Dictionary<string, object?>
                    {
                        ["ref"] = pref,
                        ["entity_type"] = "power",
                        ["content_id"] = p.Id.ToString(),
                        ["amount"] = p.Amount,
                    });
                    relations.Add([pref, eref, "power_owner"]);
                }
            }

            foreach (var p in creature.Powers)
            {
                var pref = $"power:player:{p.Id}";
                entities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = pref,
                    ["entity_type"] = "power",
                    ["content_id"] = p.Id.ToString(),
                    ["amount"] = p.Amount,
                });
                relations.Add([pref, "player", "power_owner"]);
            }

            EmitPile(entities, pcs.Hand.Cards, "hand", "hand");
            EmitPile(entities, pcs.DrawPile.Cards, "draw", "draw");
            EmitPile(entities, pcs.DiscardPile.Cards, "discard", "discard");
            EmitPile(entities, pcs.ExhaustPile.Cards, "exhaust", "exhaust");

            // Legal combat actions
            for (int i = 0; i < pcs.Hand.Cards.Count; i++)
            {
                var card = pcs.Hand.Cards[i];
                if (!card.CanPlay()) continue;
                var cref = $"hand:{i}";
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    for (int ei = 0; ei < enemies.Count; ei++)
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: "play_card",
                            Label: $"Play {card.Id} -> {enemies[ei].Monster?.Id}",
                            CardRef: cref,
                            TargetRef: $"enemy:{ei}",
                            OptionIndex: i
                        ));
                    }
                }
                else
                {
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: "play_card",
                        Label: $"Play {card.Id}",
                        CardRef: cref,
                        OptionIndex: i
                    ));
                }
            }

            candidates.Add(new CandidateAction(
                Index: candidates.Count,
                Kind: "end_turn",
                Label: "End Turn"
            ));
        }

        // 5. Deck snapshot
        var deck = new List<Dictionary<string, object?>>();
        for (int i = 0; i < player.Deck.Cards.Count; i++)
        {
            deck.Add(CardToDict(player.Deck.Cards[i], $"deck:{i}", "deck"));
        }

        // 6. Map snapshot (nodes & edges)
        Dictionary<string, object?>? mapObj = null;
        if (runState.Map != null)
        {
            var mapEntities = new List<Dictionary<string, object?>>();
            var mapRelations = new List<object[]>();
            var curCoord = runState.CurrentMapCoord;
            foreach (var pt in runState.Map.GetAllMapPoints())
            {
                var nref = $"map:{pt.coord.col},{pt.coord.row}";
                mapEntities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = nref,
                    ["entity_type"] = "map_node",
                    ["col"] = pt.coord.col,
                    ["row"] = pt.coord.row,
                    ["room_type"] = pt.PointType.ToString(),
                    ["current"] = curCoord.HasValue && curCoord.Value.Equals(pt.coord),
                });
                foreach (var child in pt.Children)
                {
                    mapRelations.Add([nref, $"map:{child.coord.col},{child.coord.row}", "map_edge"]);
                }
            }
            mapObj = new Dictionary<string, object?>
            {
                ["entities"] = mapEntities,
                ["relations"] = mapRelations,
            };

            if (!inCombat && !runState.IsGameOver)
            {
                var nextPoints = curCoord.HasValue
                    ? runState.Map.GetAllMapPoints()
                        .Where(p => p.coord.Equals(curCoord.Value))
                        .SelectMany(p => p.Children)
                    : runState.Map.GetAllMapPoints().Where(p => p.coord.row == 0);
                foreach (var next in nextPoints)
                {
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: "choose_map_node",
                        Label: $"Map ({next.coord.col},{next.coord.row}) {next.PointType}",
                        Coord: [next.coord.col, next.coord.row]
                    ));
                }
            }
        }

        var terminal = runState.IsGameOver;
        bool? victory = terminal ? creature.IsAlive : null;
        var phase = !string.IsNullOrEmpty(phaseOverride)
            ? phaseOverride
            : (terminal ? "game_over" : inCombat ? "combat" : room?.RoomType.ToString().ToLowerInvariant() ?? "map");

        return new PublicStatePayload(
            Type: terminal ? "terminal" : "decision",
            Phase: phase,
            InCombat: inCombat,
            Terminal: terminal,
            Victory: victory,
            Progress: progress,
            Entities: entities,
            Relations: relations,
            Selection: null,
            Candidates: candidates,
            Deck: deck,
            Map: mapObj
        );
    }

    private static void EmitPile(
        List<Dictionary<string, object?>> entities,
        IReadOnlyList<CardModel> cards,
        string prefix,
        string pile)
    {
        for (int i = 0; i < cards.Count; i++)
        {
            entities.Add(CardToDict(cards[i], $"{prefix}:{i}", pile));
        }
    }

    private static Dictionary<string, object?> CardToDict(CardModel card, string cardRef, string pile)
    {
        return new Dictionary<string, object?>
        {
            ["ref"] = cardRef,
            ["entity_type"] = "card",
            ["content_id"] = card.Id.ToString(),
            ["pile"] = pile,
            ["card_type"] = card.Type.ToString(),
            ["target_type"] = card.TargetType.ToString(),
            ["cost"] = card.EnergyCost.GetWithModifiers(CostModifiers.All),
            ["upgraded"] = card.IsUpgraded,
            ["upgrade_level"] = card.CurrentUpgradeLevel,
            ["playable"] = pile == "hand" && card.CanPlay(),
        };
    }
}
