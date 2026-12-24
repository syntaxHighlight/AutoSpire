using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Map;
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
        if (runState.Players.Count == 0)
            throw new InvalidOperationException("RunState has no players");

        var player = runState.Players[0];
        var creature = player.Creature;
        var room = runState.CurrentRoom;
        var combat = CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;
        var inCombat = combat != null && room is CombatRoom;

        var act = runState.CurrentActIndex + 1;
        var floor = runState.TotalFloor;

        var progress = new ProgressPayload(
            Character: player.Character.Id.ToString(),
            Ascension: runState.AscensionLevel,
            Act: act,
            Floor: floor,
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
            ["character"] = player.Character.Id.ToString().Replace("CHARACTER.", ""),
            ["ascension"] = runState.AscensionLevel,
            ["act"] = act,
            ["floor"] = floor,
            ["hp"] = creature.CurrentHp,
            ["max_hp"] = creature.MaxHp,
            ["block"] = creature.Block,
            ["gold"] = player.Gold,
            ["energy"] = pcs?.Energy ?? 0,
            ["max_energy"] = pcs?.MaxEnergy ?? 0,
            ["stars"] = pcs?.Stars ?? 0,
            ["round"] = combat?.RoundNumber ?? 0,
        });

        // 2. Relics (only emit counter when ShowCounter is true)
        for (int i = 0; i < player.Relics.Count; i++)
        {
            var r = player.Relics[i];
            var relicDict = new Dictionary<string, object?>
            {
                ["ref"] = $"relic:{i}",
                ["entity_type"] = "relic",
                ["content_id"] = r.Id.ToString(),
            };
            if (r.ShowCounter)
                relicDict["counter"] = r.DisplayAmount;
            entities.Add(relicDict);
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

        // 4. Combat entities (enemies, intents, powers, orbs, pets, piles) and legal actions
        List<Creature> enemies = [];
        if (inCombat && combat != null && pcs != null)
        {
            enemies = (combat.HittableEnemies ?? combat.Enemies)
                .Where(e => e.IsAlive)
                .ToList();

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
                    ["position"] = i,
                });

                EmitPowers(entities, relations, eref, e.Powers);

                var intents = e.Monster?.NextMove?.Intents;
                if (intents != null)
                {
                    for (int ii = 0; ii < intents.Count; ii++)
                    {
                        var intent = intents[ii];
                        var iref = $"intent:{eref}:{ii}";
                        entities.Add(new Dictionary<string, object?>
                        {
                            ["ref"] = iref,
                            ["entity_type"] = "intent",
                            ["intent_type"] = intent.IntentType.ToString(),
                            ["position"] = ii,
                        });
                        relations.Add([eref, iref, "intent"]);
                    }
                }
            }

            EmitPowers(entities, relations, "player", creature.Powers);

            // Orbs
            if (pcs.OrbQueue != null && (pcs.OrbQueue.Capacity > 0 || pcs.OrbQueue.Orbs.Count > 0))
            {
                entities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = "orb_slots",
                    ["entity_type"] = "orb_slots",
                    ["capacity"] = pcs.OrbQueue.Capacity,
                    ["count"] = pcs.OrbQueue.Orbs.Count,
                });
                for (int oi = 0; oi < pcs.OrbQueue.Orbs.Count; oi++)
                {
                    var orb = pcs.OrbQueue.Orbs[oi];
                    entities.Add(new Dictionary<string, object?>
                    {
                        ["ref"] = $"orb:{oi}",
                        ["entity_type"] = "orb",
                        ["content_id"] = orb.Id.ToString(),
                        ["position"] = oi,
                        ["passive"] = (double)orb.PassiveVal,
                        ["evoke"] = (double)orb.EvokeVal,
                    });
                }
            }

            // Pets / Osty
            var alivePets = new List<(int Index, Creature Pet, string Ref)>();
            if (pcs.Pets != null)
            {
                for (int pi = 0; pi < pcs.Pets.Count; pi++)
                {
                    var pet = pcs.Pets[pi];
                    if (!pet.IsAlive) continue;
                    var petRef = $"pet:{pi}";
                    alivePets.Add((pi, pet, petRef));
                    entities.Add(new Dictionary<string, object?>
                    {
                        ["ref"] = petRef,
                        ["entity_type"] = "summon",
                        ["content_id"] = pet.Monster?.Id.ToString() ?? "MONSTER.OSTY",
                        ["hp"] = pet.CurrentHp,
                        ["max_hp"] = pet.MaxHp,
                        ["block"] = pet.Block,
                        ["position"] = pi,
                    });
                    EmitPowers(entities, relations, petRef, pet.Powers);
                }
            }

            EmitPile(entities, pcs.Hand.Cards, "hand", "hand");
            EmitPile(entities, pcs.DrawPile.Cards, "draw", "draw_pile");
            EmitPile(entities, pcs.DiscardPile.Cards, "discard", "discard_pile");
            EmitPile(entities, pcs.ExhaustPile.Cards, "exhaust", "exhaust_pile");

            // Legal combat card actions
            for (int i = 0; i < pcs.Hand.Cards.Count; i++)
            {
                var card = pcs.Hand.Cards[i];
                if (!card.CanPlay()) continue;
                var cref = $"hand:{i}";
                var cardId = card.Id.ToString();
                switch (card.TargetType)
                {
                    case TargetType.AnyEnemy:
                        for (int ei = 0; ei < enemies.Count; ei++)
                        {
                            var enemy = enemies[ei];
                            if (!card.CanPlayTargeting(enemy)) continue;
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: "PLAY_CARD",
                                Label: $"Play {cardId} -> {enemy.Monster?.Id}",
                                SourceRef: cref,
                                CardRef: cref,
                                TargetRef: $"enemy:{ei}",
                                CardId: cardId,
                                TargetId: enemy.Monster?.Id.ToString(),
                                OptionIndex: i
                            ));
                        }
                        break;
                    case TargetType.Osty:
                        foreach (var (_, pet, petRef) in alivePets)
                        {
                            if (!card.CanPlayTargeting(pet)) continue;
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: "PLAY_CARD",
                                Label: $"Play {cardId} -> {pet.Monster?.Id.ToString() ?? petRef}",
                                SourceRef: cref,
                                CardRef: cref,
                                TargetRef: petRef,
                                CardId: cardId,
                                TargetId: pet.Monster?.Id.ToString(),
                                OptionIndex: i
                            ));
                        }
                        break;
                    case TargetType.AnyAlly:
                        if (card.CanPlayTargeting(creature))
                        {
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: "PLAY_CARD",
                                Label: $"Play {cardId} -> player",
                                SourceRef: cref,
                                CardRef: cref,
                                TargetRef: "player",
                                CardId: cardId,
                                OptionIndex: i
                            ));
                        }
                        foreach (var (_, pet, petRef) in alivePets)
                        {
                            if (!card.CanPlayTargeting(pet)) continue;
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: "PLAY_CARD",
                                Label: $"Play {cardId} -> {pet.Monster?.Id.ToString() ?? petRef}",
                                SourceRef: cref,
                                CardRef: cref,
                                TargetRef: petRef,
                                CardId: cardId,
                                TargetId: pet.Monster?.Id.ToString(),
                                OptionIndex: i
                            ));
                        }
                        break;
                    case TargetType.AnyPlayer:
                        if (card.CanPlayTargeting(creature))
                        {
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: "PLAY_CARD",
                                Label: $"Play {cardId} -> player",
                                SourceRef: cref,
                                CardRef: cref,
                                TargetRef: "player",
                                CardId: cardId,
                                OptionIndex: i
                            ));
                        }
                        break;
                    default:
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: "PLAY_CARD",
                            Label: $"Play {cardId}",
                            SourceRef: cref,
                            CardRef: cref,
                            CardId: cardId,
                            OptionIndex: i
                        ));
                        break;
                }
            }

            candidates.Add(new CandidateAction(
                Index: candidates.Count,
                Kind: "END_TURN",
                Label: "End Turn"
            ));
        }

        // Legal potion actions (USE_POTION / DISCARD_POTION)
        if (!runState.IsGameOver)
        {
            for (int i = 0; i < player.PotionSlots.Count; i++)
            {
                var pot = player.PotionSlots[i];
                if (pot == null || pot.IsQueued) continue;
                var pref = $"potion:{i}";
                var potId = pot.Id.ToString();

                var canUseNow = pot.PassesCustomUsabilityCheck &&
                    (pot.Usage == PotionUsage.AnyTime || (inCombat && pot.Usage == PotionUsage.CombatOnly));

                if (canUseNow)
                {
                    if (pot.TargetType == TargetType.AnyEnemy)
                    {
                        if (inCombat)
                        {
                            for (int ei = 0; ei < enemies.Count; ei++)
                            {
                                var enemy = enemies[ei];
                                if (!pot.IsValidTarget(enemy)) continue;
                                candidates.Add(new CandidateAction(
                                    Index: candidates.Count,
                                    Kind: "USE_POTION",
                                    Label: $"Use {potId} -> {enemy.Monster?.Id}",
                                    SourceRef: pref,
                                    TargetRef: $"enemy:{ei}",
                                    CardId: potId,
                                    TargetId: enemy.Monster?.Id.ToString(),
                                    PotionSlot: i
                                ));
                            }
                        }
                    }
                    else if (pot.TargetType is TargetType.AnyPlayer or TargetType.AnyAlly or TargetType.Self)
                    {
                        if (pot.IsValidTarget(creature))
                        {
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: "USE_POTION",
                                Label: $"Use {potId}",
                                SourceRef: pref,
                                TargetRef: "player",
                                CardId: potId,
                                PotionSlot: i
                            ));
                        }
                    }
                    else
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: "USE_POTION",
                            Label: $"Use {potId}",
                            SourceRef: pref,
                            CardId: potId,
                            PotionSlot: i
                        ));
                    }
                }

                candidates.Add(new CandidateAction(
                    Index: candidates.Count,
                    Kind: "DISCARD_POTION",
                    Label: $"Discard {potId}",
                    SourceRef: pref,
                    CardId: potId,
                    PotionSlot: i
                ));
            }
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
            var curPoint = curCoord.HasValue
                ? runState.Map.GetPoint(curCoord.Value)
                : runState.Map.StartingMapPoint;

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
                    mapRelations.Add([nref, $"map:{child.coord.col},{child.coord.row}", "map_child"]);
                }
            }

            if (curPoint != null)
            {
                var curRef = $"map:{curPoint.coord.col},{curPoint.coord.row}";
                mapRelations.Add(["player", curRef, "map_origin"]);
            }

            mapObj = new Dictionary<string, object?>
            {
                ["entities"] = mapEntities,
                ["relations"] = mapRelations,
            };

            if (!inCombat && !runState.IsGameOver)
            {
                IEnumerable<MapPoint> nextPoints;
                if (curCoord.HasValue)
                {
                    var pt = runState.Map.GetPoint(curCoord.Value);
                    nextPoints = pt != null ? pt.Children : [];
                }
                else if (runState.Map.StartingMapPoint is { Children.Count: > 0 } startPt)
                {
                    nextPoints = startPt.Children;
                }
                else
                {
                    nextPoints = runState.Map.GetPointsInRow(0);
                }

                foreach (var next in nextPoints)
                {
                    var nref = $"map:{next.coord.col},{next.coord.row}";
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: "MOVE_TO_NODE",
                        Label: $"Map ({next.coord.col},{next.coord.row}) {next.PointType}",
                        MapNodeRef: nref,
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

    private static void EmitPowers(
        List<Dictionary<string, object?>> entities,
        List<object[]> relations,
        string ownerRef,
        IReadOnlyList<PowerModel> powers)
    {
        for (int idx = 0; idx < powers.Count; idx++)
        {
            var p = powers[idx];
            var pref = $"power:{ownerRef}:{p.Id}:{idx}";
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = pref,
                ["entity_type"] = "power",
                ["content_id"] = p.Id.ToString(),
                ["stacks"] = p.Amount,
            });
            relations.Add([ownerRef, pref, "power"]);
        }
    }

    private static void EmitPile(
        List<Dictionary<string, object?>> entities,
        IReadOnlyList<CardModel> cards,
        string prefix,
        string zone)
    {
        for (int i = 0; i < cards.Count; i++)
        {
            entities.Add(CardToDict(cards[i], $"{prefix}:{i}", zone));
        }
    }

    private static Dictionary<string, object?> CardToDict(CardModel card, string cardRef, string zone)
    {
        return new Dictionary<string, object?>
        {
            ["ref"] = cardRef,
            ["entity_type"] = "card",
            ["content_id"] = card.Id.ToString(),
            ["zone"] = zone,
            ["card_type"] = card.Type.ToString(),
            ["target_type"] = card.TargetType.ToString(),
            ["cost"] = card.EnergyCost.GetWithModifiers(CostModifiers.All),
            ["upgraded"] = card.IsUpgraded,
            ["upgrade_level"] = card.CurrentUpgradeLevel,
            ["playable"] = zone == "hand" && card.CanPlay(),
        };
    }
}
