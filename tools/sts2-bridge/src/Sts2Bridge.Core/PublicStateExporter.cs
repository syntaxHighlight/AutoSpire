using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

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
/// Projects live RunState / CombatState into the canonical public state JSON contract
/// shared with Rust spire_native's encode_public_frame.
/// </summary>
public static class PublicStateExporter
{
    /// <summary>
    /// Classifies the current room/engine state into an actionable phase or an explicit paused state.
    /// Unsupported or non-interactive phases never emit MAP travel candidates.
    /// </summary>
    public static PhaseClassification ClassifyPhase(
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

    public static PublicStatePayload Export(RunState runState, string phaseOverride = "")
    {
        if (runState.Players.Count == 0)
            throw new InvalidOperationException("RunState has no players");

        var player = runState.Players[0];
        var creature = player.Creature;
        var room = runState.CurrentRoom;
        var combat = CombatManager.Instance.IsInProgress ? CombatManager.Instance.DebugOnlyGetState() : null;
        var inCombat = combat != null && room is CombatRoom;

        EventModel? activeEvent = null;
        if (room is EventRoom eventRoom)
        {
            activeEvent = RunManager.Instance.EventSynchronizer.GetLocalEvent() ?? eventRoom.LocalMutableEvent;
        }

        var eventOptCount = activeEvent?.CurrentOptions.Count ?? 0;
        var unlockedEventOptCount = activeEvent == null
            ? 0
            : activeEvent.CurrentOptions.Count(o => !o.IsLocked);

        var classification = ClassifyPhase(
            isGameOver: runState.IsGameOver,
            isChangingRooms: RunManager.Instance.IsChangingRooms,
            isActionRunning: RunManager.Instance.ActionExecutor?.IsRunning == true,
            hasCardSelector: RunManager.Instance.CardSelectorStack?.LocalSelector != null,
            inCombat: inCombat && combat != null && player.PlayerCombatState != null,
            combatIsOverOrEnding: CombatManager.Instance.IsOverOrEnding,
            isPlayerTurn: combat != null
                && combat.CurrentSide == CombatSide.Player
                && CombatManager.Instance.IsPartOfPlayerTurn(player),
            combatActionsDisabled: CombatManager.Instance.PlayerActionsDisabled,
            roomType: room?.RoomType,
            roomIsPreFinished: room?.IsPreFinished ?? false,
            hasActiveEvent: activeEvent != null,
            eventIsFinished: activeEvent?.IsFinished ?? false,
            activeEventOptionCount: eventOptCount,
            unlockedEventOptionCount: unlockedEventOptCount
        );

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
            var rref = $"relic:{i}";
            var relicDict = new Dictionary<string, object?>
            {
                ["ref"] = rref,
                ["entity_type"] = "relic",
                ["content_id"] = r.Id.ToString(),
            };
            if (r.ShowCounter)
                relicDict["counter"] = r.DisplayAmount;
            entities.Add(relicDict);
            relations.Add(["player", rref, "relic"]);
        }

        // 3. Potions
        for (int i = 0; i < player.PotionSlots.Count; i++)
        {
            var pot = player.PotionSlots[i];
            if (pot == null) continue;
            var pref = $"potion:{i}";
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = pref,
                ["entity_type"] = "potion",
                ["content_id"] = pot.Id.ToString(),
                ["target_type"] = pot.TargetType.ToString(),
                ["slot"] = i,
            });
            relations.Add(["player", pref, "potion"]);
        }

        // 4. Combat entities (enemies, intents, powers, orbs, pets, piles)
        List<Creature> enemies = [];
        var alivePets = new List<(int Index, Creature Pet, string Ref)>();
        if (inCombat && combat != null && pcs != null)
        {
            enemies = (combat.HittableEnemies ?? combat.Enemies)
                .Where(e => e.IsAlive)
                .ToList();

            var intentTargets = combat.PlayerCreatures.Count > 0
                ? combat.PlayerCreatures
                : [creature];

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
                    ["known"] = true,
                });

                EmitPowers(entities, relations, eref, e.Powers);

                var intents = e.Monster?.NextMove?.Intents;
                if (intents != null)
                {
                    for (int ii = 0; ii < intents.Count; ii++)
                    {
                        var intent = intents[ii];
                        var iref = $"intent:{eref}:{ii}";
                        var intentDict = new Dictionary<string, object?>
                        {
                            ["ref"] = iref,
                            ["entity_type"] = "intent",
                            ["intent"] = intent.IntentType.ToString(),
                            ["position"] = ii,
                        };
                        if (intent is AttackIntent attackIntent)
                        {
                            try
                            {
                                var single = attackIntent.GetSingleDamage(intentTargets, e);
                                var hits = Math.Max(1, attackIntent.Repeats);
                                var total = attackIntent.GetTotalDamage(intentTargets, e);
                                intentDict["damage"] = single;
                                intentDict["hits"] = hits;
                                intentDict["total_damage"] = total;
                            }
                            catch (Exception)
                            {
                                // Leave numeric damage absent if dynamic calculation fails.
                            }
                        }
                        entities.Add(intentDict);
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
                    var oref = $"orb:{oi}";
                    entities.Add(new Dictionary<string, object?>
                    {
                        ["ref"] = oref,
                        ["entity_type"] = "orb",
                        ["content_id"] = orb.Id.ToString(),
                        ["position"] = oi,
                        ["stats"] = new Dictionary<string, object?>
                        {
                            ["passive"] = (double)orb.PassiveVal,
                            ["evoke"] = (double)orb.EvokeVal,
                        },
                    });
                    relations.Add(["player", oref, "orb"]);
                }
            }

            // Pets / Osty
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
                        ["known"] = true,
                    });
                    relations.Add(["player", petRef, "pet"]);
                    EmitPowers(entities, relations, petRef, pet.Powers);
                }
            }

            EmitPile(entities, pcs.Hand.Cards, "hand", "hand");
            EmitPile(entities, pcs.DrawPile.Cards, "draw", "draw_pile");
            EmitPile(entities, pcs.DiscardPile.Cards, "discard", "discard_pile");
            EmitPile(entities, pcs.ExhaustPile.Cards, "exhaust", "exhaust_pile");
        }

        // 5. Event entities when an event is active
        if (activeEvent != null && !activeEvent.IsFinished)
        {
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = "event",
                ["entity_type"] = "event",
                ["content_id"] = activeEvent.Id.ToString(),
            });
            for (int oi = 0; oi < activeEvent.CurrentOptions.Count; oi++)
            {
                var opt = activeEvent.CurrentOptions[oi];
                entities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = $"option:{oi}",
                    ["entity_type"] = "event_option",
                    ["content_id"] = opt.TextKey,
                    ["enabled"] = !opt.IsLocked,
                    ["position"] = oi,
                });
            }
        }

        // 6. Deck snapshot
        var deck = new List<Dictionary<string, object?>>();
        for (int i = 0; i < player.Deck.Cards.Count; i++)
        {
            deck.Add(CardToDict(player.Deck.Cards[i], $"deck:{i}", "deck"));
        }

        // 7. Map snapshot (aligned with training schema: content_id, floor, col, current, visited)
        Dictionary<string, object?>? mapObj = null;
        if (runState.Map != null)
        {
            var mapEntities = new List<Dictionary<string, object?>>();
            var mapRelations = new List<object[]>();
            var curCoord = runState.CurrentMapCoord;
            var curPoint = curCoord.HasValue
                ? runState.Map.GetPoint(curCoord.Value)
                : runState.Map.StartingMapPoint;
            var visitedSet = runState.VisitedMapCoords != null
                ? new HashSet<MapCoord>(runState.VisitedMapCoords)
                : [];

            var orderedPoints = new List<MapPoint>();
            var seenCoords = new HashSet<MapCoord>();
            void AddPoint(MapPoint? p)
            {
                if (p == null) return;
                if (seenCoords.Add(p.coord))
                    orderedPoints.Add(p);
            }
            AddPoint(runState.Map.StartingMapPoint);
            foreach (var pt in runState.Map.GetAllMapPoints())
                AddPoint(pt);
            AddPoint(runState.Map.BossMapPoint);
            AddPoint(runState.Map.SecondBossMapPoint);
            for (int idx = 0; idx < orderedPoints.Count; idx++)
            {
                foreach (var child in orderedPoints[idx].Children)
                    AddPoint(child);
            }

            foreach (var pt in orderedPoints)
            {
                var nref = MapNodeRef(pt.coord);
                mapEntities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = nref,
                    ["entity_type"] = "map_node",
                    ["content_id"] = pt.PointType.ToString(),
                    ["floor"] = pt.coord.row,
                    ["col"] = pt.coord.col,
                    ["current"] = curCoord.HasValue && curCoord.Value.Equals(pt.coord),
                    ["visited"] = visitedSet.Contains(pt.coord),
                });
                foreach (var child in pt.Children)
                {
                    mapRelations.Add([nref, MapNodeRef(child.coord), "map_child"]);
                }
            }

            if (curPoint != null)
            {
                mapRelations.Add(["player", MapNodeRef(curPoint.coord), "map_origin"]);
            }

            mapObj = new Dictionary<string, object?>
            {
                ["entities"] = mapEntities,
                ["relations"] = mapRelations,
            };
        }

        // 8. Emit legal candidates strictly matching the current actionable phase
        var paused = classification.Paused;
        var pauseReason = classification.PauseReason;

        switch (classification.Kind)
        {
            case ExportPhaseKind.Combat when combat != null && pcs != null:
                EmitCombatCardCandidates(candidates, pcs, creature, enemies, alivePets);
                candidates.Add(new CandidateAction(
                    Index: candidates.Count,
                    Kind: "END_TURN",
                    Label: "End Turn"
                ));
                EmitPotionCandidates(candidates, player, creature, enemies, inCombat: true);
                break;

            case ExportPhaseKind.Event when activeEvent != null:
                for (int oi = 0; oi < activeEvent.CurrentOptions.Count; oi++)
                {
                    var opt = activeEvent.CurrentOptions[oi];
                    if (opt.IsLocked) continue;
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: "CHOOSE_EVENT_OPTION",
                        Label: $"Event option {oi}: {opt.TextKey}",
                        SourceRef: $"option:{oi}",
                        OptionIndex: oi
                    ));
                }
                EmitPotionCandidates(candidates, player, creature, enemies, inCombat: false);
                break;

            case ExportPhaseKind.Map:
                EmitMapMoveCandidates(candidates, runState);
                if (candidates.Count == 0)
                {
                    paused = true;
                    pauseReason = "no_reachable_map_nodes";
                }
                else
                {
                    EmitPotionCandidates(candidates, player, creature, enemies, inCombat: false);
                }
                break;

            case ExportPhaseKind.Terminal:
            case ExportPhaseKind.Paused:
                break;
        }

        var terminal = runState.IsGameOver;
        bool? victory = terminal ? creature.IsAlive : null;
        var phase = !string.IsNullOrEmpty(phaseOverride)
            ? phaseOverride
            : classification.Phase;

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
            Map: mapObj,
            Paused: paused,
            PauseReason: pauseReason
        );
    }

    private static string MapNodeRef(MapCoord coord) => $"map:{coord.col}:{coord.row}";

    private static void EmitCombatCardCandidates(
        List<CandidateAction> candidates,
        PlayerCombatState pcs,
        Creature playerCreature,
        List<Creature> enemies,
        List<(int Index, Creature Pet, string Ref)> alivePets)
    {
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
                            TargetRef: petRef,
                            CardId: cardId,
                            TargetId: pet.Monster?.Id.ToString(),
                            OptionIndex: i
                        ));
                    }
                    break;
                case TargetType.AnyAlly:
                    if (card.CanPlayTargeting(playerCreature))
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: "PLAY_CARD",
                            Label: $"Play {cardId} -> player",
                            SourceRef: cref,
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
                            TargetRef: petRef,
                            CardId: cardId,
                            TargetId: pet.Monster?.Id.ToString(),
                            OptionIndex: i
                        ));
                    }
                    break;
                case TargetType.AnyPlayer:
                    if (card.CanPlayTargeting(playerCreature))
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: "PLAY_CARD",
                            Label: $"Play {cardId} -> player",
                            SourceRef: cref,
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
                        CardId: cardId,
                        OptionIndex: i
                    ));
                    break;
            }
        }
    }

    private static void EmitPotionCandidates(
        List<CandidateAction> candidates,
        Player player,
        Creature playerCreature,
        List<Creature> enemies,
        bool inCombat)
    {
        for (int i = 0; i < player.PotionSlots.Count; i++)
        {
            var pot = player.PotionSlots[i];
            if (pot == null || pot.IsQueued) continue;
            var pref = $"potion:{i}";
            var potId = pot.Id.ToString();

            var canUseNow = !RunManager.Instance.IsPotionUseLocked &&
                pot.PassesCustomUsabilityCheck &&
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
                    if (pot.IsValidTarget(playerCreature))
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

    public static IReadOnlyList<MapPoint> GetLegalNextMapPoints(
        ActMap map,
        MapCoord? curCoord,
        bool allowFreeTravel)
    {
        IEnumerable<MapPoint> nextPoints;
        if (curCoord.HasValue)
        {
            var pt = map.GetPoint(curCoord.Value);
            var children = pt != null ? pt.Children : [];
            if (allowFreeTravel)
            {
                var nextRow = map.GetPointsInRow(curCoord.Value.row + 1).ToList();
                if (nextRow.Count > 0)
                {
                    nextRow.Sort((a, b) => a.coord.col.CompareTo(b.coord.col));
                    return nextRow;
                }
            }
            nextPoints = children;
        }
        else if (map.StartingMapPoint is { Children.Count: > 0 } startPt)
        {
            nextPoints = startPt.Children;
        }
        else
        {
            nextPoints = map.GetPointsInRow(0);
        }

        var result = new List<MapPoint>();
        var seen = new HashSet<MapCoord>();
        foreach (var p in nextPoints)
        {
            if (seen.Add(p.coord))
                result.Add(p);
        }
        result.Sort((a, b) => a.coord.col.CompareTo(b.coord.col));
        return result;
    }

    private static void EmitMapMoveCandidates(List<CandidateAction> candidates, RunState runState)
    {
        if (runState.Map == null) return;
        var allowFreeTravel = false;
        try
        {
            allowFreeTravel = Hook.ShouldAllowFreeTravel(runState);
        }
        catch (Exception)
        {
            allowFreeTravel = false;
        }
        var nextPoints = GetLegalNextMapPoints(runState.Map, runState.CurrentMapCoord, allowFreeTravel);

        foreach (var next in nextPoints)
        {
            var nref = MapNodeRef(next.coord);
            candidates.Add(new CandidateAction(
                Index: candidates.Count,
                Kind: "MOVE_TO_NODE",
                Label: $"Map ({next.coord.col},{next.coord.row}) {next.PointType}",
                SourceRef: nref,
                Coord: [next.coord.col, next.coord.row]
            ));
        }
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
        var dict = new Dictionary<string, object?>
        {
            ["ref"] = cardRef,
            ["entity_type"] = "card",
            ["content_id"] = card.Id.ToString(),
            ["zone"] = zone,
            ["card_type"] = card.Type.ToString(),
            ["target_type"] = card.TargetType.ToString(),
            ["cost"] = card.EnergyCost.GetWithModifiers(CostModifiers.All),
            ["x_cost"] = card.EnergyCost.CostsX,
            ["upgraded"] = card.IsUpgraded,
            ["upgrade_level"] = card.CurrentUpgradeLevel,
            ["playable"] = zone == "hand" && card.CanPlay(),
        };
        var stats = ReadCardStats(card);
        if (stats.Count > 0)
            dict["stats"] = stats;
        return dict;
    }

    private static Dictionary<string, object?> ReadCardStats(CardModel card)
    {
        var stats = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (card.DynamicVars == null) return stats;
        foreach (var kv in card.DynamicVars.OrderBy(k => k.Key, StringComparer.Ordinal))
        {
            var val = kv.Value;
            if (val == null) continue;
            var baseProp = val.GetType().GetProperty("BaseValue", BindingFlags.Instance | BindingFlags.Public);
            if (baseProp?.GetValue(val) is decimal d)
            {
                stats[kv.Key] = decimal.Truncate(d) == d ? (long)d : (double)d;
            }
        }
        return stats;
    }
}
