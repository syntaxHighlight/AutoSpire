using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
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
        int unlockedEventOptionCount) =>
        PhaseClassifier.Classify(
            isGameOver,
            isChangingRooms,
            isActionRunning,
            hasCardSelector,
            inCombat,
            combatIsOverOrEnding,
            isPlayerTurn,
            combatActionsDisabled,
            roomType,
            roomIsPreFinished,
            hasActiveEvent,
            eventIsFinished,
            activeEventOptionCount,
            unlockedEventOptionCount);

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

        // 1. Player entity
        var pcs = player.PlayerCombatState;
        entities.Add(new Dictionary<string, object?>
        {
            ["ref"] = BridgeProtocolConstants.RefPrefix.Player,
            ["entity_type"] = BridgeProtocolConstants.EntityType.Player,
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
            var rref = $"{BridgeProtocolConstants.RefPrefix.Relic}{i}";
            var relicDict = new Dictionary<string, object?>
            {
                ["ref"] = rref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Relic,
                ["content_id"] = r.Id.ToString(),
            };
            if (r.ShowCounter)
                relicDict["counter"] = r.DisplayAmount;
            entities.Add(relicDict);
            relations.Add([BridgeProtocolConstants.RefPrefix.Player, rref, BridgeProtocolConstants.RelationKind.Relic]);
        }

        // 3. Potions
        for (int i = 0; i < player.PotionSlots.Count; i++)
        {
            var pot = player.PotionSlots[i];
            if (pot == null) continue;
            var pref = $"{BridgeProtocolConstants.RefPrefix.Potion}{i}";
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = pref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Potion,
                ["content_id"] = pot.Id.ToString(),
                ["target_type"] = pot.TargetType.ToString(),
                ["slot"] = i,
            });
            relations.Add([BridgeProtocolConstants.RefPrefix.Player, pref, BridgeProtocolConstants.RelationKind.Potion]);
        }

        // 4. Combat entities (enemies, intents, powers, orbs, pets, piles)
        List<Creature> enemies = [];
        var alivePets = new List<(int Index, Creature Pet, string Ref)>();
        if (inCombat && combat != null && pcs != null)
        {
            var projection = CombatStateProjector.EmitCombatEntities(combat, pcs, creature, entities, relations);
            enemies = projection.Enemies;
            alivePets = projection.AlivePets;
        }

        // 5. Event entities when an event is active
        if (activeEvent != null && !activeEvent.IsFinished)
        {
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = BridgeProtocolConstants.RefPrefix.Event,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Event,
                ["content_id"] = activeEvent.Id.ToString(),
            });
            for (int oi = 0; oi < activeEvent.CurrentOptions.Count; oi++)
            {
                var opt = activeEvent.CurrentOptions[oi];
                entities.Add(new Dictionary<string, object?>
                {
                    ["ref"] = $"{BridgeProtocolConstants.RefPrefix.Option}{oi}",
                    ["entity_type"] = BridgeProtocolConstants.EntityType.EventOption,
                    ["content_id"] = opt.TextKey,
                    ["enabled"] = !opt.IsLocked,
                    ["position"] = oi,
                });
            }
        }

        // 5b. Public seen elites in current act (grab-bag elimination + no-consecutive-repeat)
        EmitSeenElites(entities, runState);

        // 6. Deck snapshot
        var deck = new List<Dictionary<string, object?>>();
        for (int i = 0; i < player.Deck.Cards.Count; i++)
        {
            deck.Add(CombatStateProjector.CardToDict(
                player.Deck.Cards[i],
                $"{BridgeProtocolConstants.RefPrefix.Deck}{i}",
                "deck"));
        }

        // 7. Map snapshot (single-pass traversal shared between map nodes and lookahead summary)
        var mapObj = MapGraphAnalyzer.BuildMapPayload(runState, player);

        // 8. Legal candidates strictly matching the current actionable phase
        var (candidates, paused, pauseReason) = CandidateBuilder.Build(
            classification,
            runState,
            player,
            creature,
            combat,
            pcs,
            enemies,
            alivePets,
            activeEvent);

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

    public static Dictionary<string, object?>? BuildMapSummary(
        ActMap map,
        MapCoord? curCoord,
        int bootsRemaining,
        string? bossEncounter = null) =>
        MapGraphAnalyzer.BuildMapSummary(map, curCoord, bootsRemaining, bossEncounter);

    public static IReadOnlyList<MapPoint> GetLegalNextMapPoints(
        ActMap map,
        MapCoord? curCoord,
        bool allowFreeTravel) =>
        MapGraphAnalyzer.GetLegalNextMapPoints(map, curCoord, allowFreeTravel);

    private static void EmitSeenElites(List<Dictionary<string, object?>> entities, RunState runState)
    {
        if (runState.MapPointHistory == null
            || runState.CurrentActIndex < 0
            || runState.CurrentActIndex >= runState.MapPointHistory.Count)
            return;

        var actHistory = runState.MapPointHistory[runState.CurrentActIndex];
        var seenElites = new List<string>();
        string? lastElite = null;
        foreach (var entry in actHistory)
        {
            if (entry == null || entry.MapPointType != MapPointType.Elite || entry.Rooms == null) continue;
            foreach (var r in entry.Rooms)
            {
                if (r.RoomType == RoomType.Elite && r.ModelId != null)
                {
                    var enc = r.ModelId.ToString();
                    lastElite = enc;
                    if (!seenElites.Contains(enc))
                        seenElites.Add(enc);
                }
            }
        }
        foreach (var enc in seenElites)
        {
            entities.Add(new Dictionary<string, object?>
            {
                ["entity_type"] = BridgeProtocolConstants.EntityType.HistoryRule,
                ["content_id"] = "seen_elite_this_act",
                ["encounter"] = enc,
                ["last"] = enc == lastElite,
            });
        }
    }
}
