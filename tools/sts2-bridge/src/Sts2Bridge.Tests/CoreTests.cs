using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rooms;
using Sts2Bridge.Core;
using static Sts2Bridge.Tests.TestHelpers;

namespace Sts2Bridge.Tests;

internal static class CoreTests
{
    public static void TestPhaseClassification()
    {
        // 1. Active event with options -> Event phase (NEVER Map!)
        var evActive = PublicStateExporter.ClassifyPhase(
            isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: false,
            inCombat: false, combatIsOverOrEnding: false, isPlayerTurn: false, combatActionsDisabled: false,
            roomType: RoomType.Event, roomIsPreFinished: false,
            hasActiveEvent: true, eventIsFinished: false, activeEventOptionCount: 3, unlockedEventOptionCount: 3);
        Assert(evActive.Kind == ExportPhaseKind.Event && evActive.Phase == "event" && !evActive.Paused, "Active event should be Event phase");

        // 2. Active event with 0 options -> Paused with explicit reason (NEVER Map!)
        var evPending = PublicStateExporter.ClassifyPhase(
            isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: false,
            inCombat: false, combatIsOverOrEnding: false, isPlayerTurn: false, combatActionsDisabled: false,
            roomType: RoomType.Event, roomIsPreFinished: false,
            hasActiveEvent: true, eventIsFinished: false, activeEventOptionCount: 0, unlockedEventOptionCount: 0);
        Assert(evPending.Kind == ExportPhaseKind.Paused && evPending.Paused && evPending.PauseReason == "unsupported_phase:event_pending", "Pending event should pause");

        // 3. Finished event -> Map phase
        var evDone = PublicStateExporter.ClassifyPhase(
            isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: false,
            inCombat: false, combatIsOverOrEnding: false, isPlayerTurn: false, combatActionsDisabled: false,
            roomType: RoomType.Event, roomIsPreFinished: true,
            hasActiveEvent: true, eventIsFinished: true, activeEventOptionCount: 0, unlockedEventOptionCount: 0);
        Assert(evDone.Kind == ExportPhaseKind.Map && evDone.Phase == "map" && !evDone.Paused, "Finished event should transition to map");

        // 4. Unsupported rooms (RestSite, Shop, Treasure, post-combat Rewards) -> Paused with explicit reason (NEVER Map!)
        foreach (var (rt, expectedPhase, expectedReason) in new[]
        {
            (RoomType.RestSite, "rest_site", "unsupported_phase:rest_site"),
            (RoomType.Shop, "shop", "unsupported_phase:shop"),
            (RoomType.Treasure, "treasure", "unsupported_phase:treasure"),
            (RoomType.Monster, "rewards", "unsupported_phase:rewards"),
            (RoomType.Elite, "rewards", "unsupported_phase:rewards"),
            (RoomType.Boss, "rewards", "unsupported_phase:rewards"),
        })
        {
            var cls = PublicStateExporter.ClassifyPhase(
                isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: false,
                inCombat: false, combatIsOverOrEnding: false, isPlayerTurn: false, combatActionsDisabled: false,
                roomType: rt, roomIsPreFinished: false,
                hasActiveEvent: false, eventIsFinished: false, activeEventOptionCount: 0, unlockedEventOptionCount: 0);
            Assert(cls.Kind == ExportPhaseKind.Paused && cls.Paused && cls.Phase == expectedPhase && cls.PauseReason == expectedReason,
                $"Room {rt} should pause with {expectedReason}, got {cls}");
        }

        // 5. Card selection overlay -> Paused with unsupported_phase:card_selection
        var sel = PublicStateExporter.ClassifyPhase(
            isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: true,
            inCombat: true, combatIsOverOrEnding: false, isPlayerTurn: true, combatActionsDisabled: false,
            roomType: RoomType.Monster, roomIsPreFinished: false,
            hasActiveEvent: false, eventIsFinished: false, activeEventOptionCount: 0, unlockedEventOptionCount: 0);
        Assert(sel.Kind == ExportPhaseKind.Paused && sel.Paused && sel.PauseReason == "unsupported_phase:card_selection", "Card selection should pause");

        // 6. Combat enemy turn / disabled -> Paused
        var enemyTurn = PublicStateExporter.ClassifyPhase(
            isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: false,
            inCombat: true, combatIsOverOrEnding: false, isPlayerTurn: false, combatActionsDisabled: false,
            roomType: RoomType.Monster, roomIsPreFinished: false,
            hasActiveEvent: false, eventIsFinished: false, activeEventOptionCount: 0, unlockedEventOptionCount: 0);
        Assert(enemyTurn.Kind == ExportPhaseKind.Paused && enemyTurn.PauseReason == "enemy_turn", "Enemy turn should pause");

        // 7. Combat player turn -> Combat
        var playerTurn = PublicStateExporter.ClassifyPhase(
            isGameOver: false, isChangingRooms: false, isActionRunning: false, hasCardSelector: false,
            inCombat: true, combatIsOverOrEnding: false, isPlayerTurn: true, combatActionsDisabled: false,
            roomType: RoomType.Monster, roomIsPreFinished: false,
            hasActiveEvent: false, eventIsFinished: false, activeEventOptionCount: 0, unlockedEventOptionCount: 0);
        Assert(playerTurn.Kind == ExportPhaseKind.Combat && !playerTurn.Paused, "Player turn should be Combat");
    }

    public static void TestWingedBootsLegalMapPoints()
    {
        var map = new FakeActMap();
        var cur = map.AddPoint(3, 1, MapPointType.Monster);
        var mainChild = map.AddPoint(3, 2, MapPointType.Monster);
        var sideShop = map.AddPoint(1, 2, MapPointType.Shop);
        var boss = map.AddPoint(3, 3, MapPointType.Boss);
        cur.AddChildPoint(mainChild);
        mainChild.AddChildPoint(boss);
        sideShop.AddChildPoint(boss);
        map.SetBoss(boss);

        var withoutBoots = PublicStateExporter.GetLegalNextMapPoints(map, cur.coord, allowFreeTravel: false);
        Assert(withoutBoots.Count == 1 && withoutBoots[0].coord == mainChild.coord,
            "Without WingedBoots only connected children should be offered");

        var withBoots = PublicStateExporter.GetLegalNextMapPoints(map, cur.coord, allowFreeTravel: true);
        Assert(withBoots.Count == 2 && withBoots[0].coord == sideShop.coord && withBoots[1].coord == mainChild.coord,
            "With WingedBoots off-path next-row nodes should be included in col order");

        var finalRowWithBoots = PublicStateExporter.GetLegalNextMapPoints(map, mainChild.coord, allowFreeTravel: true);
        Assert(finalRowWithBoots.Count == 1 && finalRowWithBoots[0].coord == boss.coord,
            "Final row with WingedBoots should still fall back to boss child");
    }

    public static void TestMapSummaryLookaheadWithAndWithoutBoots()
    {
        var map = new FakeActMap();
        var m1 = map.AddPoint(0, 1, MapPointType.Monster);
        var s1 = map.AddPoint(1, 1, MapPointType.Shop);
        var r2 = map.AddPoint(0, 2, MapPointType.RestSite);
        var e2 = map.AddPoint(1, 2, MapPointType.Elite);
        var boss = map.AddPoint(0, 3, MapPointType.Boss);
        map.StartingMapPoint.AddChildPoint(m1);
        map.StartingMapPoint.AddChildPoint(s1);
        m1.AddChildPoint(r2);
        s1.AddChildPoint(e2);
        r2.AddChildPoint(boss);
        e2.AddChildPoint(boss);
        map.SetBoss(boss);

        var noBoots = PublicStateExporter.BuildMapSummary(map, m1.coord, bootsRemaining: 0, bossEncounter: "ENCOUNTER.TEST_BOSS");
        Assert(noBoots != null, "BuildMapSummary must return summary");
        Assert((bool)noBoots!["next_has_rest"]! == true, "RestSite child sets next_has_rest=true");
        Assert((bool)noBoots["next_has_elite"]! == false, "Without boots off-path Elite is not next hop");
        Assert((int)noBoots["floors_to_next_rest"]! == 1, "Nearest rest is 1 hop away");
        Assert(!noBoots.ContainsKey("floors_to_next_elite"), "Unreachable elite omits floors_to_next_elite");
        Assert((string)noBoots["encounter"]! == "ENCOUNTER.TEST_BOSS", "Boss encounter propagated");

        var withBoots = PublicStateExporter.BuildMapSummary(map, m1.coord, bootsRemaining: 1, bossEncounter: "ENCOUNTER.TEST_BOSS");
        Assert(withBoots != null, "BuildMapSummary with boots must return summary");
        Assert((bool)withBoots!["next_has_rest"]! == true, "RestSite remains reachable");
        Assert((bool)withBoots["next_has_elite"]! == true, "With boots off-path Elite becomes next hop");
        Assert((int)withBoots["floors_to_next_elite"]! == 1, "With boots nearest elite is 1 hop away");
    }

    public static void TestProtocolConstantsAndTrailingIndex()
    {
        Assert(BridgeProtocolConstants.ParseTrailingIndex("hand:0") == 0, "hand:0 -> 0");
        Assert(BridgeProtocolConstants.ParseTrailingIndex("enemy:12") == 12, "enemy:12 -> 12");
        Assert(BridgeProtocolConstants.ParseTrailingIndex("intent:enemy:0:2") == 2, "intent:enemy:0:2 -> 2");
        Assert(BridgeProtocolConstants.ParseTrailingIndex("player") == -1, "player -> -1");
        Assert(BridgeProtocolConstants.ParseTrailingIndex("hand:abc") == -1, "hand:abc -> -1");
        Assert(BridgeProtocolConstants.ParseTrailingIndex(null) == -1, "null -> -1");
    }
}
