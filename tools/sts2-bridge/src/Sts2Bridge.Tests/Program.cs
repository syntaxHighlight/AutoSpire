using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rooms;
using Sts2Bridge.Core;
using Sts2Bridge.LiveMod;

RegisterSts2Resolver();
return await RunAsync(args);

static void RegisterSts2Resolver()
{
    var dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../../lib"));
    AssemblyLoadContext.Default.Resolving += (ctx, name) =>
    {
        var candidate = Path.Combine(dir, $"{name.Name}.dll");
        return File.Exists(candidate) ? ctx.LoadFromAssemblyPath(candidate) : null;
    };
}

static async Task<int> RunAsync(string[] args)
{
    string? playUrl = null;
    string? stateFixturePath = null;
    for (int i = 0; i < args.Length; i++)
    {
        if (args[i] == "--play-url" && i + 1 < args.Length)
            playUrl = args[++i];
        else if (args[i] == "--state-fixture" && i + 1 < args.Length)
            stateFixturePath = args[++i];
    }

    if (!string.IsNullOrEmpty(playUrl))
    {
        await TestLiveModAgainstRealPlayServerAsync(playUrl, stateFixturePath);
        Console.WriteLine("PASS: LiveMod <-> Python play server E2E");
        return 0;
    }

    TestPhaseClassification();
    Console.WriteLine("PASS: PhaseClassification");

    await TestLifecycleAndGameThreadEventsAsync();
    Console.WriteLine("PASS: LifecycleAndGameThreadEvents");

    await TestPauseSingleStepAndFailureRefundAsync();
    Console.WriteLine("PASS: PauseSingleStepAndFailureRefund");

    await TestRunSwitchAndFrameChangeRejectionAsync();
    Console.WriteLine("PASS: RunSwitchAndFrameChangeRejection");

    await TestDisposeDuringStepDelayDoesNotThrowObjectDisposedAsync();
    Console.WriteLine("PASS: DisposeDuringStepDelayDoesNotThrowObjectDisposed");

    TestWingedBootsLegalMapPoints();
    Console.WriteLine("PASS: WingedBootsLegalMapPoints");

    TestMapSummaryLookaheadWithAndWithoutBoots();
    Console.WriteLine("PASS: MapSummaryLookaheadWithAndWithoutBoots");

    await TestCrossRunExecutorRebindIdleWaitAndDisposeAsync();
    Console.WriteLine("PASS: CrossRunExecutorRebindIdleWaitAndDispose");

    await TestBridgePausedReasonReportedAndPolledAsync();
    Console.WriteLine("PASS: BridgePausedReasonReportedAndPolled");

    await TestFailureRefundKeepsPollingAndBoundsRetriesWithControlledTimerAsync();
    Console.WriteLine("PASS: FailureRefundKeepsPollingAndBoundsRetriesWithControlledTimer");

    return 0;
}

static void Assert(bool condition, string message)
{
    if (!condition) throw new InvalidOperationException($"Assertion failed: {message}");
}

static PublicStatePayload MakeCombatState(int hp = 80, int enemyHp = 50, string cardId = "CARD.STRIKE_IRONCLAD")
{
    return new PublicStatePayload(
        Type: "decision",
        Phase: "combat",
        InCombat: true,
        Terminal: false,
        Victory: null,
        Progress: new ProgressPayload("CHARACTER.IRONCLAD", 0, 1, 2, hp, 80, 99),
        Entities:
        [
            new Dictionary<string, object?> { ["ref"] = "player", ["entity_type"] = "player", ["character"] = "IRONCLAD", ["act"] = 1, ["floor"] = 2, ["hp"] = hp, ["max_hp"] = 80, ["block"] = 0, ["energy"] = 3, ["max_energy"] = 3 },
            new Dictionary<string, object?> { ["ref"] = "enemy:0", ["entity_type"] = "enemy", ["content_id"] = "MONSTER.FUZZY_WURM_CRAWLER", ["hp"] = enemyHp, ["max_hp"] = 50, ["block"] = 0, ["position"] = 0, ["known"] = true },
            new Dictionary<string, object?> { ["ref"] = "hand:0", ["entity_type"] = "card", ["content_id"] = cardId, ["zone"] = "hand", ["card_type"] = "Attack", ["target_type"] = "AnyEnemy", ["cost"] = 1, ["playable"] = true },
        ],
        Relations: [],
        Selection: null,
        Candidates:
        [
            new CandidateAction(0, "PLAY_CARD", $"Play {cardId} -> MONSTER.FUZZY_WURM_CRAWLER", SourceRef: "hand:0", TargetRef: "enemy:0", CardId: cardId, TargetId: "MONSTER.FUZZY_WURM_CRAWLER", OptionIndex: 0),
            new CandidateAction(1, "END_TURN", "End Turn"),
        ],
        Deck: [],
        Map: null,
        Paused: false,
        PauseReason: null
    );
}

static void TestPhaseClassification()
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

static async Task TestLifecycleAndGameThreadEventsAsync()
{
    var driver = new FakeLiveGameDriver("run-1", MakeCombatState());
    var client = new FakeBridgeClient();
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: false, StepGranted: false));
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: true, StepGranted: true, StepId: "step-1"));
    client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));

    using var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);
    Assert(!controller.IsAttached && !controller.Enabled, "Initially unattached and disabled");

    controller.Attach();
    Assert(controller.IsAttached && driver.AttachCount == 1, "Attach subscribes once");

    // Firing interactive event while disabled must do nothing
    driver.RaiseInteractiveEvent();
    await Task.Delay(30);
    Assert(driver.ExecutedActions.Count == 0 && client.DecideCalls == 0, "Disabled controller ignores game events");

    // Start triggers initial poll (response 1: paused, no execute)
    controller.Start();
    await Task.Delay(50);
    Assert(client.DecideCalls == 1 && driver.ExecutedActions.Count == 0, "Initial paused response does not execute");

    // Game-thread event triggers step (response 2: paused=true, execute=true, step_granted=true)
    driver.RaiseInteractiveEvent();
    await Task.Delay(50);
    Assert(client.DecideCalls == 2 && driver.ExecutedActions.Count == 1, "Granted single step executes once on game thread");
    Assert(driver.GameThreadPosts > 0, "Calls routed through game-thread dispatcher");

    // Stop + Dispose unsubscribes and prevents further execution
    controller.Stop();
    Assert(!controller.Enabled, "Stop disables controller");
    controller.Dispose();
    Assert(controller.IsDisposed && driver.DetachCount == 1 && driver.Disposed && client.Disposed, "Dispose detaches and disposes driver & client");
    driver.RaiseInteractiveEvent();
    await Task.Delay(30);
    Assert(client.DecideCalls == 2, "Disposed controller ignores events");
}

static async Task TestPauseSingleStepAndFailureRefundAsync()
{
    var driver = new FakeLiveGameDriver("run-1", MakeCombatState());
    var client = new FakeBridgeClient();
    using var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);
    controller.Attach();
    // Set enabled without consuming responses yet by using pausePollIntervalMs=0 and queuing after Start
    client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));
    controller.Start();
    await Task.Delay(40);
    Assert(driver.ExecutedActions.Count == 0, "Paused poll executes nothing");

    // Single step granted while paused=true: MUST execute once, NOT discard because paused=true!
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: true, StepGranted: true, StepId: "step-1"));
    var ok1 = await controller.StepOnceAsync();
    Assert(ok1 && driver.ExecutedActions.Count == 1, "Single step granted must execute even when paused=true");
    Assert(client.RefundedStepIds.Count == 0, "Successful step must not refund");

    // Subsequent poll returns paused=true, execute=false -> does not execute
    client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));
    var ok2 = await controller.StepOnceAsync();
    Assert(!ok2 && driver.ExecutedActions.Count == 1, "Subsequent paused poll must not execute");

    // Execution failure must refund granted step token!
    driver.NextExecuteOk = false;
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: true, StepGranted: true, StepId: "step-2"));
    var ok3 = await controller.StepOnceAsync();
    Assert(!ok3 && driver.ExecutedActions.Count == 1, "Failed execution returns false");
    Assert(client.RefundedStepIds.Count == 1 && client.RefundedStepIds[0] == "step-2", "Failed execution must refund step-2");
}

static async Task TestRunSwitchAndFrameChangeRejectionAsync()
{
    // Case A: Run changes while HTTP/delay is in flight -> reject & refund!
    {
        var driver = new FakeLiveGameDriver("run-A", MakeCombatState());
        var client = new FakeBridgeClient();
        client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));
        using var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);
        controller.Start();
        await Task.Delay(40);

        client.OnDecide = () =>
        {
            // Simulate player switching to a brand new run mid-HTTP!
            driver.SetState("run-B", MakeCombatState());
        };
        client.Responses.Enqueue(new DecideResponse(0, "Play", 20, Paused: true, Execute: true, StepGranted: true, StepId: "step-run-switch"));
        var ok = await controller.StepOnceAsync();
        Assert(!ok && driver.ExecutedActions.Count == 0, "Run switch must reject stale decision");
        Assert(client.RefundedStepIds.Contains("step-run-switch"), "Run switch must refund granted step token");
    }

    // Case B: Same run, but frame/state changes during step_delay_ms -> reject & refund!
    {
        var driver = new FakeLiveGameDriver("run-A", MakeCombatState(hp: 80, enemyHp: 50));
        var client = new FakeBridgeClient();
        client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));
        using var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);
        controller.Start();
        await Task.Delay(40);

        client.OnDecide = () =>
        {
            // Simulate enemy HP / hand changing during delay (e.g. human played a card!)
            driver.SetState("run-A", MakeCombatState(hp: 80, enemyHp: 44));
        };
        client.Responses.Enqueue(new DecideResponse(0, "Play", 20, Paused: true, Execute: true, StepGranted: true, StepId: "step-frame-change"));
        var ok = await controller.StepOnceAsync();
        Assert(!ok && driver.ExecutedActions.Count == 0, "Frame change must reject stale decision");
        Assert(client.RefundedStepIds.Contains("step-frame-change"), "Frame change must refund granted step token");
    }
}

static async Task TestDisposeDuringStepDelayDoesNotThrowObjectDisposedAsync()
{
    // 1. Disposed BridgeHttpClient returns false/null instead of throwing ObjectDisposedException.
    var httpClient = new BridgeHttpClient("http://127.0.0.1:1");
    httpClient.Dispose();
    var refundedAfterDispose = await httpClient.RefundStepAsync("step-disposed");
    Assert(!refundedAfterDispose, "Disposed BridgeHttpClient.RefundStepAsync should return false without throwing");
    var decidedAfterDispose = await httpClient.DecideAsync(MakeCombatState());
    Assert(decidedAfterDispose == null, "Disposed BridgeHttpClient.DecideAsync should return null without throwing");

    // 2. Disposing LiveModController mid-StepDelayMs does not throw ObjectDisposedException during refund.
    var driver = new FakeLiveGameDriver("run-1", MakeCombatState());
    var client = new FakeBridgeClient { ThrowOnDisposedCalls = true };
    client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));
    var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);
    controller.Start();
    await Task.Delay(40);

    client.Responses.Enqueue(new DecideResponse(0, "Play", 200, Paused: true, Execute: true, StepGranted: true, StepId: "step-in-flight"));
    var stepTask = controller.StepOnceAsync();
    await Task.Delay(30);
    controller.Dispose();
    var ok = await stepTask;
    Assert(!ok && driver.ExecutedActions.Count == 0, "Disposed in-flight step must cancel cleanly without executing or throwing");
}

static async Task TestLiveModAgainstRealPlayServerAsync(string playUrl, string? stateFixturePath)
{
    PublicStatePayload state;
    if (!string.IsNullOrEmpty(stateFixturePath))
    {
        var raw = await File.ReadAllTextAsync(stateFixturePath);
        state = JsonSerializer.Deserialize<PublicStatePayload>(raw)
            ?? throw new InvalidOperationException("Failed to deserialize state fixture");
    }
    else
    {
        state = MakeCombatState();
    }

    using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(10) };
    async Task PostControl(object body)
    {
        using var content = new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json");
        using var resp = await http.PostAsync($"{playUrl.TrimEnd('/')}/control", content);
        resp.EnsureSuccessStatusCode();
    }

    var driver = new FakeLiveGameDriver("run-1", state);
    using var client = new BridgeHttpClient(playUrl);
    using var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);

    // Ensure server is paused with 0 delay
    await PostControl(new { paused = true, step_delay_ms = 0 });
    controller.Start();
    await Task.Delay(80);
    Assert(driver.ExecutedActions.Count == 0, "Paused server must cause 0 executions");

    // 1. Grant single step -> executes ONCE even though server remains paused
    await PostControl(new { step = true });
    var okStep = await controller.StepOnceAsync();
    Assert(okStep && driver.ExecutedActions.Count == 1, "Single step must execute once against real play server");

    // 2. Poll again -> paused with 0 tokens -> 0 additional executions
    var okAfter = await controller.StepOnceAsync();
    Assert(!okAfter && driver.ExecutedActions.Count == 1, "Poll after single step must remain paused and not execute");

    // 3. Execution failure -> client refunds step token -> next step executes!
    await PostControl(new { step = true });
    driver.NextExecuteOk = false;
    var okFail = await controller.StepOnceAsync();
    Assert(!okFail && driver.ExecutedActions.Count == 1, "Failed execution should not increment executed actions");
    driver.NextExecuteOk = true;
    var okRetry = await controller.StepOnceAsync();
    Assert(okRetry && driver.ExecutedActions.Count == 2, "Refunded step token must allow subsequent execution");

    // 4. Run switch during step_delay_ms -> rejected & token refunded -> next step executes on new run!
    await PostControl(new { step_delay_ms = 80, step = true });
    var switchTask = controller.StepOnceAsync();
    await Task.Delay(25);
    driver.SetState("run-2", state);
    var okSwitched = await switchTask;
    Assert(!okSwitched && driver.ExecutedActions.Count == 2, "Run switch during delay must reject stale decision");

    await PostControl(new { step_delay_ms = 0 });
    var okOnNewRun = await controller.StepOnceAsync();
    Assert(okOnNewRun && driver.ExecutedActions.Count == 3, "Refunded token after run switch must allow execution on new run");
}

static void TestWingedBootsLegalMapPoints()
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

static void TestMapSummaryLookaheadWithAndWithoutBoots()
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

static async Task TestCrossRunExecutorRebindIdleWaitAndDisposeAsync()
{
    var bridge = new FakeRuntimeEventBridge();
    var exec1 = new FakeActionExecutorHandle();
    var tracker1 = new FakeCombatTrackerHandle();
    bridge.CurrentActionExecutor = exec1;
    bridge.CurrentCombatTracker = tracker1;

    var notifications = 0;
    using var coord = new LiveEventSubscriptionCoordinator(bridge, cb => cb());
    coord.InteractiveStateChanged += () => Interlocked.Increment(ref notifications);
    coord.Attach();

    Assert(exec1.SubscriberCount == 1 && tracker1.SubscriberCount == 1,
        "Initial attach must bind initial executor and tracker");
    exec1.RaiseAfterAction();
    Assert(notifications == 1, "Run 1 executor must trigger interactive notification");

    // Start Run 2: RunManager rebuilds ActionExecutor and CombatStateTracker.
    var exec2 = new FakeActionExecutorHandle();
    var tracker2 = new FakeCombatTrackerHandle();
    bridge.CurrentActionExecutor = exec2;
    bridge.CurrentCombatTracker = tracker2;
    bridge.RaiseRunLifecycle();
    Assert(exec1.SubscriberCount == 0 && tracker1.SubscriberCount == 0,
        "Run 2 rebind must detach old executor and tracker");
    Assert(exec2.SubscriberCount == 1 && tracker2.SubscriberCount == 1,
        "Run 2 rebind must attach new executor and tracker");
    var beforeOld = notifications;
    exec1.RaiseAfterAction();
    Assert(notifications == beforeOld, "Detached Run 1 executor must no longer notify");
    exec2.RaiseAfterAction();
    Assert(notifications == beforeOld + 1, "Run 2 executor must trigger notifications");

    // Load saved run (Run 3) with an in-flight action running -> waits until idle then re-triggers!
    var exec3 = new FakeActionExecutorHandle { IsRunning = true };
    var idleTcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
    exec3.PendingIdleTask = idleTcs.Task;
    bridge.CurrentActionExecutor = exec3;
    bridge.RaiseRunLifecycle();
    Assert(exec2.SubscriberCount == 0 && exec3.SubscriberCount == 1,
        "Loaded run must rebind to rebuilt executor 3");
    var afterBusyNotify = notifications;
    exec3.IsRunning = false;
    idleTcs.SetResult();
    await Task.Delay(30);
    Assert(notifications == afterBusyNotify + 1,
        "In-flight action completion must wake interactive notifications once idle");

    // Dispose unbinds from the actual stored handles.
    coord.Dispose();
    Assert(exec3.SubscriberCount == 0 && tracker2.SubscriberCount == 0,
        "Dispose must unbind actual subscribed executor and tracker");
}

static async Task TestBridgePausedReasonReportedAndPolledAsync()
{
    var pausedPayload = MakeCombatState() with
    {
        Paused = true,
        PauseReason = "action_running",
        Candidates = [],
    };
    var driver = new FakeLiveGameDriver("run-p", pausedPayload);
    var client = new FakeBridgeClient();
    var timer = new ManualPausePollTimer();
    var seenPauseReasons = new List<string?>();
    client.OnDecideState = state => seenPauseReasons.Add(state.PauseReason);
    client.Responses.Enqueue(new DecideResponse(-1, "PAUSED (action_running)", 0, Paused: true, Execute: false, StepGranted: false, PauseReason: "action_running"));
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: false, Execute: true, StepGranted: false));

    using var controller = new LiveModController(driver, client, pausePollIntervalMs: 100, pausePollTimer: timer);
    controller.Start();
    await Task.Delay(30);
    Assert(seenPauseReasons.Count == 1 && seenPauseReasons[0] == "action_running",
        "Bridge-paused frame must report pause_reason to server instead of silent early return");
    Assert(timer.HasPendingCallback, "Bridge-paused frame must keep control poll timer scheduled");

    // Action finishes -> next poll tick recovers and executes without requiring an extra event.
    driver.SetState("run-p", MakeCombatState());
    timer.FireNext();
    await Task.Delay(30);
    Assert(driver.ExecutedActions.Count == 1, "Control poll tick after transient pause must resume execution");
}

static async Task TestFailureRefundKeepsPollingAndBoundsRetriesWithControlledTimerAsync()
{
    var driver = new FakeLiveGameDriver("run-retry", MakeCombatState());
    var client = new FakeBridgeClient();
    var timer = new ManualPausePollTimer();
    using var controller = new LiveModController(
        driver,
        client,
        pausePollIntervalMs: 100,
        pausePollTimer: timer,
        maxConsecutiveActionFailures: 3);

    // 1. Initial start sees paused server -> schedules poll timer.
    client.Responses.Enqueue(new DecideResponse(-1, "PAUSED", 0, Paused: true, Execute: false, StepGranted: false));
    controller.Start();
    await Task.Delay(30);
    Assert(timer.HasPendingCallback, "Paused response must schedule controllable poll timer");

    // 2. Step granted, execution fails once -> refunds step AND keeps poll timer alive for next Step/Resume!
    driver.NextExecuteOk = false;
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: true, StepGranted: true, StepId: "step-fail-1"));
    timer.FireNext();
    await Task.Delay(30);
    Assert(client.RefundedStepIds.Contains("step-fail-1"), "First failure must refund step token");
    Assert(controller.ConsecutiveActionFailures == 1, "Failure counter must increment to 1");
    Assert(timer.HasPendingCallback, "Failure refund must keep control poll timer scheduled");

    // 3. Subsequent Step succeeds once driver recovers -> timer wakes it cleanly!
    driver.NextExecuteOk = true;
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: true, StepGranted: true, StepId: "step-ok-1"));
    timer.FireNext();
    await Task.Delay(30);
    Assert(driver.ExecutedActions.Count == 1, "Subsequent step after refund must execute via poll timer");
    Assert(controller.ConsecutiveActionFailures == 0, "Successful execution must reset failure counter");
    Assert(timer.HasPendingCallback, "Paused step completion must keep poll timer alive");

    // 4. Persistent failure hits retry cap (3): failures 1 & 2 refund, failure 3 stops refunding and blocks tight retries.
    driver.NextExecuteOk = false;
    for (int i = 1; i <= 3; i++)
    {
        client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: true, Execute: true, StepGranted: true, StepId: $"step-cap-{i}"));
        timer.FireNext();
        await Task.Delay(30);
    }
    Assert(client.RefundedStepIds.Contains("step-cap-1") && client.RefundedStepIds.Contains("step-cap-2"),
        "Failures below retry cap must refund");
    Assert(!client.RefundedStepIds.Contains("step-cap-3"),
        "Failure reaching retry cap must stop refunding to prevent infinite loop");
    Assert(controller.ConsecutiveActionFailures == 3, "Failure counter must reach cap");
    Assert(timer.HasPendingCallback, "Control poll timer must remain alive even after retry cap");

    // Extra poll on the same unchanged frame with Resume must NOT re-execute the exhausted failing action.
    var execAttemptsBefore = driver.ExecuteAttemptCount;
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: false, Execute: true, StepGranted: false));
    timer.FireNext();
    await Task.Delay(30);
    Assert(driver.ExecuteAttemptCount == execAttemptsBefore,
        "Exhausted failing action on unchanged frame must not retry again");
    Assert(timer.HasPendingCallback, "Poll timer must remain scheduled while waiting for frame change");

    // Once frame changes (e.g. human plays a card / turn advances), Resume executes normally again!
    driver.NextExecuteOk = true;
    driver.SetState("run-retry", MakeCombatState(hp: 75, enemyHp: 40));
    client.Responses.Enqueue(new DecideResponse(0, "Play", 0, Paused: false, Execute: true, StepGranted: false));
    timer.FireNext();
    await Task.Delay(30);
    Assert(driver.ExecutedActions.Count == 2, "Resume on a new frame must reset failure cap and execute");
}

sealed class FakeLiveGameDriver : ILiveGameDriver
{
    private string _runId;
    private PublicStatePayload _payload;
    public int AttachCount { get; private set; }
    public int DetachCount { get; private set; }
    public bool Disposed { get; private set; }
    public int GameThreadPosts { get; private set; }
    public bool NextExecuteOk { get; set; } = true;
    public int ExecuteAttemptCount { get; private set; }
    public List<CandidateAction> ExecutedActions { get; } = [];
    public event Action? InteractiveStateChanged;

    public FakeLiveGameDriver(string runId, PublicStatePayload payload)
    {
        _runId = runId;
        _payload = payload;
    }

    public void SetState(string runId, PublicStatePayload payload)
    {
        _runId = runId;
        _payload = payload;
    }

    public void RaiseInteractiveEvent() => InteractiveStateChanged?.Invoke();

    public void Attach() => AttachCount++;
    public void Detach() => DetachCount++;

    public bool TryCaptureSnapshot(out LiveStateSnapshot? snapshot)
    {
        snapshot = new LiveStateSnapshot(_runId, LiveModController.ComputeFrameFingerprint(_payload), _payload);
        return true;
    }

    public Task<(bool Ok, string? Error)> ExecuteAsync(LiveStateSnapshot snapshot, CandidateAction action, CancellationToken ct = default)
    {
        ExecuteAttemptCount++;
        if (!NextExecuteOk)
            return Task.FromResult<(bool, string?)>((false, "injected execution failure"));
        ExecutedActions.Add(action);
        return Task.FromResult<(bool, string?)>((true, null));
    }

    public void PostToGameThread(Action callback)
    {
        GameThreadPosts++;
        callback();
    }

    public void Dispose() => Disposed = true;
}

sealed class FakeBridgeClient : IBridgeDecideClient
{
    public Queue<DecideResponse?> Responses { get; } = new();
    public List<string> RefundedStepIds { get; } = [];
    public int DecideCalls { get; private set; }
    public bool Disposed { get; private set; }
    public bool ThrowOnDisposedCalls { get; set; }
    public Action? OnDecide { get; set; }
    public Action<PublicStatePayload>? OnDecideState { get; set; }

    public Task<DecideResponse?> DecideAsync(PublicStatePayload state, CancellationToken ct = default)
    {
        if (Disposed && ThrowOnDisposedCalls)
            throw new ObjectDisposedException(nameof(FakeBridgeClient));
        DecideCalls++;
        OnDecideState?.Invoke(state);
        OnDecide?.Invoke();
        return Task.FromResult(Responses.Count > 0 ? Responses.Dequeue() : null);
    }

    public Task<bool> RefundStepAsync(string stepId, CancellationToken ct = default)
    {
        if (Disposed && ThrowOnDisposedCalls)
            throw new ObjectDisposedException(nameof(FakeBridgeClient));
        RefundedStepIds.Add(stepId);
        return Task.FromResult(true);
    }

    public void Dispose() => Disposed = true;
}

sealed class ManualPausePollTimer : IPausePollTimer
{
    private readonly object _gate = new();
    private Action? _pending;
    public int ScheduleCount { get; private set; }
    public bool Disposed { get; private set; }
    public bool HasPendingCallback { get { lock (_gate) return _pending != null; } }

    public void ScheduleOnce(int delayMs, Action callback)
    {
        lock (_gate)
        {
            if (Disposed) return;
            ScheduleCount++;
            _pending = callback;
        }
    }

    public void Cancel()
    {
        lock (_gate) _pending = null;
    }

    public void FireNext()
    {
        Action? cb;
        lock (_gate)
        {
            cb = _pending;
            _pending = null;
        }
        cb?.Invoke();
    }

    public void Dispose()
    {
        lock (_gate)
        {
            Disposed = true;
            _pending = null;
        }
    }
}

sealed class FakeActionExecutorHandle : IActionExecutorHandle
{
    private event Action? _afterAction;
    public int SubscriberCount { get; private set; }
    public bool IsRunning { get; set; }
    public Task PendingIdleTask { get; set; } = Task.CompletedTask;

    public event Action? AfterActionExecuted
    {
        add { _afterAction += value; SubscriberCount++; }
        remove { _afterAction -= value; SubscriberCount--; }
    }

    public Task FinishedExecutingActions() => PendingIdleTask;
    public void RaiseAfterAction() => _afterAction?.Invoke();
}

sealed class FakeCombatTrackerHandle : ICombatTrackerHandle
{
    private event Action? _changed;
    public int SubscriberCount { get; private set; }

    public event Action? CombatStateChanged
    {
        add { _changed += value; SubscriberCount++; }
        remove { _changed -= value; SubscriberCount--; }
    }

    public void RaiseChanged() => _changed?.Invoke();
}

sealed class FakeRuntimeEventBridge : ILiveRuntimeEventBridge
{
    public event Action? RunLifecycleChanged;
    public event Action? InteractiveEventRaised;
    public IActionExecutorHandle? CurrentActionExecutor { get; set; }
    public ICombatTrackerHandle? CurrentCombatTracker { get; set; }
    public void AttachCore() { }
    public void DetachCore() { }
    public void RaiseRunLifecycle() => RunLifecycleChanged?.Invoke();
    public void RaiseInteractive() => InteractiveEventRaised?.Invoke();
}

sealed class FakeActMap : ActMap
{
    private readonly MapPoint?[,] _grid = new MapPoint?[7, 5];
    private MapPoint _boss = new(3, 3) { PointType = MapPointType.Boss };
    private readonly MapPoint _start = new(3, 0) { PointType = MapPointType.Ancient };

    protected override MapPoint?[,] Grid => _grid;
    public override MapPoint BossMapPoint => _boss;
    public override MapPoint StartingMapPoint => _start;
    public override MapPoint? SecondBossMapPoint => null;

    public MapPoint AddPoint(int col, int row, MapPointType type)
    {
        var pt = new MapPoint(col, row) { PointType = type };
        if (type != MapPointType.Boss)
            _grid[col, row] = pt;
        return pt;
    }

    public void SetBoss(MapPoint boss) => _boss = boss;
}
