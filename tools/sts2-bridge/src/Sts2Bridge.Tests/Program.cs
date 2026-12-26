using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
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

sealed class FakeLiveGameDriver : ILiveGameDriver
{
    private string _runId;
    private PublicStatePayload _payload;
    public int AttachCount { get; private set; }
    public int DetachCount { get; private set; }
    public bool Disposed { get; private set; }
    public int GameThreadPosts { get; private set; }
    public bool NextExecuteOk { get; set; } = true;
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

    public Task<DecideResponse?> DecideAsync(PublicStatePayload state, CancellationToken ct = default)
    {
        if (Disposed && ThrowOnDisposedCalls)
            throw new ObjectDisposedException(nameof(FakeBridgeClient));
        DecideCalls++;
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
