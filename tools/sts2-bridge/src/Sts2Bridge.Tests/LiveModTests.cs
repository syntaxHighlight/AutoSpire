using System.Text;
using System.Text.Json;
using Sts2Bridge.Core;
using Sts2Bridge.LiveMod;
using static Sts2Bridge.Tests.TestHelpers;

namespace Sts2Bridge.Tests;

internal static class LiveModTests
{
    public static async Task TestLifecycleAndGameThreadEventsAsync()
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
        Assert(client.CachedJsonBytesReceived > 0, "LiveStateSnapshot.SerializedJson must be forwarded to DecideAsync");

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

    public static async Task TestPauseSingleStepAndFailureRefundAsync()
    {
        var driver = new FakeLiveGameDriver("run-1", MakeCombatState());
        var client = new FakeBridgeClient();
        using var controller = new LiveModController(driver, client, pausePollIntervalMs: 0);
        controller.Attach();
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

    public static async Task TestRunSwitchAndFrameChangeRejectionAsync()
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
                driver.SetState("run-A", MakeCombatState(hp: 80, enemyHp: 44));
            };
            client.Responses.Enqueue(new DecideResponse(0, "Play", 20, Paused: true, Execute: true, StepGranted: true, StepId: "step-frame-change"));
            var ok = await controller.StepOnceAsync();
            Assert(!ok && driver.ExecutedActions.Count == 0, "Frame change must reject stale decision");
            Assert(client.RefundedStepIds.Contains("step-frame-change"), "Frame change must refund granted step token");
        }
    }

    public static async Task TestDisposeDuringStepDelayDoesNotThrowObjectDisposedAsync()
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

    public static async Task TestCrossRunExecutorRebindIdleWaitAndDisposeAsync()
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

    public static async Task TestBridgePausedReasonReportedAndPolledAsync()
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

    public static async Task TestFailureRefundKeepsPollingAndBoundsRetriesWithControlledTimerAsync()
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

    public static async Task TestDecideResponseParsingAndJsonExceptionRecoveryAsync()
    {
        // 1. Valid response with extra fields (matching `autospire play` JSON) parses cleanly.
        var full = BridgeHttpClient.ParseDecideResponse(
            """{"action_index":1,"action_label":"End Turn","step_delay_ms":50,"paused":true,"execute":true,"step_granted":true,"step_id":"step-7","pause_reason":null,"top_k":[],"critic":{"value":0.5}}""");
        Assert(full != null && full.ActionIndex == 1 && full.ActionLabel == "End Turn" && full.StepDelayMs == 50
            && full.Paused && full.Execute && full.StepGranted && full.StepId == "step-7",
            "Full DecideResponse JSON must deserialize all annotated fields");

        // 2. Minimal response with only required action_index fills safe defaults.
        var minimal = BridgeHttpClient.ParseDecideResponse("""{"action_index":0,"action_label":null}""");
        Assert(minimal != null && minimal.ActionIndex == 0 && minimal.ActionLabel == "" && minimal.StepDelayMs == 0
            && !minimal.Paused && !minimal.Execute && !minimal.StepGranted,
            "Minimal DecideResponse JSON must supply safe defaults");

        // 3. Invalid JSON throws JsonException.
        var invalidThrew = false;
        try { BridgeHttpClient.ParseDecideResponse("{not json"); }
        catch (JsonException) { invalidThrew = true; }
        Assert(invalidThrew, "Invalid JSON must throw JsonException");

        // 4. Missing required action_index throws JsonException.
        var missingFieldThrew = false;
        try { BridgeHttpClient.ParseDecideResponse("""{"paused":true,"execute":false}"""); }
        catch (JsonException) { missingFieldThrew = true; }
        Assert(missingFieldThrew, "Missing required action_index must throw JsonException");

        // 5. LiveModController catches JsonException via TryDecideAsync and keeps pause polling alive.
        var driver = new FakeLiveGameDriver("run-json", MakeCombatState());
        var client = new FakeBridgeClient { NextDecideException = new JsonException("malformed payload") };
        var timer = new ManualPausePollTimer();
        using var controller = new LiveModController(driver, client, pausePollIntervalMs: 100, pausePollTimer: timer);
        controller.Start();
        await Task.Delay(30);
        Assert(timer.HasPendingCallback, "JsonException during DecideAsync must be caught and schedule pause poll");
    }

    public static async Task TestLiveModAgainstRealPlayServerAsync(string playUrl, string? stateFixturePath)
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
}
