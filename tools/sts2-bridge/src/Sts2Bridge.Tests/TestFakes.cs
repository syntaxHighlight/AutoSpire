using MegaCrit.Sts2.Core.Map;
using Sts2Bridge.Core;
using Sts2Bridge.LiveMod;

namespace Sts2Bridge.Tests;

internal static class TestHelpers
{
    public static void Assert(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException($"Assertion failed: {message}");
    }

    public static PublicStatePayload MakeCombatState(int hp = 80, int enemyHp = 50, string cardId = "CARD.STRIKE_IRONCLAD")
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
                new CandidateAction(0, BridgeProtocolConstants.ActionKind.PlayCard, $"Play {cardId} -> MONSTER.FUZZY_WURM_CRAWLER", SourceRef: "hand:0", TargetRef: "enemy:0", CardId: cardId, TargetId: "MONSTER.FUZZY_WURM_CRAWLER", OptionIndex: 0),
                new CandidateAction(1, BridgeProtocolConstants.ActionKind.EndTurn, "End Turn"),
            ],
            Deck: [],
            Map: null,
            Paused: false,
            PauseReason: null
        );
    }
}

internal sealed class FakeLiveGameDriver : ILiveGameDriver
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
        var (fingerprint, utf8Json) = LiveModController.SerializeAndFingerprint(_payload);
        snapshot = new LiveStateSnapshot(_runId, fingerprint, _payload, utf8Json);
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

internal sealed class FakeBridgeClient : IBridgeDecideClient
{
    public Queue<DecideResponse?> Responses { get; } = new();
    public List<string> RefundedStepIds { get; } = [];
    public int DecideCalls { get; private set; }
    public int CachedJsonBytesReceived { get; private set; }
    public bool Disposed { get; private set; }
    public bool ThrowOnDisposedCalls { get; set; }
    public Exception? NextDecideException { get; set; }
    public Action? OnDecide { get; set; }
    public Action<PublicStatePayload>? OnDecideState { get; set; }

    public Task<DecideResponse?> DecideAsync(PublicStatePayload state, CancellationToken ct = default)
        => DecideAsync(state, ReadOnlyMemory<byte>.Empty, ct);

    public Task<DecideResponse?> DecideAsync(PublicStatePayload state, ReadOnlyMemory<byte> serializedJson, CancellationToken ct = default)
    {
        if (Disposed && ThrowOnDisposedCalls)
            throw new ObjectDisposedException(nameof(FakeBridgeClient));
        DecideCalls++;
        if (!serializedJson.IsEmpty)
            CachedJsonBytesReceived += serializedJson.Length;
        OnDecideState?.Invoke(state);
        OnDecide?.Invoke();
        if (NextDecideException != null)
        {
            var ex = NextDecideException;
            NextDecideException = null;
            return Task.FromException<DecideResponse?>(ex);
        }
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

internal sealed class ManualPausePollTimer : IPausePollTimer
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

internal sealed class FakeActionExecutorHandle : IActionExecutorHandle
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

internal sealed class FakeCombatTrackerHandle : ICombatTrackerHandle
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

internal sealed class FakeRuntimeEventBridge : ILiveRuntimeEventBridge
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

internal sealed class FakeActMap : ActMap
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
