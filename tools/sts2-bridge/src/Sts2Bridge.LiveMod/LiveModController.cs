using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Bridge.Core;

namespace Sts2Bridge.LiveMod;

public sealed record LiveStateSnapshot(
    string RunIdentity,
    string FrameFingerprint,
    PublicStatePayload Payload,
    ReadOnlyMemory<byte> SerializedJson = default
);

public interface ILiveGameDriver : IDisposable
{
    event Action? InteractiveStateChanged;
    void Attach();
    void Detach();
    bool TryCaptureSnapshot(out LiveStateSnapshot? snapshot);
    Task<(bool Ok, string? Error)> ExecuteAsync(LiveStateSnapshot snapshot, CandidateAction action, CancellationToken ct = default);
    void PostToGameThread(Action callback);
}

public interface IPausePollTimer : IDisposable
{
    void ScheduleOnce(int delayMs, Action callback);
    void Cancel();
}

internal sealed class SystemPausePollTimer : IPausePollTimer
{
    private readonly object _gate = new();
    private Timer? _timer;
    private Action? _callback;
    private bool _disposed;

    public void ScheduleOnce(int delayMs, Action callback)
    {
        lock (_gate)
        {
            if (_disposed) return;
            _callback = callback;
            _timer ??= new Timer(OnTick, null, Timeout.Infinite, Timeout.Infinite);
            _timer.Change(Math.Max(0, delayMs), Timeout.Infinite);
        }
    }

    public void Cancel()
    {
        lock (_gate)
        {
            _callback = null;
            if (!_disposed && _timer != null)
                _timer.Change(Timeout.Infinite, Timeout.Infinite);
        }
    }

    private void OnTick(object? _)
    {
        Action? cb;
        lock (_gate)
        {
            if (_disposed) return;
            cb = _callback;
            _callback = null;
        }
        cb?.Invoke();
    }

    public void Dispose()
    {
        Timer? toDispose;
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _callback = null;
            toDispose = _timer;
            _timer = null;
        }
        toDispose?.Dispose();
    }
}

public interface IActionExecutorHandle
{
    event Action? AfterActionExecuted;
    bool IsRunning { get; }
    Task FinishedExecutingActions();
}

public interface ICombatTrackerHandle
{
    event Action? CombatStateChanged;
}

public interface ILiveRuntimeEventBridge
{
    event Action? RunLifecycleChanged;
    event Action? InteractiveEventRaised;
    IActionExecutorHandle? CurrentActionExecutor { get; }
    ICombatTrackerHandle? CurrentCombatTracker { get; }
    void AttachCore();
    void DetachCore();
}

internal sealed class Sts2ActionExecutorHandle : IActionExecutorHandle
{
    private readonly ActionExecutor _executor;
    private readonly object _gate = new();
    private event Action? _afterActionExecuted;
    private bool _wired;

    public Sts2ActionExecutorHandle(ActionExecutor executor)
    {
        _executor = executor;
    }

    public ActionExecutor Raw => _executor;

    public event Action? AfterActionExecuted
    {
        add
        {
            lock (_gate)
            {
                _afterActionExecuted += value;
                if (!_wired && _afterActionExecuted != null)
                {
                    _executor.AfterActionExecuted += OnAfterActionExecuted;
                    _wired = true;
                }
            }
        }
        remove
        {
            lock (_gate)
            {
                _afterActionExecuted -= value;
                if (_wired && _afterActionExecuted == null)
                {
                    _executor.AfterActionExecuted -= OnAfterActionExecuted;
                    _wired = false;
                }
            }
        }
    }

    public bool IsRunning => _executor.IsRunning;

    public Task FinishedExecutingActions() => _executor.FinishedExecutingActions();

    private void OnAfterActionExecuted(GameAction _) => _afterActionExecuted?.Invoke();
}

internal sealed class Sts2CombatTrackerHandle : ICombatTrackerHandle
{
    private readonly CombatStateTracker _tracker;
    private readonly object _gate = new();
    private event Action? _combatStateChanged;
    private bool _wired;

    public Sts2CombatTrackerHandle(CombatStateTracker tracker)
    {
        _tracker = tracker;
    }

    public CombatStateTracker Raw => _tracker;

    public event Action? CombatStateChanged
    {
        add
        {
            lock (_gate)
            {
                _combatStateChanged += value;
                if (!_wired && _combatStateChanged != null)
                {
                    _tracker.CombatStateChanged += OnCombatStateChanged;
                    _wired = true;
                }
            }
        }
        remove
        {
            lock (_gate)
            {
                _combatStateChanged -= value;
                if (_wired && _combatStateChanged == null)
                {
                    _tracker.CombatStateChanged -= OnCombatStateChanged;
                    _wired = false;
                }
            }
        }
    }

    private void OnCombatStateChanged(CombatState _) => _combatStateChanged?.Invoke();
}

internal sealed class Sts2RuntimeEventBridge : ILiveRuntimeEventBridge
{
    private readonly ConditionalWeakTable<ActionExecutor, Sts2ActionExecutorHandle> _executorHandles = new();
    private readonly ConditionalWeakTable<CombatStateTracker, Sts2CombatTrackerHandle> _trackerHandles = new();

    public event Action? RunLifecycleChanged;
    public event Action? InteractiveEventRaised;

    public IActionExecutorHandle? CurrentActionExecutor
    {
        get
        {
            var exec = RunManager.Instance.ActionExecutor;
            return exec == null ? null : _executorHandles.GetValue(exec, e => new Sts2ActionExecutorHandle(e));
        }
    }

    public ICombatTrackerHandle? CurrentCombatTracker
    {
        get
        {
            var tracker = CombatManager.Instance.StateTracker;
            return tracker == null ? null : _trackerHandles.GetValue(tracker, t => new Sts2CombatTrackerHandle(t));
        }
    }

    public void AttachCore()
    {
        var runManager = RunManager.Instance;
        runManager.RunStarted += OnRunStarted;
        runManager.ActEntered += OnRunLifecycle;
        runManager.RoomEntered += OnInteractive;
        runManager.RoomExited += OnInteractive;
        runManager.MapChanged += OnMapChanged;
        runManager.OnIsChangingRoomsModified += OnInteractive;

        var combatManager = CombatManager.Instance;
        combatManager.CombatSetUp += OnCombatLifecycle;
        combatManager.CombatBegan += OnCombatLifecycle;
        combatManager.CombatEnded += OnCombatEnded;
        combatManager.TurnStarted += OnCombatEvent;
        combatManager.PlayerActionsDisabledChanged += OnCombatEvent;
    }

    public void DetachCore()
    {
        var runManager = RunManager.Instance;
        runManager.RunStarted -= OnRunStarted;
        runManager.ActEntered -= OnRunLifecycle;
        runManager.RoomEntered -= OnInteractive;
        runManager.RoomExited -= OnInteractive;
        runManager.MapChanged -= OnMapChanged;
        runManager.OnIsChangingRoomsModified -= OnInteractive;

        var combatManager = CombatManager.Instance;
        combatManager.CombatSetUp -= OnCombatLifecycle;
        combatManager.CombatBegan -= OnCombatLifecycle;
        combatManager.CombatEnded -= OnCombatEnded;
        combatManager.TurnStarted -= OnCombatEvent;
        combatManager.PlayerActionsDisabledChanged -= OnCombatEvent;
    }

    private void OnRunStarted(RunState _) => RunLifecycleChanged?.Invoke();
    private void OnRunLifecycle() => RunLifecycleChanged?.Invoke();
    private void OnCombatLifecycle(CombatState _) => RunLifecycleChanged?.Invoke();
    private void OnMapChanged(bool _) => InteractiveEventRaised?.Invoke();
    private void OnCombatEvent(CombatState _) => InteractiveEventRaised?.Invoke();
    private void OnCombatEnded(CombatRoom _) => InteractiveEventRaised?.Invoke();
    private void OnInteractive() => InteractiveEventRaised?.Invoke();
}

/// <summary>
/// Manages dynamic cross-run / cross-save subscriptions to rebuilt ActionExecutor and
/// CombatStateTracker instances, keeps actual subscribed object references for clean unbinding,
/// and waits for in-flight action queues to become idle before re-triggering.
/// </summary>
public sealed class LiveEventSubscriptionCoordinator : IDisposable
{
    private readonly ILiveRuntimeEventBridge _bridge;
    private readonly Action<Action> _postToGameThread;
    private readonly object _gate = new();

    private IActionExecutorHandle? _boundExecutor;
    private ICombatTrackerHandle? _boundTracker;
    private Task? _pendingIdleWait;
    private bool _attached;
    private bool _disposed;

    public event Action? InteractiveStateChanged;

    public LiveEventSubscriptionCoordinator(
        ILiveRuntimeEventBridge bridge,
        Action<Action> postToGameThread)
    {
        _bridge = bridge ?? throw new ArgumentNullException(nameof(bridge));
        _postToGameThread = postToGameThread ?? throw new ArgumentNullException(nameof(postToGameThread));
    }

    public IActionExecutorHandle? BoundExecutor
    {
        get { lock (_gate) return _boundExecutor; }
    }

    public ICombatTrackerHandle? BoundTracker
    {
        get { lock (_gate) return _boundTracker; }
    }

    public void Attach()
    {
        lock (_gate)
        {
            if (_disposed || _attached) return;
            _bridge.RunLifecycleChanged += OnRunLifecycleChanged;
            _bridge.InteractiveEventRaised += OnInteractiveEventRaised;
            _bridge.AttachCore();
            _attached = true;
            RebindDynamicSubscriptionsLocked();
        }
    }

    public void RebindDynamicSubscriptions()
    {
        lock (_gate)
        {
            if (_disposed || !_attached) return;
            RebindDynamicSubscriptionsLocked();
        }
    }

    public void Detach()
    {
        lock (_gate)
        {
            if (!_attached) return;
            _attached = false;
            try
            {
                _bridge.RunLifecycleChanged -= OnRunLifecycleChanged;
                _bridge.InteractiveEventRaised -= OnInteractiveEventRaised;
                _bridge.DetachCore();
            }
            catch (Exception)
            {
                // Best-effort cleanup during game shutdown.
            }
            UnbindExecutorLocked();
            UnbindTrackerLocked();
            _pendingIdleWait = null;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
        }
        Detach();
    }

    private void RebindDynamicSubscriptionsLocked()
    {
        var currentExec = _bridge.CurrentActionExecutor;
        if (!ReferenceEquals(currentExec, _boundExecutor))
        {
            UnbindExecutorLocked();
            if (currentExec != null)
            {
                currentExec.AfterActionExecuted += OnActionExecuted;
                _boundExecutor = currentExec;
            }
            _pendingIdleWait = null;
        }

        var currentTracker = _bridge.CurrentCombatTracker;
        if (!ReferenceEquals(currentTracker, _boundTracker))
        {
            UnbindTrackerLocked();
            if (currentTracker != null)
            {
                currentTracker.CombatStateChanged += OnInteractiveEventRaised;
                _boundTracker = currentTracker;
            }
        }
    }

    private void UnbindExecutorLocked()
    {
        if (_boundExecutor != null)
        {
            try
            {
                _boundExecutor.AfterActionExecuted -= OnActionExecuted;
            }
            catch (Exception)
            {
            }
            _boundExecutor = null;
        }
    }

    private void UnbindTrackerLocked()
    {
        if (_boundTracker != null)
        {
            try
            {
                _boundTracker.CombatStateChanged -= OnInteractiveEventRaised;
            }
            catch (Exception)
            {
            }
            _boundTracker = null;
        }
    }

    private void OnRunLifecycleChanged()
    {
        RebindDynamicSubscriptions();
        NotifyOrWaitForIdle();
    }

    private void OnInteractiveEventRaised()
    {
        RebindDynamicSubscriptions();
        NotifyOrWaitForIdle();
    }

    private void OnActionExecuted()
    {
        RebindDynamicSubscriptions();
        NotifyOrWaitForIdle();
    }

    private void NotifyOrWaitForIdle()
    {
        IActionExecutorHandle? runningExecutor = null;
        lock (_gate)
        {
            if (_disposed || !_attached) return;
            RebindDynamicSubscriptionsLocked();
            if (_boundExecutor is { IsRunning: true })
            {
                runningExecutor = _boundExecutor;
            }
        }

        if (runningExecutor != null)
        {
            ScheduleIdleWakeup(runningExecutor);
        }

        InteractiveStateChanged?.Invoke();
    }

    private void ScheduleIdleWakeup(IActionExecutorHandle executor)
    {
        Task waitTask;
        lock (_gate)
        {
            if (_disposed || !_attached) return;
            if (_pendingIdleWait is { IsCompleted: false })
                return;
            try
            {
                waitTask = executor.FinishedExecutingActions();
            }
            catch (Exception)
            {
                return;
            }
            _pendingIdleWait = waitTask;
        }

        _ = waitTask.ContinueWith(_ =>
        {
            bool shouldNotify;
            lock (_gate)
            {
                if (ReferenceEquals(_pendingIdleWait, waitTask))
                    _pendingIdleWait = null;
                shouldNotify = _attached && !_disposed;
            }
            if (!shouldNotify) return;
            _postToGameThread(() =>
            {
                lock (_gate)
                {
                    if (!_attached || _disposed) return;
                    RebindDynamicSubscriptionsLocked();
                }
                InteractiveStateChanged?.Invoke();
            });
        }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
    }
}

/// <summary>
/// Real STS2 game-thread event adapter binding RunManager / CombatManager / ActionExecutor events.
/// Rebinds rebuilt ActionExecutor / CombatStateTracker across runs and loads, and waits for
/// in-flight action queues to drain before re-triggering.
/// </summary>
public sealed class Sts2LiveGameDriver : ILiveGameDriver
{
    private readonly ConditionalWeakTable<RunState, string> _runIds = new();
    private readonly object _gate = new();
    private readonly LiveEventSubscriptionCoordinator _subscriptions;
    private SynchronizationContext? _gameSyncContext;
    private bool _disposed;

    public event Action? InteractiveStateChanged;

    public Sts2LiveGameDriver()
        : this(new Sts2RuntimeEventBridge())
    {
    }

    public Sts2LiveGameDriver(ILiveRuntimeEventBridge eventBridge)
    {
        _subscriptions = new LiveEventSubscriptionCoordinator(eventBridge, PostToGameThread);
        _subscriptions.InteractiveStateChanged += OnSubscriptionInteractiveChanged;
    }

    public void Attach()
    {
        CaptureSyncContext();
        _subscriptions.Attach();
    }

    public void Detach()
    {
        _subscriptions.Detach();
    }

    public bool TryCaptureSnapshot(out LiveStateSnapshot? snapshot)
    {
        snapshot = null;
        CaptureSyncContext();
        _subscriptions.RebindDynamicSubscriptions();
        var runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null || runState.IsGameOver)
            return false;

        PublicStatePayload payload;
        try
        {
            payload = PublicStateExporter.Export(runState);
        }
        catch (Exception)
        {
            return false;
        }

        var runId = _runIds.GetValue(runState, _ => Guid.NewGuid().ToString("N"));
        var (fingerprint, utf8Json) = LiveModController.SerializeAndFingerprint(payload);
        snapshot = new LiveStateSnapshot(runId, fingerprint, payload, utf8Json);
        return true;
    }

    public async Task<(bool Ok, string? Error)> ExecuteAsync(
        LiveStateSnapshot snapshot,
        CandidateAction action,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        var runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null || runState.IsGameOver)
            return (false, "No active run");

        var currentRunId = _runIds.GetValue(runState, _ => Guid.NewGuid().ToString("N"));
        if (!string.Equals(currentRunId, snapshot.RunIdentity, StringComparison.Ordinal))
            return (false, "Run identity changed before execution");

        return await GameActionExecutor.ExecuteAsync(runState, action);
    }

    public void PostToGameThread(Action callback)
    {
        SynchronizationContext? ctx;
        lock (_gate)
        {
            ctx = _gameSyncContext;
        }
        if (ctx != null && SynchronizationContext.Current != ctx)
        {
            ctx.Post(_ => callback(), null);
        }
        else
        {
            callback();
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
        }
        _subscriptions.InteractiveStateChanged -= OnSubscriptionInteractiveChanged;
        _subscriptions.Dispose();
    }

    private void CaptureSyncContext()
    {
        if (SynchronizationContext.Current != null)
        {
            lock (_gate)
            {
                _gameSyncContext = SynchronizationContext.Current;
            }
        }
    }

    private void OnSubscriptionInteractiveChanged()
    {
        CaptureSyncContext();
        InteractiveStateChanged?.Invoke();
    }
}

/// <summary>
/// Thin Steam STS2 live-play driver. Binds game-thread interactive events, queries `autospire play`
/// over localhost HTTP, reports live pause reasons, distinguishes single-step execution grants from
/// persistent pause state, re-verifies run/frame/candidate identity after async waits, keeps control
/// polling alive after failures, and bounds repeated retries of a failing action.
/// </summary>
public sealed class LiveModController : IDisposable
{
    public const int DefaultMaxConsecutiveActionFailures = 3;

    private enum ExecutionAttemptOutcome
    {
        Executed,
        StaleOrCancelled,
        ExecutionFailed,
    }

    private readonly ILiveGameDriver _driver;
    private readonly IBridgeDecideClient _client;
    private readonly IPausePollTimer _pausePollTimer;
    private readonly int _pausePollIntervalMs;
    private readonly int _maxConsecutiveActionFailures;
    private readonly object _lifecycleLock = new();

    private CancellationTokenSource? _runCts;
    private bool _attached;
    private volatile bool _enabled;
    private volatile bool _disposed;
    private int _inFlight;
    private int _pendingTrigger;

    // Tracks repeated failures of the exact same (run, frame, action) to prevent tight retry loops.
    private string? _failedRunIdentity;
    private string? _failedFrameFingerprint;
    private int _failedActionIndex = -1;
    private int _consecutiveActionFailures;

    public LiveModController(string endpoint = "http://127.0.0.1:8765", int pausePollIntervalMs = 250)
        : this(
            new Sts2LiveGameDriver(),
            new BridgeHttpClient(endpoint),
            pausePollIntervalMs,
            pausePollTimer: null,
            maxConsecutiveActionFailures: DefaultMaxConsecutiveActionFailures)
    {
    }

    public LiveModController(
        ILiveGameDriver driver,
        IBridgeDecideClient client,
        int pausePollIntervalMs = 250,
        IPausePollTimer? pausePollTimer = null,
        int maxConsecutiveActionFailures = DefaultMaxConsecutiveActionFailures)
    {
        _driver = driver ?? throw new ArgumentNullException(nameof(driver));
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _pausePollIntervalMs = Math.Max(0, pausePollIntervalMs);
        _pausePollTimer = pausePollTimer ?? new SystemPausePollTimer();
        _maxConsecutiveActionFailures = Math.Max(1, maxConsecutiveActionFailures);
    }

    public bool IsAttached => _attached;
    public bool IsDisposed => _disposed;
    public int ConsecutiveActionFailures
    {
        get { lock (_lifecycleLock) return _consecutiveActionFailures; }
    }

    public bool Enabled
    {
        get => _enabled;
        set
        {
            if (value) Start();
            else Stop();
        }
    }

    public void Attach()
    {
        lock (_lifecycleLock)
        {
            if (_disposed || _attached) return;
            _driver.InteractiveStateChanged += OnInteractiveStateChanged;
            _driver.Attach();
            _attached = true;
        }
    }

    public void Start()
    {
        lock (_lifecycleLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(LiveModController));
            if (!_attached)
            {
                _driver.InteractiveStateChanged += OnInteractiveStateChanged;
                _driver.Attach();
                _attached = true;
            }
            if (_enabled) return;
            _runCts?.Dispose();
            _runCts = new CancellationTokenSource();
            ResetFailureTrackerLocked();
            _enabled = true;
        }
        ScheduleStepOnGameThread();
    }

    public void Stop()
    {
        CancellationTokenSource? toCancel;
        lock (_lifecycleLock)
        {
            _enabled = false;
            Interlocked.Exchange(ref _pendingTrigger, 0);
            _pausePollTimer.Cancel();
            ResetFailureTrackerLocked();
            toCancel = _runCts;
            _runCts = null;
        }
        if (toCancel != null)
        {
            try { toCancel.Cancel(); } catch (ObjectDisposedException) { }
            toCancel.Dispose();
        }
    }

    public async Task<bool> StepOnceAsync(CancellationToken ct = default)
    {
        if (!_enabled || _disposed) return false;
        if (Interlocked.Exchange(ref _inFlight, 1) != 0)
            return false;

        CancellationTokenSource? linked = null;
        DecideResponse? decision = null;
        var executed = false;

        try
        {
            CancellationToken runToken;
            lock (_lifecycleLock)
            {
                if (!_enabled || _disposed || _runCts == null) return false;
                runToken = _runCts.Token;
            }
            linked = CancellationTokenSource.CreateLinkedTokenSource(ct, runToken);
            var token = linked.Token;

            var initial = await RunOnGameThreadAsync(() =>
                _driver.TryCaptureSnapshot(out var snap) ? snap : null, token);
            if (initial == null || initial.Payload.Terminal)
                return false;

            // Reset per-frame failure tracker whenever run or frame moves on.
            lock (_lifecycleLock)
            {
                if (!string.Equals(_failedRunIdentity, initial.RunIdentity, StringComparison.Ordinal) ||
                    !string.Equals(_failedFrameFingerprint, initial.FrameFingerprint, StringComparison.Ordinal))
                {
                    ResetFailureTrackerLocked();
                }
            }

            // Report bridge-side paused frames (e.g. action_running, unsupported_phase) to the
            // server instead of silently dropping them, and keep polling so transient pauses recover.
            if (initial.Payload.Paused)
            {
                try
                {
                    await _client.DecideAsync(initial.Payload, initial.SerializedJson, token);
                }
                catch (HttpRequestException)
                {
                }
                catch (TaskCanceledException)
                {
                }
                catch (ObjectDisposedException)
                {
                }
                catch (JsonException)
                {
                }
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            if (initial.Payload.Candidates.Count == 0)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            try
            {
                decision = await _client.DecideAsync(initial.Payload, initial.SerializedJson, token);
            }
            catch (HttpRequestException)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }
            catch (TaskCanceledException)
            {
                if (_enabled && !_disposed && !runToken.IsCancellationRequested)
                    SchedulePausePoll();
                return false;
            }
            catch (ObjectDisposedException)
            {
                return false;
            }
            catch (JsonException)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            if (decision == null)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            var canExecute = decision.Execute
                && (!decision.Paused || decision.StepGranted)
                && decision.ActionIndex >= 0
                && decision.ActionIndex < initial.Payload.Candidates.Count;

            if (!canExecute)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            // Prevent infinite retry loops when the same action on the same unchanged frame has
            // already exhausted its retry budget.
            bool retryBudgetExhausted;
            lock (_lifecycleLock)
            {
                retryBudgetExhausted =
                    string.Equals(_failedRunIdentity, initial.RunIdentity, StringComparison.Ordinal)
                    && string.Equals(_failedFrameFingerprint, initial.FrameFingerprint, StringComparison.Ordinal)
                    && _failedActionIndex == decision.ActionIndex
                    && _consecutiveActionFailures >= _maxConsecutiveActionFailures;
            }
            if (retryBudgetExhausted)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            var chosenCandidate = initial.Payload.Candidates[decision.ActionIndex];

            if (decision.StepDelayMs > 0)
            {
                try
                {
                    await Task.Delay(decision.StepDelayMs, token);
                }
                catch (OperationCanceledException)
                {
                    await RefundGrantedStepIfNeededAsync(decision);
                    return false;
                }
            }

            // Re-verify run identity, frame fingerprint, and candidate identity on the game thread
            // after HTTP round-trip and step delay before executing.
            ExecutionAttemptOutcome outcome;
            try
            {
                outcome = await RunOnGameThreadAsync(async () =>
                {
                    if (!_enabled || _disposed || token.IsCancellationRequested)
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    if (!_driver.TryCaptureSnapshot(out var current) || current == null)
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    if (current.Payload.Terminal || current.Payload.Paused)
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    if (!string.Equals(current.RunIdentity, initial.RunIdentity, StringComparison.Ordinal))
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    if (!string.Equals(current.FrameFingerprint, initial.FrameFingerprint, StringComparison.Ordinal))
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    if (decision.ActionIndex < 0 || decision.ActionIndex >= current.Payload.Candidates.Count)
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    var currentCandidate = current.Payload.Candidates[decision.ActionIndex];
                    if (!CandidateMatches(currentCandidate, chosenCandidate))
                        return ExecutionAttemptOutcome.StaleOrCancelled;

                    var (execOk, _) = await _driver.ExecuteAsync(current, currentCandidate, token);
                    return execOk
                        ? ExecutionAttemptOutcome.Executed
                        : ExecutionAttemptOutcome.ExecutionFailed;
                }, token);
            }
            catch (OperationCanceledException)
            {
                outcome = ExecutionAttemptOutcome.StaleOrCancelled;
            }
            catch (Exception)
            {
                outcome = ExecutionAttemptOutcome.ExecutionFailed;
            }

            if (outcome != ExecutionAttemptOutcome.Executed)
            {
                bool shouldRefund = true;
                if (outcome == ExecutionAttemptOutcome.ExecutionFailed)
                {
                    lock (_lifecycleLock)
                    {
                        if (string.Equals(_failedRunIdentity, initial.RunIdentity, StringComparison.Ordinal)
                            && string.Equals(_failedFrameFingerprint, initial.FrameFingerprint, StringComparison.Ordinal)
                            && _failedActionIndex == decision.ActionIndex)
                        {
                            _consecutiveActionFailures++;
                        }
                        else
                        {
                            _failedRunIdentity = initial.RunIdentity;
                            _failedFrameFingerprint = initial.FrameFingerprint;
                            _failedActionIndex = decision.ActionIndex;
                            _consecutiveActionFailures = 1;
                        }
                        // Stop refunding once the retry budget is exhausted so a persistently
                        // broken action cannot loop forever on a single step token.
                        shouldRefund = _consecutiveActionFailures < _maxConsecutiveActionFailures;
                    }
                }
                if (shouldRefund)
                {
                    await RefundGrantedStepIfNeededAsync(decision);
                }
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            lock (_lifecycleLock)
            {
                ResetFailureTrackerLocked();
            }
            executed = true;
            if (decision.Paused && _enabled && !_disposed)
                SchedulePausePoll();
            return true;
        }
        finally
        {
            linked?.Dispose();
            Interlocked.Exchange(ref _inFlight, 0);
            if (_enabled && !_disposed && (Interlocked.Exchange(ref _pendingTrigger, 0) != 0 || (executed && decision != null && !decision.Paused)))
            {
                ScheduleStepOnGameThread();
            }
        }
    }

    public static (string Fingerprint, ReadOnlyMemory<byte> Utf8Json) SerializeAndFingerprint(PublicStatePayload payload)
    {
        var bytes = JsonSerializer.SerializeToUtf8Bytes(payload);
        var hash = SHA256.HashData(bytes);
        return (Convert.ToHexString(hash), bytes);
    }

    public static string ComputeFrameFingerprint(PublicStatePayload payload)
    {
        return SerializeAndFingerprint(payload).Fingerprint;
    }

    public static bool CandidateMatches(CandidateAction a, CandidateAction b)
    {
        return a.Index == b.Index
            && string.Equals(a.Kind, b.Kind, StringComparison.Ordinal)
            && string.Equals(a.SourceRef, b.SourceRef, StringComparison.Ordinal)
            && string.Equals(a.TargetRef, b.TargetRef, StringComparison.Ordinal)
            && string.Equals(a.CardId, b.CardId, StringComparison.Ordinal)
            && string.Equals(a.TargetId, b.TargetId, StringComparison.Ordinal)
            && a.PotionSlot == b.PotionSlot
            && a.OptionIndex == b.OptionIndex
            && CoordsEqual(a.Coord, b.Coord);
    }

    private void ResetFailureTrackerLocked()
    {
        _failedRunIdentity = null;
        _failedFrameFingerprint = null;
        _failedActionIndex = -1;
        _consecutiveActionFailures = 0;
    }

    private static bool CoordsEqual(int[]? a, int[]? b)
    {
        if (ReferenceEquals(a, b)) return true;
        if (a == null || b == null || a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    private async Task RefundGrantedStepIfNeededAsync(DecideResponse decision)
    {
        if (_disposed) return;
        if (decision.StepGranted && !string.IsNullOrEmpty(decision.StepId))
        {
            try
            {
                await _client.RefundStepAsync(decision.StepId, CancellationToken.None);
            }
            catch (ObjectDisposedException)
            {
            }
        }
    }

    private void OnInteractiveStateChanged()
    {
        if (!_enabled || _disposed) return;
        if (Volatile.Read(ref _inFlight) != 0)
        {
            Interlocked.Exchange(ref _pendingTrigger, 1);
            return;
        }
        ScheduleStepOnGameThread();
    }

    private void OnPausePollTick()
    {
        if (!_enabled || _disposed) return;
        if (Volatile.Read(ref _inFlight) != 0) return;
        ScheduleStepOnGameThread();
    }

    private void SchedulePausePoll()
    {
        if (_pausePollIntervalMs <= 0 || _disposed || !_enabled) return;
        lock (_lifecycleLock)
        {
            if (_disposed || !_enabled) return;
            _pausePollTimer.ScheduleOnce(_pausePollIntervalMs, OnPausePollTick);
        }
    }

    private void ScheduleStepOnGameThread()
    {
        if (!_enabled || _disposed) return;
        _driver.PostToGameThread(() =>
        {
            if (!_enabled || _disposed) return;
            _ = StepOnceAsync();
        });
    }

    private Task<T> RunOnGameThreadAsync<T>(Func<T> func, CancellationToken ct)
    {
        if (ct.IsCancellationRequested)
            return Task.FromCanceled<T>(ct);
        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        _driver.PostToGameThread(() =>
        {
            if (ct.IsCancellationRequested)
            {
                tcs.TrySetCanceled(ct);
                return;
            }
            try
            {
                tcs.TrySetResult(func());
            }
            catch (Exception ex)
            {
                tcs.TrySetException(ex);
            }
        });
        return tcs.Task;
    }

    private Task<T> RunOnGameThreadAsync<T>(Func<Task<T>> func, CancellationToken ct)
    {
        if (ct.IsCancellationRequested)
            return Task.FromCanceled<T>(ct);
        var tcs = new TaskCompletionSource<T>(TaskCreationOptions.RunContinuationsAsynchronously);
        _driver.PostToGameThread(async () =>
        {
            if (ct.IsCancellationRequested)
            {
                tcs.TrySetCanceled(ct);
                return;
            }
            try
            {
                var res = await func();
                tcs.TrySetResult(res);
            }
            catch (OperationCanceledException)
            {
                tcs.TrySetCanceled(ct);
            }
            catch (Exception ex)
            {
                tcs.TrySetException(ex);
            }
        });
        return tcs.Task;
    }

    public void Dispose()
    {
        bool shouldDetach;
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            _disposed = true;
            shouldDetach = _attached;
            _attached = false;
        }
        Stop();
        if (shouldDetach)
        {
            _driver.InteractiveStateChanged -= OnInteractiveStateChanged;
            _driver.Detach();
        }
        _pausePollTimer.Dispose();
        _driver.Dispose();
        _client.Dispose();
    }
}
