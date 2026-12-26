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
    PublicStatePayload Payload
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

/// <summary>
/// Real STS2 game-thread event adapter binding RunManager / CombatManager / ActionExecutor events.
/// </summary>
public sealed class Sts2LiveGameDriver : ILiveGameDriver
{
    private readonly ConditionalWeakTable<RunState, string> _runIds = new();
    private readonly object _gate = new();
    private SynchronizationContext? _gameSyncContext;
    private bool _attached;
    private bool _disposed;

    public event Action? InteractiveStateChanged;

    public void Attach()
    {
        lock (_gate)
        {
            if (_disposed || _attached) return;
            CaptureSyncContext();

            var runManager = RunManager.Instance;
            runManager.RunStarted += OnRunStarted;
            runManager.RoomEntered += OnGameStateChanged;
            runManager.RoomExited += OnGameStateChanged;
            runManager.MapChanged += OnMapChanged;
            runManager.OnIsChangingRoomsModified += OnGameStateChanged;
            if (runManager.ActionExecutor != null)
                runManager.ActionExecutor.AfterActionExecuted += OnActionExecuted;

            var combatManager = CombatManager.Instance;
            combatManager.CombatBegan += OnCombatEvent;
            combatManager.CombatEnded += OnCombatEnded;
            combatManager.TurnStarted += OnCombatEvent;
            combatManager.PlayerActionsDisabledChanged += OnCombatEvent;
            if (combatManager.StateTracker != null)
                combatManager.StateTracker.CombatStateChanged += OnCombatEvent;

            _attached = true;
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
                var runManager = RunManager.Instance;
                runManager.RunStarted -= OnRunStarted;
                runManager.RoomEntered -= OnGameStateChanged;
                runManager.RoomExited -= OnGameStateChanged;
                runManager.MapChanged -= OnMapChanged;
                runManager.OnIsChangingRoomsModified -= OnGameStateChanged;
                if (runManager.ActionExecutor != null)
                    runManager.ActionExecutor.AfterActionExecuted -= OnActionExecuted;

                var combatManager = CombatManager.Instance;
                combatManager.CombatBegan -= OnCombatEvent;
                combatManager.CombatEnded -= OnCombatEnded;
                combatManager.TurnStarted -= OnCombatEvent;
                combatManager.PlayerActionsDisabledChanged -= OnCombatEvent;
                if (combatManager.StateTracker != null)
                    combatManager.StateTracker.CombatStateChanged -= OnCombatEvent;
            }
            catch (Exception)
            {
                // Best-effort cleanup during game shutdown.
            }
        }
    }

    public bool TryCaptureSnapshot(out LiveStateSnapshot? snapshot)
    {
        snapshot = null;
        CaptureSyncContext();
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
        var fingerprint = LiveModController.ComputeFrameFingerprint(payload);
        snapshot = new LiveStateSnapshot(runId, fingerprint, payload);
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
        Detach();
    }

    private void CaptureSyncContext()
    {
        if (SynchronizationContext.Current != null)
            _gameSyncContext = SynchronizationContext.Current;
    }

    private void OnRunStarted(RunState _) => NotifyInteractive();
    private void OnMapChanged(bool _) => NotifyInteractive();
    private void OnActionExecuted(GameAction _) => NotifyInteractive();
    private void OnCombatEvent(CombatState _) => NotifyInteractive();
    private void OnCombatEnded(CombatRoom _) => NotifyInteractive();
    private void OnGameStateChanged() => NotifyInteractive();

    private void NotifyInteractive()
    {
        CaptureSyncContext();
        InteractiveStateChanged?.Invoke();
    }
}

/// <summary>
/// Thin Steam STS2 live-play driver. Binds game-thread interactive events, queries `autospire play`
/// over localhost HTTP, distinguishes single-step execution grants from persistent pause state,
/// re-verifies run/frame/candidate identity after async waits, and refunds unused step tokens on failure.
/// </summary>
public sealed class LiveModController : IDisposable
{
    private readonly ILiveGameDriver _driver;
    private readonly IBridgeDecideClient _client;
    private readonly int _pausePollIntervalMs;
    private readonly object _lifecycleLock = new();
    private readonly Timer _pausePollTimer;

    private CancellationTokenSource? _runCts;
    private bool _attached;
    private volatile bool _enabled;
    private volatile bool _disposed;
    private int _inFlight;
    private int _pendingTrigger;

    public LiveModController(string endpoint = "http://127.0.0.1:8765", int pausePollIntervalMs = 250)
        : this(new Sts2LiveGameDriver(), new BridgeHttpClient(endpoint), pausePollIntervalMs)
    {
    }

    public LiveModController(
        ILiveGameDriver driver,
        IBridgeDecideClient client,
        int pausePollIntervalMs = 250)
    {
        _driver = driver ?? throw new ArgumentNullException(nameof(driver));
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _pausePollIntervalMs = Math.Max(0, pausePollIntervalMs);
        _pausePollTimer = new Timer(_ => OnPausePollTick(), null, Timeout.Infinite, Timeout.Infinite);
    }

    public bool IsAttached => _attached;
    public bool IsDisposed => _disposed;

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
            _pausePollTimer.Change(Timeout.Infinite, Timeout.Infinite);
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
            if (initial == null || initial.Payload.Terminal || initial.Payload.Paused || initial.Payload.Candidates.Count == 0)
                return false;

            try
            {
                decision = await _client.DecideAsync(initial.Payload, token);
            }
            catch (HttpRequestException)
            {
                return false;
            }
            catch (TaskCanceledException)
            {
                return false;
            }
            catch (ObjectDisposedException)
            {
                return false;
            }
            catch (JsonException)
            {
                return false;
            }

            if (decision == null)
                return false;

            var canExecute = decision.Execute
                && (!decision.Paused || decision.StepGranted)
                && decision.ActionIndex >= 0
                && decision.ActionIndex < initial.Payload.Candidates.Count;

            if (!canExecute)
            {
                if (decision.Paused && _enabled && !_disposed)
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
            bool ok;
            try
            {
                ok = await RunOnGameThreadAsync(async () =>
                {
                    if (!_enabled || _disposed || token.IsCancellationRequested)
                        return false;

                    if (!_driver.TryCaptureSnapshot(out var current) || current == null)
                        return false;

                    if (current.Payload.Terminal || current.Payload.Paused)
                        return false;

                    if (!string.Equals(current.RunIdentity, initial.RunIdentity, StringComparison.Ordinal))
                        return false;

                    if (!string.Equals(current.FrameFingerprint, initial.FrameFingerprint, StringComparison.Ordinal))
                        return false;

                    if (decision.ActionIndex < 0 || decision.ActionIndex >= current.Payload.Candidates.Count)
                        return false;

                    var currentCandidate = current.Payload.Candidates[decision.ActionIndex];
                    if (!CandidateMatches(currentCandidate, chosenCandidate))
                        return false;

                    var (execOk, _) = await _driver.ExecuteAsync(current, currentCandidate, token);
                    return execOk;
                }, token);
            }
            catch (Exception)
            {
                ok = false;
            }

            if (!ok)
            {
                await RefundGrantedStepIfNeededAsync(decision);
                return false;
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

    public static string ComputeFrameFingerprint(PublicStatePayload payload)
    {
        var json = JsonSerializer.Serialize(payload);
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(json));
        return Convert.ToHexString(hash);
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
            _pausePollTimer.Change(_pausePollIntervalMs, Timeout.Infinite);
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
