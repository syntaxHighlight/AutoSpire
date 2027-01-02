using System.Security.Cryptography;
using System.Text.Json;
using Sts2Bridge.Core;

namespace Sts2Bridge.LiveMod;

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
    private readonly ActionFailureTracker _failureTracker;
    private readonly int _pausePollIntervalMs;
    private readonly object _lifecycleLock = new();

    private CancellationTokenSource? _runCts;
    private bool _attached;
    private volatile bool _enabled;
    private volatile bool _disposed;
    private int _inFlight;
    private int _pendingTrigger;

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
        _failureTracker = new ActionFailureTracker(maxConsecutiveActionFailures);
    }

    public bool IsAttached => _attached;
    public bool IsDisposed => _disposed;
    public int ConsecutiveActionFailures => _failureTracker.ConsecutiveFailures;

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
            _failureTracker.Reset();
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
            _failureTracker.Reset();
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
            _failureTracker.ResetIfFrameChanged(initial.RunIdentity, initial.FrameFingerprint);

            // Report bridge-side paused frames (e.g. action_running, unsupported_phase) to the
            // server instead of silently dropping them, and keep polling so transient pauses recover.
            if (initial.Payload.Paused)
            {
                await TryDecideAsync(initial, runToken, token, alwaysSchedulePoll: true);
                return false;
            }

            if (initial.Payload.Candidates.Count == 0)
            {
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            decision = await TryDecideAsync(initial, runToken, token);
            if (decision == null)
                return false;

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
            if (_failureTracker.IsRetryBudgetExhausted(initial.RunIdentity, initial.FrameFingerprint, decision.ActionIndex))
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
                var shouldRefund = outcome != ExecutionAttemptOutcome.ExecutionFailed
                    || _failureTracker.RecordFailureAndShouldRefund(
                        initial.RunIdentity,
                        initial.FrameFingerprint,
                        decision.ActionIndex);
                if (shouldRefund)
                {
                    await RefundGrantedStepIfNeededAsync(decision);
                }
                if (_enabled && !_disposed)
                    SchedulePausePoll();
                return false;
            }

            _failureTracker.Reset();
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

    private async Task<DecideResponse?> TryDecideAsync(
        LiveStateSnapshot snapshot,
        CancellationToken runToken,
        CancellationToken ct,
        bool alwaysSchedulePoll = false)
    {
        DecideResponse? response = null;
        bool schedulePoll;
        try
        {
            response = await _client.DecideAsync(snapshot.Payload, snapshot.SerializedJson, ct);
            schedulePoll = alwaysSchedulePoll || response == null;
        }
        catch (HttpRequestException)
        {
            schedulePoll = true;
        }
        catch (TaskCanceledException)
        {
            schedulePoll = !runToken.IsCancellationRequested;
        }
        catch (ObjectDisposedException)
        {
            schedulePoll = false;
        }
        catch (JsonException)
        {
            schedulePoll = true;
        }

        if (schedulePoll && _enabled && !_disposed)
            SchedulePausePoll();
        return response;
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
