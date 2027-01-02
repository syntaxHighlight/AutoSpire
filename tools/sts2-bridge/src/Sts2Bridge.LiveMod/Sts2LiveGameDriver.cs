using System.Runtime.CompilerServices;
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

/// <summary>
/// Real STS2 game-thread event adapter binding RunManager / CombatManager / ActionExecutor events.
/// Rebinds rebuilt ActionExecutor / CombatStateTracker across runs and loads, caches single-pass
/// UTF-8 JSON bytes on captured snapshots, and waits for in-flight action queues to drain before re-triggering.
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
