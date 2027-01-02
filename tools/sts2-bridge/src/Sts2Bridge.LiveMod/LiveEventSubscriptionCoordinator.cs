namespace Sts2Bridge.LiveMod;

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
