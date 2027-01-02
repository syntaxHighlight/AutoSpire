using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Bridge.LiveMod;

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
