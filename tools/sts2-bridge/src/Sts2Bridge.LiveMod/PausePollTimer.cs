namespace Sts2Bridge.LiveMod;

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
