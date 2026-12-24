using System.Collections.Concurrent;

namespace Sts2Bridge.Headless.Runtime;

/// <summary>
/// Single-threaded inline SynchronizationContext that eliminates Godot frame ticks
/// and allows draining posted async continuations deterministically in headless mode.
/// </summary>
public sealed class InlineSynchronizationContext : SynchronizationContext
{
    private readonly ConcurrentQueue<(SendOrPostCallback Callback, object? State)> _queue = new();

    public override void Post(SendOrPostCallback d, object? state) => _queue.Enqueue((d, state));

    public override void Send(SendOrPostCallback d, object? state) => d(state);

    public int Drain(int maxItems = 10_000)
    {
        int count = 0;
        while (count < maxItems && _queue.TryDequeue(out var item))
        {
            item.Callback(item.State);
            count++;
        }
        return count;
    }

    /// <summary>
    /// Pumps posted continuations until <paramref name="task"/> completes, preventing
    /// single-threaded SynchronizationContext deadlocks from blocking .GetAwaiter().GetResult().
    /// </summary>
    public void Run(Task task, int maxIdleSpins = 10_000)
    {
        var prev = Current;
        SetSynchronizationContext(this);
        try
        {
            int idle = 0;
            while (!task.IsCompleted)
            {
                if (Drain() > 0)
                {
                    idle = 0;
                }
                else
                {
                    idle++;
                    if (idle > maxIdleSpins)
                        throw new TimeoutException("InlineSynchronizationContext.Run timed out waiting for task completion.");
                    Thread.Sleep(1);
                }
            }
            Drain();
            task.GetAwaiter().GetResult();
        }
        finally
        {
            SetSynchronizationContext(prev);
        }
    }

    public T Run<T>(Task<T> task, int maxIdleSpins = 10_000)
    {
        Run((Task)task, maxIdleSpins);
        return task.GetAwaiter().GetResult();
    }
}
