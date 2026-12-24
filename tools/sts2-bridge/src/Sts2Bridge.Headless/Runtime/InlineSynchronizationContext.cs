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
}
