using MegaCrit.Sts2.Core.Runs;
using Sts2Bridge.Core;

namespace Sts2Bridge.LiveMod;

/// <summary>
/// Thin Steam STS2 live-play driver. Reads live RunManager state (including mid-run saves),
/// queries `autospire play` over localhost HTTP, respects spectator step delay, and executes
/// the chosen legal action without suppressing game animations.
/// </summary>
public sealed class LiveModController : IDisposable
{
    private readonly BridgeHttpClient _client;
    private volatile bool _enabled;

    public LiveModController(string endpoint = "http://127.0.0.1:8765")
    {
        _client = new BridgeHttpClient(endpoint);
    }

    public bool Enabled
    {
        get => _enabled;
        set => _enabled = value;
    }

    public async Task<bool> StepOnceAsync(CancellationToken ct = default)
    {
        if (!_enabled) return false;
        var runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null || runState.IsGameOver) return false;

        var snapshot = PublicStateExporter.Export(runState);
        if (snapshot.Candidates.Count == 0) return false;

        DecideResponse? decision;
        try
        {
            decision = await _client.DecideAsync(snapshot, ct);
        }
        catch (HttpRequestException)
        {
            return false;
        }
        catch (TaskCanceledException)
        {
            return false;
        }

        if (decision == null || decision.Paused || decision.ActionIndex < 0 || decision.ActionIndex >= snapshot.Candidates.Count)
            return false;

        if (decision.StepDelayMs > 0)
            await Task.Delay(decision.StepDelayMs, ct);

        var (ok, _) = await GameActionExecutor.ExecuteAsync(runState, snapshot.Candidates[decision.ActionIndex]);
        return ok;
    }

    public void Dispose() => _client.Dispose();
}
