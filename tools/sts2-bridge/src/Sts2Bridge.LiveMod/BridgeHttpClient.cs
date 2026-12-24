using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Sts2Bridge.Core;

namespace Sts2Bridge.LiveMod;

public sealed record DecideResponse(
    [property: JsonPropertyName("action_index")] int ActionIndex,
    [property: JsonPropertyName("action_label")] string ActionLabel,
    [property: JsonPropertyName("step_delay_ms")] int StepDelayMs,
    [property: JsonPropertyName("paused")] bool Paused
);

/// <summary>HTTP client connecting live Steam STS2 to `autospire play`.</summary>
public sealed class BridgeHttpClient : IDisposable
{
    private readonly HttpClient _http;
    private readonly string _baseUrl;

    public BridgeHttpClient(string baseUrl = "http://127.0.0.1:8765")
    {
        _baseUrl = baseUrl.TrimEnd('/');
        _http = new HttpClient { Timeout = TimeSpan.FromSeconds(30) };
    }

    public async Task<DecideResponse?> DecideAsync(PublicStatePayload state, CancellationToken ct = default)
    {
        var json = JsonSerializer.Serialize(state);
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        using var resp = await _http.PostAsync($"{_baseUrl}/decide", content, ct);
        if (!resp.IsSuccessStatusCode) return null;
        var body = await resp.Content.ReadAsStringAsync(ct);
        return JsonSerializer.Deserialize<DecideResponse>(body);
    }

    public void Dispose() => _http.Dispose();
}
