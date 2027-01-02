using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Sts2Bridge.Core;

namespace Sts2Bridge.LiveMod;

public sealed record DecideResponse(
    [property: JsonPropertyName("action_index")] int ActionIndex,
    [property: JsonPropertyName("action_label")] string ActionLabel,
    [property: JsonPropertyName("step_delay_ms")] int StepDelayMs,
    [property: JsonPropertyName("paused")] bool Paused,
    [property: JsonPropertyName("execute")] bool Execute,
    [property: JsonPropertyName("step_granted")] bool StepGranted,
    [property: JsonPropertyName("step_id")] string? StepId = null,
    [property: JsonPropertyName("pause_reason")] string? PauseReason = null
);

public interface IBridgeDecideClient : IDisposable
{
    Task<DecideResponse?> DecideAsync(PublicStatePayload state, CancellationToken ct = default);
    Task<DecideResponse?> DecideAsync(PublicStatePayload state, ReadOnlyMemory<byte> serializedJson, CancellationToken ct = default)
        => DecideAsync(state, ct);
    Task<bool> RefundStepAsync(string stepId, CancellationToken ct = default);
}

/// <summary>HTTP client connecting live Steam STS2 to `autospire play`.</summary>
public sealed class BridgeHttpClient : IBridgeDecideClient
{
    private readonly HttpClient _http;
    private readonly string _baseUrl;

    public BridgeHttpClient(string baseUrl = "http://127.0.0.1:8765")
    {
        _baseUrl = baseUrl.TrimEnd('/');
        _http = new HttpClient { Timeout = TimeSpan.FromSeconds(30) };
    }

    public Task<DecideResponse?> DecideAsync(PublicStatePayload state, CancellationToken ct = default)
    {
        return DecideAsync(state, ReadOnlyMemory<byte>.Empty, ct);
    }

    public async Task<DecideResponse?> DecideAsync(
        PublicStatePayload state,
        ReadOnlyMemory<byte> serializedJson,
        CancellationToken ct = default)
    {
        var utf8Bytes = serializedJson.IsEmpty
            ? JsonSerializer.SerializeToUtf8Bytes(state)
            : serializedJson;
        using var content = new ReadOnlyMemoryContent(utf8Bytes);
        content.Headers.ContentType = new MediaTypeHeaderValue("application/json")
        {
            CharSet = "utf-8",
        };
        HttpResponseMessage resp;
        try
        {
            resp = await _http.PostAsync($"{_baseUrl}/decide", content, ct);
        }
        catch (ObjectDisposedException)
        {
            return null;
        }
        using (resp)
        {
        if (!resp.IsSuccessStatusCode) return null;
        var body = await resp.Content.ReadAsStringAsync(ct);
        try
        {
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                return null;
            if (!doc.RootElement.TryGetProperty("action_index", out var idxProp) ||
                idxProp.ValueKind != JsonValueKind.Number ||
                !idxProp.TryGetInt32(out var actionIndex))
                return null;

            var label = doc.RootElement.TryGetProperty("action_label", out var lblProp) &&
                        lblProp.ValueKind == JsonValueKind.String
                ? lblProp.GetString() ?? ""
                : "";
            var stepDelayMs = doc.RootElement.TryGetProperty("step_delay_ms", out var delayProp) &&
                              delayProp.ValueKind == JsonValueKind.Number &&
                              delayProp.TryGetInt32(out var d)
                ? d
                : 0;
            var paused = doc.RootElement.TryGetProperty("paused", out var pausedProp) &&
                         pausedProp.ValueKind == JsonValueKind.True;
            var stepGranted = doc.RootElement.TryGetProperty("step_granted", out var sgProp) &&
                              sgProp.ValueKind == JsonValueKind.True;
            var execute = doc.RootElement.TryGetProperty("execute", out var execProp) &&
                          execProp.ValueKind == JsonValueKind.True;
            var stepId = doc.RootElement.TryGetProperty("step_id", out var sidProp) &&
                         sidProp.ValueKind == JsonValueKind.String
                ? sidProp.GetString()
                : null;
            var pauseReason = doc.RootElement.TryGetProperty("pause_reason", out var prProp) &&
                              prProp.ValueKind == JsonValueKind.String
                ? prProp.GetString()
                : null;

            return new DecideResponse(actionIndex, label, stepDelayMs, paused, execute, stepGranted, stepId, pauseReason);
        }
        catch (JsonException)
        {
            return null;
        }
        }
    }

    public async Task<bool> RefundStepAsync(string stepId, CancellationToken ct = default)
    {
        if (string.IsNullOrEmpty(stepId)) return false;
        try
        {
            var payload = JsonSerializer.Serialize(new Dictionary<string, object?> { ["refund_step_id"] = stepId });
            using var content = new StringContent(payload, Encoding.UTF8, "application/json");
            using var resp = await _http.PostAsync($"{_baseUrl}/control", content, ct);
            return resp.IsSuccessStatusCode;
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
    }

    public void Dispose() => _http.Dispose();
}
