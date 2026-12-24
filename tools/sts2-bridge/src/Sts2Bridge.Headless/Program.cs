using System.Text.Json;
using Sts2Bridge.Core;
using Sts2Bridge.Headless;
using Sts2Bridge.Headless.Runtime;

GameLibrary.RegisterResolver();
return RunCli(args);

static int RunCli(string[] args)
{
    var protocolOut = Console.Out;
    Console.SetOut(Console.Error);
    var jsonOpts = new JsonSerializerOptions { WriteIndented = false };

    if (args.Contains("--static-catalog"))
    {
        HeadlessBootstrap.EnsureInitialized();
        var catalog = StaticCatalogExporter.Export();
        protocolOut.WriteLine(JsonSerializer.Serialize(catalog, jsonOpts));
        protocolOut.Flush();
        return 0;
    }

    var session = new HeadlessSession();
    string? line;
    while ((line = Console.ReadLine()) != null)
    {
        line = line.Trim();
        if (line.Length == 0) continue;
        try
        {
            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;
            var cmd = root.GetProperty("cmd").GetString();
            switch (cmd)
            {
                case "static_catalog":
                    HeadlessBootstrap.EnsureInitialized();
                    protocolOut.WriteLine(JsonSerializer.Serialize(StaticCatalogExporter.Export(), jsonOpts));
                    protocolOut.Flush();
                    break;
                case "start_run":
                {
                    var ch = root.GetProperty("character").GetString() ?? "Ironclad";
                    var asc = root.TryGetProperty("ascension", out var a) ? a.GetInt32() : 0;
                    var seed = root.TryGetProperty("seed", out var s) && s.GetString() is { Length: > 0 } sv ? sv : "BRIDGE-1";
                    var state = session.StartRun(ch, asc, seed);
                    protocolOut.WriteLine(JsonSerializer.Serialize(state, jsonOpts));
                    protocolOut.Flush();
                    break;
                }
                case "action":
                {
                    var idx = root.GetProperty("index").GetInt32();
                    var state = session.StepAction(idx);
                    protocolOut.WriteLine(JsonSerializer.Serialize(state, jsonOpts));
                    protocolOut.Flush();
                    break;
                }
                case "state":
                    protocolOut.WriteLine(JsonSerializer.Serialize(session.GetState(), jsonOpts));
                    protocolOut.Flush();
                    break;
                case "quit":
                    return 0;
                default:
                    protocolOut.WriteLine(JsonSerializer.Serialize(new { type = "error", error = $"Unknown cmd: {cmd}" }, jsonOpts));
                    protocolOut.Flush();
                    break;
            }
        }
        catch (Exception ex)
        {
            protocolOut.WriteLine(JsonSerializer.Serialize(new { type = "error", error = ex.Message }, jsonOpts));
            protocolOut.Flush();
        }
    }
    return 0;
}
