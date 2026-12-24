using MegaCrit.Sts2.Core.Modding;

namespace Sts2Bridge.LiveMod;

/// <summary>
/// STS2 ModManager entrypoint discovered via [ModInitializer].
/// </summary>
[ModInitializer(nameof(Initialize))]
public static class LiveModEntrypoint
{
    public static LiveModController? Controller { get; private set; }

    public static void Initialize()
    {
        var endpoint = Environment.GetEnvironmentVariable("AUTOSPIRE_BRIDGE_URL") ?? "http://127.0.0.1:8765";
        Controller ??= new LiveModController(endpoint);
    }
}
