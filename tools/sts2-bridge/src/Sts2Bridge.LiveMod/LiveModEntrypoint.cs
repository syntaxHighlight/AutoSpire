using MegaCrit.Sts2.Core.Modding;

namespace Sts2Bridge.LiveMod;

/// <summary>
/// STS2 ModManager entrypoint discovered via [ModInitializer].
/// Binds game-thread interactive events, manages explicit start/stop/shutdown lifecycle,
/// and connects live runs to `autospire play`.
/// </summary>
[ModInitializer(nameof(Initialize))]
public static class LiveModEntrypoint
{
    private static readonly object Gate = new();
    private static bool _shutdownHooked;

    public static LiveModController? Controller { get; private set; }

    public static void Initialize()
    {
        lock (Gate)
        {
            if (Controller is { IsDisposed: false })
                return;

            var endpoint = Environment.GetEnvironmentVariable("AUTOSPIRE_BRIDGE_URL") ?? "http://127.0.0.1:8765";
            var enabledEnv = Environment.GetEnvironmentVariable("AUTOSPIRE_BRIDGE_ENABLED");
            var autoStart = !string.Equals(enabledEnv, "0", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(enabledEnv, "false", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(enabledEnv, "no", StringComparison.OrdinalIgnoreCase);

            var controller = new LiveModController(endpoint);
            controller.Attach();
            if (autoStart)
                controller.Start();
            Controller = controller;

            if (!_shutdownHooked)
            {
                AppDomain.CurrentDomain.ProcessExit += OnProcessExit;
                _shutdownHooked = true;
            }
        }
    }

    public static void Start()
    {
        lock (Gate)
        {
            Controller?.Start();
        }
    }

    public static void Stop()
    {
        lock (Gate)
        {
            Controller?.Stop();
        }
    }

    public static void Shutdown()
    {
        LiveModController? toDispose;
        lock (Gate)
        {
            toDispose = Controller;
            Controller = null;
        }
        toDispose?.Dispose();
    }

    private static void OnProcessExit(object? sender, EventArgs e) => Shutdown();
}
