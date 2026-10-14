using HarmonyLib;
using Sts2Headless;

// Test-only scheduling barrier. Keep a real dispatcher callback active while a
// public enter/restore command reaches its opening choice. No game state changes.
internal static class OpeningCallbackGate
{
    private static readonly ManualResetEventSlim Entered = new();
    private static readonly ManualResetEventSlim Release = new();
    private static bool _armed;
    private static string? _mode;
    private static volatile bool _active;
    public static bool Waited { get; private set; }

    public static void Install()
    {
        var harmony = new Harmony("test.opening-callback-exit");
        harmony.Patch(AccessTools.Method(typeof(RunSimulator), "AssertReconstructionOpeningSelection"),
            prefix: new HarmonyMethod(typeof(OpeningCallbackGate), nameof(BeforeOpening)));
        var signal = typeof(RunSimulator).Assembly.GetType("Sts2Headless.OperationSignal")!;
        harmony.Patch(AccessTools.Method(signal, "Wait"),
            prefix: new HarmonyMethod(typeof(OpeningCallbackGate), nameof(BeforeWait)));
    }

    public static void Arm(string? mode)
    {
        Entered.Reset();
        Release.Reset();
        Waited = false;
        _mode = mode;
        _armed = true;
    }

    private static void BeforeOpening(RunSimulator __instance)
    {
        if (!_armed) return;
        _armed = false;
        if (_mode == "ownership")
        {
            var selector = AccessTools.Field(typeof(RunSimulator), "_cardSelector").GetValue(__instance);
            AccessTools.Method(typeof(RunSimulator), "ClearReplayPendingSelection")
                .Invoke(null, new[] { selector });
        }
        var context = (SynchronizationContext)AccessTools.Field(typeof(RunSimulator), "_syncCtx")
            .GetValue(__instance)!;
        _ = Task.Run(() => context.Post(_ =>
        {
            _active = true;
            Entered.Set();
            if (!Release.Wait(TimeSpan.FromSeconds(15)))
                throw new TimeoutException("Test callback was not released");
            _active = false;
        }, null));
        if (!Entered.Wait(TimeSpan.FromSeconds(5)))
            throw new TimeoutException("Test callback did not enter");
    }

    private static void BeforeWait()
    {
        if (!_active) return;
        Waited = true;
        if (_mode != "timeout") Release.Set();
    }
}
