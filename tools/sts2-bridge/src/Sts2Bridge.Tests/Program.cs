using System.Runtime.Loader;
using Sts2Bridge.Tests;

RegisterSts2Resolver();
return await RunAsync(args);

static void RegisterSts2Resolver()
{
    var libDir = Environment.GetEnvironmentVariable("STS2_LIB_DIR");
    if (string.IsNullOrWhiteSpace(libDir))
    {
        var baseDir = AppContext.BaseDirectory;
        var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..", "lib"));
        libDir = Directory.Exists(candidate) ? candidate : Path.Combine(baseDir, "lib");
    }

    AssemblyLoadContext.Default.Resolving += (ctx, name) =>
    {
        var candidate = Path.Combine(libDir, $"{name.Name}.dll");
        return File.Exists(candidate) ? ctx.LoadFromAssemblyPath(candidate) : null;
    };
}

static async Task<int> RunAsync(string[] args)
{
    string? playUrl = null;
    string? stateFixturePath = null;
    for (int i = 0; i < args.Length; i++)
    {
        if (args[i] == "--play-url" && i + 1 < args.Length)
            playUrl = args[++i];
        else if (args[i] == "--state-fixture" && i + 1 < args.Length)
            stateFixturePath = args[++i];
    }

    if (!string.IsNullOrEmpty(playUrl))
    {
        await LiveModTests.TestLiveModAgainstRealPlayServerAsync(playUrl, stateFixturePath);
        Console.WriteLine("PASS: LiveMod <-> Python play server E2E");
        return 0;
    }

    CoreTests.TestPhaseClassification();
    Console.WriteLine("PASS: PhaseClassification");

    await LiveModTests.TestLifecycleAndGameThreadEventsAsync();
    Console.WriteLine("PASS: LifecycleAndGameThreadEvents");

    await LiveModTests.TestPauseSingleStepAndFailureRefundAsync();
    Console.WriteLine("PASS: PauseSingleStepAndFailureRefund");

    await LiveModTests.TestRunSwitchAndFrameChangeRejectionAsync();
    Console.WriteLine("PASS: RunSwitchAndFrameChangeRejection");

    await LiveModTests.TestDisposeDuringStepDelayDoesNotThrowObjectDisposedAsync();
    Console.WriteLine("PASS: DisposeDuringStepDelayDoesNotThrowObjectDisposed");

    CoreTests.TestWingedBootsLegalMapPoints();
    Console.WriteLine("PASS: WingedBootsLegalMapPoints");

    CoreTests.TestMapSummaryLookaheadWithAndWithoutBoots();
    Console.WriteLine("PASS: MapSummaryLookaheadWithAndWithoutBoots");

    CoreTests.TestProtocolConstantsAndTrailingIndex();
    Console.WriteLine("PASS: ProtocolConstantsAndTrailingIndex");

    await LiveModTests.TestCrossRunExecutorRebindIdleWaitAndDisposeAsync();
    Console.WriteLine("PASS: CrossRunExecutorRebindIdleWaitAndDispose");

    await LiveModTests.TestBridgePausedReasonReportedAndPolledAsync();
    Console.WriteLine("PASS: BridgePausedReasonReportedAndPolled");

    await LiveModTests.TestFailureRefundKeepsPollingAndBoundsRetriesWithControlledTimerAsync();
    Console.WriteLine("PASS: FailureRefundKeepsPollingAndBoundsRetriesWithControlledTimer");

    await LiveModTests.TestDecideResponseParsingAndJsonExceptionRecoveryAsync();
    Console.WriteLine("PASS: DecideResponseParsingAndJsonExceptionRecovery");

    return 0;
}
