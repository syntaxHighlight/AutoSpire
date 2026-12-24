using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.TestSupport;

namespace Sts2Bridge.Headless.Runtime;

/// <summary>Initializes STS2 ModelDb and headless presentation/animation-skip Harmony patches once per process.</summary>
public static class HeadlessBootstrap
{
    private static readonly object InitLock = new();
    private static bool _initialized;
    public static InlineSynchronizationContext SyncContext { get; } = new();

    public static void EnsureInitialized()
    {
        if (_initialized) return;
        lock (InitLock)
        {
            if (_initialized) return;
            InitializeCore();
            _initialized = true;
        }
    }

    private static void InitializeCore()
    {
        TestMode.IsOn = true;
        ModManager.Initialize(new ModManagerFileIo(), null, null).GetAwaiter().GetResult();
        AssemblyInfo.Init();
        SynchronizationContext.SetSynchronizationContext(SyncContext);

        try { _ = PlatformUtil.PrimaryPlatform; } catch { }
        try { SaveManager.Instance.InitProfileId(0); } catch { }
        try { SaveManager.Instance.InitPrefsDataForTest(); } catch { }

        InstallAnimationSkipPatches();

        var subtypes = AbstractModelSubtypes.All;
        int registered = 0, failed = 0;
        for (int i = 0; i < subtypes.Count; i++)
        {
            try
            {
                ModelDb.Inject(subtypes[i]);
                registered++;
            }
            catch
            {
                failed++;
            }
        }
        Console.Error.WriteLine($"[sts2-bridge] ModelDb initialized: {registered} registered, {failed} failed");

        SaveManager.Instance.InitProgressData();
        try { ModelIdSerializationCache.Init(); } catch { }
    }

    private static void InstallAnimationSkipPatches()
    {
        var harmony = new Harmony("autospire.sts2bridge.headless");
        // Skip TalkCmd presentation waits in headless mode.
        var talkCmd = typeof(MegaCrit.Sts2.Core.Commands.TalkCmd);
        foreach (var m in talkCmd.GetMethods(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Static))
        {
            if (m.Name == "Play" && m.ReturnType == typeof(Task))
            {
                harmony.Patch(m, prefix: new HarmonyMethod(typeof(HeadlessBootstrap), nameof(ReturnCompletedTask)));
            }
        }
    }

    private static bool ReturnCompletedTask(ref Task __result)
    {
        __result = Task.CompletedTask;
        return false;
    }
}
