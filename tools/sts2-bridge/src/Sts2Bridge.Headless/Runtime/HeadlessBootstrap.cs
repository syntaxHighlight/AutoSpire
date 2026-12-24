using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Localization;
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
        SynchronizationContext.SetSynchronizationContext(SyncContext);
        SyncContext.Run(ModManager.Initialize(new ModManagerFileIo(), null, null));
        AssemblyInfo.Init();

        try { _ = PlatformUtil.PrimaryPlatform; } catch { }
        try { SaveManager.Instance.InitProfileId(0); } catch { }
        try { SaveManager.Instance.InitPrefsDataForTest(); } catch { }
        try { LocManager.Initialize(); } catch { }

        InstallHeadlessPatches();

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

    private static void InstallHeadlessPatches()
    {
        try
        {
            var harmony = new Harmony("autospire.sts2bridge.headless");

            // Skip TalkCmd presentation waits in headless mode.
            var talkCmd = typeof(MegaCrit.Sts2.Core.Commands.TalkCmd);
            foreach (var m in talkCmd.GetMethods(BindingFlags.Public | BindingFlags.Static))
            {
                if (m.Name == "Play" && m.ReturnType == typeof(Task))
                {
                    harmony.Patch(m, prefix: new HarmonyMethod(typeof(HeadlessBootstrap), nameof(ReturnCompletedTask)));
                }
            }

            // Null-safe LocString fallbacks when LocManager.Instance is uninitialized in headless mode (no .pck).
            var locStringType = typeof(LocString);
            var getFormatted = locStringType.GetMethod(nameof(LocString.GetFormattedText), BindingFlags.Public | BindingFlags.Instance);
            if (getFormatted != null)
            {
                harmony.Patch(getFormatted, prefix: new HarmonyMethod(typeof(HeadlessBootstrap), nameof(LocStringTextPrefix)));
            }
            var getRaw = locStringType.GetMethod(nameof(LocString.GetRawText), BindingFlags.Public | BindingFlags.Instance);
            if (getRaw != null)
            {
                harmony.Patch(getRaw, prefix: new HarmonyMethod(typeof(HeadlessBootstrap), nameof(LocStringTextPrefix)));
            }
            var existsInstance = locStringType.GetMethod(nameof(LocString.Exists), BindingFlags.Public | BindingFlags.Instance, Type.EmptyTypes);
            if (existsInstance != null)
            {
                harmony.Patch(existsInstance, prefix: new HarmonyMethod(typeof(HeadlessBootstrap), nameof(LocStringExistsInstancePrefix)));
            }
            var existsStatic = locStringType.GetMethod(nameof(LocString.Exists), BindingFlags.Public | BindingFlags.Static, [typeof(string), typeof(string)]);
            if (existsStatic != null)
            {
                harmony.Patch(existsStatic, prefix: new HarmonyMethod(typeof(HeadlessBootstrap), nameof(LocStringExistsStaticPrefix)));
            }
        }
        catch (PlatformNotSupportedException ex)
        {
            Console.Error.WriteLine($"[sts2-bridge] Harmony patching skipped on current CoreCLR runtime: {ex.Message}");
        }
    }

    private static bool ReturnCompletedTask(ref Task __result)
    {
        __result = Task.CompletedTask;
        return false;
    }

    private static bool LocStringTextPrefix(LocString __instance, ref string __result)
    {
        if (LocManager.Instance != null) return true;
        __result = __instance.LocEntryKey ?? string.Empty;
        return false;
    }

    private static bool LocStringExistsInstancePrefix(ref bool __result)
    {
        if (LocManager.Instance != null) return true;
        __result = false;
        return false;
    }

    private static bool LocStringExistsStaticPrefix(ref bool __result)
    {
        if (LocManager.Instance != null) return true;
        __result = false;
        return false;
    }
}
