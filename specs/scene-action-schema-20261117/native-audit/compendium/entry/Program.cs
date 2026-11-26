using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 1) throw new ArgumentException("Usage: CompendiumEntry <fixed-original-dll>");
using (var input = File.OpenRead(args[0]))
    if (Convert.ToHexString(SHA256.HashData(input)) != "9CB4F1AD8C9F284AA8FEC3122FFD6D780BBF543D875C817ABDD12FF63FBF12B4")
        throw new InvalidDataException("Fixed original DLL hash mismatch.");
using var module = ModuleDefinition.ReadModule(args[0]);

var routes = new Dictionary<string, string[]>
{
    ["NTopBarPauseButton"] = ["OnRelease", "get_Hotkeys"],
    ["NCapstoneSubmenuStack"] = ["ShowScreen", "AfterCapstoneOpened", "AfterCapstoneClosed"],
    ["NCapstoneContainer"] = ["Open", "Close", "CloseInternal"],
    ["NPauseMenu"] = ["Initialize", "OnCompendiumButtonPressed", "OnSubmenuOpened", "OnSubmenuClosed"],
    ["NCompendiumSubmenu"] = ["Create", "Initialize", "OnSubmenuOpened", "OpenCardLibrary", "OpenRelicCollection", "OpenPotionLab", "OpenBestiary"],
    ["NGame"] = ["IsReleaseGame"],
    ["NRun"] = ["ShowGameOverScreen"],
    ["NTopBar"] = ["AnimHide", "AnimShow", "get_Pause"],
    ["NOverlayStack"] = ["HideOverlays", "ShowOverlays"],
    ["NHotkeyManager"] = ["AddBlockingScreen", "_UnhandledInput"],
    ["SaveManager"] = ["IsCompendiumAvailable", "GenerateUnlockStateFromProgress", "InitProgressData", "ConstructDefault", "InitProfileId", "SwitchProfileId", "UpdateProgressWithRunData"],
    ["ProgressSaveManager"] = ["LoadProgress", "GetProgressPathForProfile", "MarkCardAsSeen", "MarkRelicAsSeen", "MarkPotionAsSeen", "UpdateProgressWithRunData"],
    ["ProgressState"] = ["get_NumberOfRuns", "FromSerializable", "MarkCardAsSeen", "MarkRelicAsSeen", "MarkPotionAsSeen", "GetOrCreateEncounterStats", "GetOrCreateEnemyStats", "ResetEpochs"],
    ["RunManager"] = ["SetUpTest", "InitializeShared", "OnEnded", "set_ShouldSave"],
    ["CharacterStats"] = ["set_TotalWins", "set_TotalLosses"],
    ["NBestiary"] = ["CanBeShown", "OnSubmenuOpened", "CreateEntries"],
    ["NCardLibrary"] = ["Initialize", "OnSubmenuOpened"],
    ["NCardLibraryGrid"] = ["RefreshVisibility"],
    ["NRelicCollection"] = ["LoadRelics"],
    ["NPotionLab"] = ["LoadPotions"],
};

Console.WriteLine("kind\towner\tcaller\ttoken\til\tcallee");
foreach (var type in module.GetTypes().OrderBy(t => t.FullName, StringComparer.Ordinal))
    foreach (var body in type.Methods.Where(m => m.HasBody))
    {
        foreach (var instruction in body.Body.Instructions)
        {
            var kind = instruction.Operand switch
            {
                FieldReference field when field.DeclaringType.Name == "MegaInput" && field.Name == "pauseAndBack"
                    => "pause_input",
                MethodReference method when routes.GetValueOrDefault(method.DeclaringType.Name)?.Contains(method.Name) == true
                    && !body.Name.StartsWith("InvokeGodotClass", StringComparison.Ordinal)
                    => "reference",
                _ => null,
            };
            if (kind != null)
                Console.WriteLine($"{kind}\t{type.FullName}\t{body.FullName}\t{body.MetadataToken.ToUInt32():x8}\t{instruction.Offset:x4}\t{instruction.Operand}");
        }
        if (routes.GetValueOrDefault(type.Name)?.Contains(body.Name) == true)
        {
            var signature = type.Name == "NGame" && body.Name == "IsReleaseGame"
                ? string.Join(" ", body.Body.Instructions.Select(i => i.OpCode.Name))
                : "-";
            Console.WriteLine($"body\t{type.FullName}\t{body.FullName}\t{body.MetadataToken.ToUInt32():x8}\t-\t{signature}");
        }
    }
