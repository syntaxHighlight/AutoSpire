using System.Security.Cryptography;
using System.Runtime.Loader;
using Mono.Cecil;

if (args.Length is < 1 or > 2)
    throw new ArgumentException("Usage: ProfileStart <fixed-original-dll> [GodotSharp.dll for scalar seed probe]");
using (var input = File.OpenRead(args[0]))
    if (Convert.ToHexString(SHA256.HashData(input)) != "9CB4F1AD8C9F284AA8FEC3122FFD6D780BBF543D875C817ABDD12FF63FBF12B4")
        throw new InvalidDataException("Fixed original DLL hash mismatch.");
if (args.Length == 2)
{
    PrintSeedProbe(args[0], args[1]);
    return;
}
using var module = ModuleDefinition.ReadModule(args[0]);

var routes = new Dictionary<string, string[]>
{
    ["NCharacterSelectButton"] = ["Init"],
    ["NCharacterSelectScreen"] = ["InitializeSingleplayer", "SelectCharacter", "OnEmbarkPressed", "UpdateRandomCharacterVisibility", "SeedChanged", "get_ShouldShowActDropdown", "<StartNewSingleplayerRun>d__"],
    ["NActDropdown"] = [".ctor", ".cctor", "get_CurrentOption"],
    ["NMapScreen"] = ["InitMapPrompt", "<MapFtueCheck>d__"],
    ["NEventRoom"] = ["<SetupLayout>d__"],
    ["NAncientEventLayout"] = ["SetDialogueLineAndAnimate"],
    ["AncientDialogueSet"] = ["GetValidDialogues"],
    ["Neow"] = ["DefineDialogues"],
    ["StartRunLobby"] = ["AddLocalHostPlayer", "SetReady", "BeginRunForAllPlayersIfAllReady", "BeginRunForAllPlayers", "BeginRunLocally", "SetSingleplayerAscensionAfterCharacterChanged", "IsAscensionEpochRevealed", "UpdatePreferredAscension", "SyncAscensionChange", "GetUnlockState"],
    ["SeedHelper"] = ["CanonicalizeSeed", "GetRandomSeed"],
    ["NGame"] = ["<StartNewSingleplayerRun>d__", "<StartRun>d__"],
    ["Player"] = ["CreateForNewRun", "InitializeSeed", "PopulateStartingInventory"],
    ["RunState"] = ["CreateForNewRun", "CreateForTest"],
    ["RunManager"] = ["SetUpNewSingleplayer", "SetUpTest", "InitializeNewRun", "SetStartedWithNeowFlag", "GenerateRooms", "ShouldApplyTutorialModifications", "TryGetRoomTypeForTutorial", "Launch", "<FinalizeStartingRelics>d__", "<GenerateMap>d__", "<EnterAct>d__", "OnEnded"],
    ["ActModel"] = ["GetRandomList", "ApplyDiscoveryOrderModifications"],
    ["Overgrowth"] = ["ApplyActDiscoveryOrderModifications"],
    ["Underdocks"] = ["IsUnlocked"],
    ["UnknownMapPointOdds"] = ["Roll"],
    ["AscensionManager"] = ["ApplyEffectsTo"],
    ["NAcceptTutorialsFtue"] = ["Create", "YesTutorials", "NoTutorials"],
    ["CombatManager"] = ["<EndCombat>d__"],
    ["ProgressSaveManager"] = ["UpdateAfterCombatWon", "SeenFtue", "SeenPopup"],
    ["ProgressState"] = ["ParseCharacterStats", "AddCharacterStats", "MergeCharacterStats", "ClampCharacterStatsFields", "get_NumberOfRuns"],
};
var anchors = new HashSet<string>(StringComparer.Ordinal)
{
    "Add", "AddCharacterStats", "AfterCreated", "AfterObtained", "Any", "ApplyActDiscoveryOrderModifications",
    "ApplyAscensionEffects", "ApplyDiscoveryOrderModifications", "BeginRun", "BeginRunForAllPlayers",
    "BeginRunForAllPlayersIfAllReady", "BeginRunLocally", "CanonicalizeSeed", "ChangeCharacter", "ClampCharacterStatsFields", "Contains",
    "ContainsBadWord", "Create", "CreateForNewRun", "CreateForTest", "EnableButton", "EnterAct", "EnterMapCoord",
    "EnterRoomInternal", "FinalizeStartingRelics", "GenerateMap", "GenerateRooms", "GenerateUnlockStateFromProgress",
    "GetAct", "GetDeterministicHashCode", "GetMaxAscensionAcrossAllCharacters", "GetOrCreateCharacterStats",
    "GetOrCreateEncounterStats", "GetOrCreateEnemyStats", "GetRandomList", "GetRandomSeed", "GetStatsForAncient", "GetUnlockState", "GetValidDialogues",
    "HasLevel", "HasSeenEncounter", "IncrementWin", "InitializeNewRun", "InitializeRunLobby", "InitializeSeed",
    "InitializeShared", "IsAscensionEpochRevealed", "IsEpochRevealed", "IsUnlocked", "Launch", "MarkFtueAsComplete",
    "Max", "MergeCharacterStats", "Min", "NextInt", "NextItem", "PopulateRelicGrabBagIfNecessary", "PopulateStartingDeck", "PopulateStartingInventory",
    "PopulateStartingRelics", "Replace", "ResetToBase", "Roll", "SaveProgressFile", "SeenFtue", "SeenPopup",
    "SetDialogue", "SetFtuesEnabled", "SetSecondBossEncounter", "SetStartedWithNeowFlag", "SetUpNewSingleplayer", "ShouldApplyTutorialModifications",
    "StartNewSingleplayerRun", "StartRun", "SubtractFromMaxPotionCount", "SwapToOrCreateAtIndex", "ToMutable",
    "ToUpperInvariant", "Trim", "UpdatePreferredAscension", "UpdateProgressAfterCombatWon", "UpdateProgressWithRunData",
    "get_Characters", "get_DiscoveredActs", "get_EnableFtues", "get_IsOff", "get_IsOn", "get_MaxAscension",
    "get_Chaotic", "get_IsDialogueOnLastLine", "get_NumberOfRuns", "get_PreferredAscension", "get_ShouldSave", "get_ShouldShowActDropdown", "get_StartedWithNeow",
    "set_MaxAscension", "set_PreferredAscension", "set_StartedWithNeow",
};

Console.WriteLine("kind\tcaller\ttoken\til\tcallee");
foreach (var type in module.GetTypes().OrderBy(t => t.FullName, StringComparer.Ordinal))
{
    var selected = routes.GetValueOrDefault(type.DeclaringType?.Name ?? type.Name);
    foreach (var method in type.Methods.Where(m => m.HasBody))
    {
        var partOfRoute = selected is not null && (type.DeclaringType is null && selected.Contains(method.Name)
            || method.Name == "MoveNext" && selected.Any(name => name.StartsWith('<') && type.Name.StartsWith(name, StringComparison.Ordinal)));
        var token = method.MetadataToken.ToUInt32();
        if (partOfRoute)
        {
            var marker = method.Name == "get_ShouldShowActDropdown"
                ? string.Join(' ', method.Body.Instructions.Select(i => i.OpCode.Name))
                : "-";
            Console.WriteLine($"body\t{method.FullName}\t{token:x8}\t-\t{marker}");
        }
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is not MethodReference target) continue;
            var routeReference = partOfRoute && (target.DeclaringType.Namespace.StartsWith("MegaCrit.Sts2.Core", StringComparison.Ordinal)
                || target.DeclaringType.FullName is "System.String" or "System.Math");
            if (routeReference && anchors.Contains(target.Name))
                Console.WriteLine($"reference\t{method.FullName}\t{token:x8}\t{instruction.Offset:x4}\t{target.FullName}");
            if ((target.Name is "HasAscension" or "HasLevel"
                    || target.Name == "GetValueIfAscension" && !type.FullName.Contains(".Models.Monsters.", StringComparison.Ordinal))
                && target.Parameters.Count > 0
                && target.Parameters[0].ParameterType.Name == "AscensionLevel")
                Console.WriteLine($"ascension\t{method.FullName}\t{token:x8}\t{instruction.Offset:x4}\t{instruction.Previous.OpCode.Name} {instruction.Previous.Operand} → {target.FullName}");
        }
    }
}

static void PrintSeedProbe(string original, string godot)
{
    var basePath = Path.GetDirectoryName(Path.GetFullPath(original))!;
    var context = AssemblyLoadContext.Default;
    context.Resolving += (resolver, name) =>
    {
        var path = name.Name == "GodotSharp" ? Path.GetFullPath(godot) : Path.Combine(basePath, name.Name + ".dll");
        return File.Exists(path) ? resolver.LoadFromAssemblyPath(path) : null;
    };
    var game = context.LoadFromAssemblyPath(Path.GetFullPath(original));
    var canonicalize = game.GetType("MegaCrit.Sts2.Core.Helpers.SeedHelper", true)!.GetMethod("CanonicalizeSeed")!;
    var digest = game.GetType("MegaCrit.Sts2.Core.Helpers.StringHelper", true)!.GetMethod("GetDeterministicHashCode")!;
    var rngType = game.GetType("MegaCrit.Sts2.Core.Random.Rng", true)!;
    var draw = rngType.GetMethod("NextInt", [typeof(int), typeof(int)])!;
    var rows = new List<string> { "input_json\tcanonical\thash_u64\tdraw_from_2" };
    foreach (var raw in new[] { " Aoi1 ", "A011", "PROFILESTART0001", "PROFILESTART0002" })
    {
        var seed = canonicalize.Invoke(null, [raw])!;
        var hash = digest.Invoke(null, [seed])!;
        var rng = Activator.CreateInstance(rngType, hash, "act_selection")!;
        rows.Add($"{System.Text.Json.JsonSerializer.Serialize(raw)}\t{seed}\t{hash}\t{draw.Invoke(rng, [0, 2])}");
    }
    foreach (var row in rows) Console.WriteLine(row);
}
