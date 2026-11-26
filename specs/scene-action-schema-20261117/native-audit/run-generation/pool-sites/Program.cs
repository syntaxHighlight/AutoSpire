using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string core = "MegaCrit.Sts2.Core.";
const string registry = core + "Models.ModelDb";
const string eventModel = core + "Models.EventModel";
if (args.Length != 2) throw new ArgumentException("Usage: PoolSites <fixed-original-dll> <native-pool-roots.json>");
using (var input = File.OpenRead(args[0]))
    if (Convert.ToHexString(SHA256.HashData(input)) != "9CB4F1AD8C9F284AA8FEC3122FFD6D780BBF543D875C817ABDD12FF63FBF12B4")
        throw new InvalidDataException("Fixed original DLL hash mismatch.");
using var module = ModuleDefinition.ReadModule(args[0]);
var inputIndex = JsonSerializer.Deserialize<PoolIndex>(File.ReadAllText(args[1]));
if (inputIndex?.Mvid != module.Mvid) throw new InvalidDataException("Pool index MVID mismatch.");
var types = module.GetTypes().ToDictionary(type => type.FullName);
var actual = new Dictionary<Site, string>();

foreach (var type in types.Values)
{
    var owner = type;
    while (owner.DeclaringType != null) owner = owner.DeclaringType;
    foreach (var method in type.Methods.Where(method => method.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is not MethodReference call) continue;
            var target = call.DeclaringType.FullName;
            var selected = target == registry &&
                call.Name is "get_Acts" or "get_ActsByIndex" or "Act" or "Encounter" or "AncientEvent" or "Event"
                || call.Name is "EnterCombatWithoutExitingEvent" or "get_CanonicalEncounter";
            if (!selected) continue;
            var generic = call is GenericInstanceMethod { GenericArguments.Count: 1 } instance
                ? instance.GenericArguments[0].FullName : null;
            var site = new Site(owner.FullName, ExtendsEvent(owner), method.Name, method.FullName,
                instruction.Offset, instruction.OpCode.Name, target, call.Name, generic);
            actual.Add(site, call.FullName);
        }
}

var expected = inputIndex.allSites.ToHashSet();
if (expected.Count != inputIndex.allSites.Length)
    throw new InvalidDataException("Duplicate pool reference in input index.");
if (!expected.SetEquals(actual.Keys))
{
    foreach (var missing in expected.Except(actual.Keys)) Console.Error.WriteLine("Missing in DLL " + missing);
    foreach (var added in actual.Keys.Except(expected)) Console.Error.WriteLine("Additional in DLL " + added);
    throw new InvalidDataException("Pool reference index and DLL disagree.");
}
if (expected.Count != 225) throw new InvalidDataException("Unexpected fixed reference count.");

Console.WriteLine("ledger_member\tstatus\trule\tuse\towner\tcaller\til\topcode\ttarget_signature\tmeaning");
foreach (var site in expected.OrderBy(site => site.Caller, StringComparer.Ordinal).ThenBy(site => site.Offset))
{
    var (use, rule, meaning) = Explain(site);
    var status = use is "debug" or "test_forwarder" ? "out_of_scope" : "explained";
    var il = site.Offset.ToString("x4");
    Console.WriteLine($"{Compact(site.Caller)}@{il}\t{status}\t011-POOL-{rule}\t{use}\t{site.Owner}\t{site.Caller}\t0x{il}\t{site.OpCode}\t{actual[site]}\t{meaning}");
}

bool ExtendsEvent(TypeDefinition type)
{
    for (var baseType = type.BaseType; baseType != null; baseType = types.GetValueOrDefault(baseType.GetElementType().FullName)?.BaseType)
        if (baseType.FullName == eventModel) return true;
    return false;
}

static string Compact(string signature) => signature.Replace("MegaCrit.Sts2.Core.", "").Replace("System.Collections.Generic.", "scg.");
static bool Lowered(Site site, string method) => site.Method == "MoveNext" && site.Caller.Contains("/<" + method + ">d__", StringComparison.Ordinal);

static (string Use, string Rule, string Meaning) Explain(Site s)
{
    var owner = s.Owner[(s.Owner.LastIndexOf('.') + 1)..];
    var method = s.Method;
    var target = s.Name;
    if (s.Owner.StartsWith("MegaCrit.Sts2.Core.Models.Acts.", StringComparison.Ordinal))
        return (method, target) switch
        {
            ("GenerateAllEncounters", "Encounter") => ("act_encounter_pool", "ACT-SOURCE", "Concrete encounter in this act's list; GenerateRooms filters by type/weakness and draws."),
            ("get_AllEvents", "Event") => ("act_event_pool", "ACT-SOURCE", "Concrete act event candidate; unlocking and live queue/IsAllowed happen later."),
            ("get_AllAncients", "AncientEvent") => ("act_ancient_pool", "ACT-SOURCE", "Concrete native ancient in this act's list; generation uses GetUnlockedAncients."),
            ("GetUnlockedAncients", "AncientEvent") => ("epoch_gate", "EPOCH", "Explicit Neow/Orobas return gated by corresponding epoch."),
            ("get_BossDiscoveryOrder", "Encounter") => ("boss_discovery_order", "DISCOVERY", "Profile first-unseen priority on the act's existing Boss candidate list."),
            _ => throw new InvalidDataException("Unknown act reference " + s),
        };

    if (s.Owner == "MegaCrit.Sts2.Core.Models.ModelDb")
        return (method, target) switch
        {
            ("get_Acts", "Act") => ("act_catalog", "ACT-SOURCE", "Explicit native act registry in act-index/default order."),
            ("get_ActsByIndex", "get_Acts") => ("act_index", "ACT-SOURCE", "Groups native act registry by nonnegative Index for start selection."),
            ("get_AllSharedEvents", "Event") => ("shared_event_pool", "ACT-SOURCE", "Concrete shared event member supplied to act generation, subject to unlocks and live gates."),
            ("get_AllSharedAncients", "AncientEvent") => ("shared_ancient_catalog", "ACT-SOURCE", "Native shared ancient catalog contains Darv; RunManager uses gated UnlockState.SharedAncients."),
            ("get_EventEncounters", "Encounter") => ("encounter_catalog", "CATALOG", "Registers supplemental encounters for aggregate lookup, not an encounter enqueue."),
            ("get_AllEvents" or "get_AllAncients" or "get_AllEncounters" or "get_Monsters", "get_Acts") =>
                ("catalog_aggregation", "CATALOG", "Enumerates per-act catalogs and joins the corresponding supplemental/shared set."),
            _ => throw new InvalidDataException("Unknown ModelDb reference " + s),
        };

    return (owner, method, target) switch
    {
        ("ActModel", "GetRandomList", "get_ActsByIndex") => ("act_start_selector", "ACT-SELECT", "Chooses one available act per index using the seeded selector and profile discovery preference."),
        ("ActModel", "GetDefaultList", "get_ActsByIndex") => ("act_start_selector", "ACT-SELECT", "Takes the first registered act per index for default-list consumers."),
        ("StartRunLobby", "GetAct", "Act") => ("act_start_override", "ACT-SELECT", "Explicit first-act setting resolves Overgrowth/Underdocks and is used to substitute index zero."),
        ("EventModel", "EnterCombatWithoutExitingEvent", "Encounter") => ("event_combat_adapter", "ROOM-SUBMIT", "Generic wrapper looks up T and forwards it to the encounter overload."),
        ("EventModel", "EnterCombatWithoutExitingEvent", "EnterCombatWithoutExitingEvent") => ("event_combat_adapter", "ROOM-SUBMIT", "Generic wrapper forwards concrete model plus extra rewards/resume flag to synchronizer path."),
        ("EventModel", "MoveNext", "get_CanonicalEncounter") when Lowered(s, "BeginEvent") =>
            ("event_precondition", "LAYOUT", "Requires a synchronizer when the event declares an encounter; this check starts no combat."),
        ("EventCombatSynchronizer", "InitializeForEvent", "get_CanonicalEncounter") when s.Offset == 0x19 =>
            ("event_layout", "LAYOUT", "Combat-layout guard checks that a canonical encounter exists."),
        ("EventCombatSynchronizer", "InitializeForEvent", "get_CanonicalEncounter") when s.Offset == 0x5e =>
            ("event_layout", "LAYOUT", "Clones and builds layout combat state; actual EnterCombat can reuse it."),
        ("PunchOff" or "TheLanternKey", "get_CanonicalEncounter", "Encounter") =>
            ("event_layout", "LAYOUT", "Supplies the combat-layout encounter used for setup; Fight is a separate actual submit."),
        ("TheArchitect", "get_CanonicalEncounter", "Encounter") =>
            ("finale_layout", "LAYOUT", "Supplies dialogue staging creatures only; this event ends through WinRun."),
        ("BattlewornDummy", "GenerateInitialOptions", "Encounter") =>
            ("preview_scaling", "DISPLAY", "V1 encounter provides scaling context for each of the three variants' displayed HP."),
        ("BattlewornDummy", "Setting1" or "Setting2" or "Setting3", "Encounter") =>
            ("event_combat_model", "ROOM-SUBMIT", "Fetches the corresponding concrete V1/V2/V3 encounter passed to this callback's submit."),
        ("BattlewornDummy", "Setting1" or "Setting2" or "Setting3", "EnterCombatWithoutExitingEvent") =>
            ("event_combat_submit", "ROOM-SUBMIT", "Player callback requests actual event combat; resume parent afterward."),
        ("DenseVegetation" or "PunchOff" or "TheLanternKey", "Fight", "EnterCombatWithoutExitingEvent") =>
            ("event_combat_submit", "ROOM-SUBMIT", "Fight callback submits the concrete generic encounter; no parent event resume."),
        ("FakeMerchant", "MoveNext", "EnterCombatWithoutExitingEvent") when Lowered(s, "FoulPotionThrown") =>
            ("event_combat_submit", "ROOM-SUBMIT", "Foul Potion/attack path submits event combat with native extra rewards; no parent resume."),
        ("RunManager", "MoveNext", "Event") when Lowered(s, "EnterNextAct") =>
            ("finale_submit", "ROOM-SUBMIT", "Following final act, uses Architect in the victory EventRoom; no random event draw."),
        ("MockEventModel", "EnterCombatWithoutExitingEvent", "EnterCombatWithoutExitingEvent") =>
            ("test_forwarder", "TEST", "Test mock forwards open T; this site names no concrete encounter."),
        ("LanternKey", "ModifyNextEvent", "Event") =>
            ("forced_event_override", "OVERRIDE", "Act-three Hook can replace the event with WarHistorianRepy after generation."),
        ("NeowsBones", "GetValidRelics", "Event") =>
            ("reward_pool", "REWARD", "Reads Neow's possible options for eligible non-self relic rewards; enters no event."),
        ("SwipePower", "BeforeDeath", "Encounter") =>
            ("reward_caption", "DISPLAY", "Uses ThievingHopperWeak ID in stolen-card return reward description; no encounter selection."),
        ("SaveUtil", "ActOrDeprecated" or "AncientEventOrDeprecated" or "EncounterOrDeprecated" or "EventOrDeprecated", _) =>
            ("save_fallback", "SAVE", "Fallback canonical definition when a stored model ID no longer resolves."),
        ("NRunHistory", "GetDeathQuote" or "LoadDeathQuote", "Event") =>
            ("history_fallback", "SAVE", "Fallback DeprecatedEvent used to render death text after unknown recorded ID."),
        ("MapRoom", "EnterInternal", "Act") =>
            ("map_ui_fallback", "DISPLAY", "When there is no run state, Overgrowth supplies map view defaults. TestMode skips this UI."),
        ("NullRunState", "get_Act", "Act") =>
            ("null_state_fallback", "SAVE", "A null run returns a mutable Overgrowth stand-in; this getter does not start a run."),
        ("NBestiary", "AddAct", "Encounter") =>
            ("compendium", "CATALOG", "Special Decimillipede bestiary layout uses the known encounter for its segment group."),
        ("NBestiary", "CreateEntries", "get_Acts") =>
            ("compendium", "CATALOG", "Enumerates acts to build bestiary pages."),
        ("NRelicCollectionCategory", "LoadRelics", "get_Acts") =>
            ("compendium", "CATALOG", "Groups Ancient relic collection sections by the act ancient catalogs."),
        ("ProgressSaveManager", "CheckFifteenBossesDefeatedEpoch", "get_Acts") =>
            ("progress_aggregate", "EPOCH", "Aggregates recorded boss wins for this character's fifteen-boss epoch gate."),
        ("Event1Epoch" or "Event2Epoch" or "Event3Epoch", "get_Events", "Event") =>
            ("epoch_membership", "EPOCH", "Declares one event attached to this unlock epoch, which gates seeded candidates."),
        ("UnlockState", "get_SharedAncients", "AncientEvent") =>
            ("epoch_gate", "EPOCH", "Returns Darv conditional on DarvEpoch, the actual shared-ancient generation input."),
        ("DebugActMap", "GenerateMap", "Act") =>
            ("debug", "DEBUG", "Debug UI map with Overgrowth."),
        ("ActConsoleCmd", "Process", "get_Acts") =>
            ("debug", "DEBUG", "Console act override/advance from explicit name; excluded from ordinary initiation."),
        ("UnlockConsoleCmd", "UnlockActs", "get_Acts") =>
            ("debug", "DEBUG", "Console marks act IDs as seen in the profile."),
        _ => throw new InvalidDataException("Unclassified pool reference " + s),
    };
}

sealed record PoolIndex(Guid Mvid, Site[] allSites);
sealed record Site(string Owner, bool EventDerived, string Method, string Caller,
    int Offset, string OpCode, string Target, string Name, string? Generic);
