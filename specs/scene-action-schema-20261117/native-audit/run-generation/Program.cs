using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 2)
    throw new ArgumentException("Expected original sts2.dll and the NativePoolRoots JSON output");
using (var stream = File.OpenRead(args[0]))
{
    var sha = Convert.ToHexStringLower(SHA256.HashData(stream));
    if (sha != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
        throw new InvalidDataException("Expected the audited original build 24724944");
}
using var module = ModuleDefinition.ReadModule(args[0]);
using var roots = JsonDocument.Parse(File.ReadAllText(args[1]));
var input = roots.RootElement;
if (input.GetProperty("Mvid").GetGuid() != module.Mvid)
    throw new InvalidDataException("Pool roots belong to a different native assembly");

const string models = "MegaCrit.Sts2.Core.Models.";
var encounterType = module.GetType(models + "EncounterModel");
var roomTypes = EnumFields(GetMethod(encounterType, "get_RoomType").ReturnType.Resolve());
var tagType = GetMethod(encounterType, "get_Tags").ReturnType as GenericInstanceType
    ?? throw new InvalidDataException("Unexpected EncounterModel.Tags type");
var tags = EnumFields(tagType.GenericArguments.Single().Resolve());

var encounterRoots = input.GetProperty("acts").EnumerateArray()
    .SelectMany(act => Strings(act.GetProperty("encounter")).Select(encounter => (Act: act.GetProperty("act").GetString()!, Encounter: encounter)));
var map = encounterRoots.ToDictionary(entry => entry.Encounter, entry => entry.Act);
var eventIds = Strings(input.GetProperty("eventCandidates")).ToHashSet();
var eventCombat = input.GetProperty("eventCombat").EnumerateArray()
    .Where(root => eventIds.Contains(root.GetProperty("owner").GetString()!))
    .SelectMany(root => Strings(root.GetProperty("encounters"))
        .Select(encounter => (Owner: root.GetProperty("owner").GetString()!, Encounter: encounter)))
    .ToLookup(entry => entry.Encounter, entry => entry.Owner);
var eventSites = input.GetProperty("allSites").EnumerateArray()
    .Where(site => site.GetProperty("EventDerived").GetBoolean()
        && eventIds.Contains(site.GetProperty("Owner").GetString()!.Split('.').Last()))
    .ToLookup(site => site.GetProperty("Caller").GetString()!);
var eventFights = eventSites.Where(group => group.Any(site =>
        site.GetProperty("Name").GetString() == "EnterCombatWithoutExitingEvent"))
    .SelectMany(group => group.Select(site => site.GetProperty("Generic").GetString()))
    .OfType<string>().Select(name => name.Split('.').Last()).ToHashSet();

Console.WriteLine("record\troot\tfamily\tmodel\tfacts");
foreach (var act in input.GetProperty("acts").EnumerateArray())
{
    var name = act.GetProperty("act").GetString()!;
    var type = module.GetType(models + "Acts." + name);
    var index = Constant(GetMethod(type, "get_Index"));
    var rooms = Constant(GetMethod(type, "get_BaseNumberOfRooms"));
    var weak = Constant(GetMethod(type, "get_NumberOfWeakEncounters"));
    var bossOrder = GenericModels(GetMethod(type, "get_BossDiscoveryOrder"), "Encounter");
    var firstRun = GetMethod(type, "ApplyActDiscoveryOrderModifications");
    var forced = firstRun.Body.Instructions.Select((instruction, offset) => (instruction, offset))
        .Where(row => row.instruction.Operand is GenericInstanceMethod callee && callee.Name == "SwapToOrCreateAtIndex")
        .Select(row =>
        {
            var callee = (GenericInstanceMethod)row.instruction.Operand;
            var list = firstRun.Body.Instructions[row.offset - 2].Operand as FieldReference
                ?? throw new InvalidDataException("Unexpected first-run list access");
            return list.Name + ":" + Integer(firstRun.Body.Instructions[row.offset - 1])
                + "=" + callee.GenericArguments.Last().Name;
        });
    Print("act", name, "generation", "-", $"index={index};rooms={rooms};weak_draws={weak};discovery_order={string.Join(',', bossOrder)};first_run={string.Join(',', forced)}");
}

foreach (var name in Strings(input.GetProperty("encounterCandidates")))
{
    var type = module.GetType(models + "Encounters." + name);
    var classification = roomTypes[Constant(InheritedMethod(type, "get_RoomType"))];
    var isWeak = Constant(InheritedMethod(type, "get_IsWeak")) != 0;
    var tagMethod = InheritedMethod(type, "get_Tags");
    var tagNames = TagValues(tagMethod).Select(value => tags[value]).Order(StringComparer.Ordinal);
    var root = map.GetValueOrDefault(name) ?? string.Join(',', eventCombat[name].Order(StringComparer.Ordinal));
    if (root.Length == 0)
        root = "ModelDb.EventEncounters";
    string family;
    if (map.ContainsKey(name))
        family = classification == "Monster" ? isWeak ? "weak" : "regular" : classification.ToLowerInvariant();
    else
        family = eventFights.Contains(name) ? "event_combat" : "event_layout";
    Print("encounter", root, family, name, $"room={classification};weak={isWeak.ToString().ToLowerInvariant()};tags={string.Join(',', tagNames)}");
}

var eventRoots = input.GetProperty("acts").EnumerateArray()
    .SelectMany(act => Strings(act.GetProperty("events")).Select(e => (Root: act.GetProperty("act").GetString()!, Event: e)))
    .Concat(Strings(input.GetProperty("sharedEvents")).Select(e => (Root: "shared", Event: e)))
    .Concat(Strings(input.GetProperty("finale")).Select(e => (Root: "finale", Event: e)))
    .ToLookup(entry => entry.Event, entry => entry.Root);
var gates = Enumerable.Range(1, 3).Select(index =>
    GenericModels(GetMethod(module.GetType("MegaCrit.Sts2.Core.Timeline.Epochs.Event" + index + "Epoch"), "get_Events"), "Event")
        .Select(name => (Name: name, Index: index))).SelectMany(rows => rows).ToLookup(entry => entry.Name, entry => entry.Index);
foreach (var name in Strings(input.GetProperty("eventCandidates")))
{
    var type = module.GetType(models + "Events." + name);
    var allowed = InheritedMethod(type, "IsAllowed");
    Print("event", string.Join(',', eventRoots[name].Order(StringComparer.Ordinal)), "room_event", name,
        $"epoch={string.Join(',', gates[name])};is_allowed={allowed.DeclaringType.Name}");
}

var ancientRoots = input.GetProperty("acts").EnumerateArray()
    .SelectMany(act => Strings(act.GetProperty("ancients")).Select(e => (Root: act.GetProperty("act").GetString()!, Ancient: e)))
    .Concat(Strings(input.GetProperty("sharedAncients")).Select(e => (Root: "shared_later_acts", Ancient: e)))
    .ToLookup(entry => entry.Ancient, entry => entry.Root);
foreach (var name in Strings(input.GetProperty("ancientCandidates")))
    Print("ancient", string.Join(',', ancientRoots[name].Order(StringComparer.Ordinal)), "ancient", name, "-");

static Dictionary<int, string> EnumFields(TypeDefinition type) => type.Fields
    .Where(field => field.HasConstant).ToDictionary(field => Convert.ToInt32(field.Constant), field => field.Name);

static IEnumerable<string> Strings(JsonElement values) => values.EnumerateArray().Select(value => value.GetString()!);

static MethodDefinition GetMethod(TypeDefinition type, string name)
    => type.Methods.Single(method => method.Name == name);

static MethodDefinition InheritedMethod(TypeDefinition type, string name)
{
    for (TypeDefinition? current = type; current != null; current = current.BaseType?.Resolve())
        if (current.Methods.SingleOrDefault(method => method.Name == name) is { } method)
            return method;
    throw new InvalidDataException("Missing method " + type.Name + "." + name);
}

static IEnumerable<string> GenericModels(MethodDefinition method, string factory) => method.Body.Instructions
    .Select(instruction => instruction.Operand)
    .OfType<GenericInstanceMethod>()
    .Where(callee => callee.Name == factory && callee.DeclaringType.Name == "ModelDb")
    .Select(callee => callee.GenericArguments.Single().Name);

static int Constant(MethodDefinition method)
{
    var instructions = method.Body.Instructions.Where(instruction => instruction.OpCode.Code != Code.Nop).ToArray();
    if (instructions.Length != 2 || instructions[1].OpCode.Code != Code.Ret)
        throw new InvalidDataException("Not an integer constant getter: " + method.FullName);
    return Integer(instructions[0]);
}

static IEnumerable<int> TagValues(MethodDefinition method)
{
    var code = method.Body.Instructions;
    if (code.Count == 2 && code[0].Operand is GenericInstanceMethod empty && empty.Name == "Empty")
        yield break;
    if (code.Count == 3 && code[1].OpCode.Code == Code.Newobj
        && code[1].Operand is MethodReference constructor && constructor.DeclaringType.Name.StartsWith("<>z__ReadOnlySingleElementList", StringComparison.Ordinal))
    {
        yield return Integer(code[0]);
        yield break;
    }
    var seen = 0;
    for (var i = 0; i < code.Count; ++i)
    {
        if (code[i].OpCode.Code is not (Code.Stelem_I4 or Code.Stelem_I)) continue;
        yield return Integer(code[i - 1]);
        seen++;
    }
    if (seen == 0)
        throw new InvalidDataException("Unknown encounter tag getter: " + method.FullName);
}

static int Integer(Instruction instruction) => instruction.OpCode.Code switch
{
    Code.Ldc_I4_M1 => -1,
    Code.Ldc_I4_0 => 0,
    Code.Ldc_I4_1 => 1,
    Code.Ldc_I4_2 => 2,
    Code.Ldc_I4_3 => 3,
    Code.Ldc_I4_4 => 4,
    Code.Ldc_I4_5 => 5,
    Code.Ldc_I4_6 => 6,
    Code.Ldc_I4_7 => 7,
    Code.Ldc_I4_8 => 8,
    Code.Ldc_I4 or Code.Ldc_I4_S => Convert.ToInt32(instruction.Operand),
    _ => throw new InvalidDataException("Expected an IL integer constant, got " + instruction)
};

static void Print(string record, string root, string family, string model, string facts)
    => Console.WriteLine(string.Join('\t', record, root, family, model, facts));
