using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using Mono.Cecil;
using Mono.Cecil.Cil;

var auditRules = args.Length == 2 && args[1] == "--rules";
if (!auditRules && args.Length != 3)
    throw new ArgumentException("Expected original sts2.dll, followed by --rules or the NativePoolRoots JSON and run-generation members TSV");
using (var dll = File.OpenRead(args[0]))
    if (Convert.ToHexStringLower(SHA256.HashData(dll)) != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
        throw new InvalidDataException("Expected the audited original build 24724944");
using var module = ModuleDefinition.ReadModule(args[0]);
if (auditRules)
{
    EncounterRules.Write(module);
    return;
}
using var rootsFile = JsonDocument.Parse(File.ReadAllText(args[1]));
var roots = rootsFile.RootElement;
if (module.Mvid != roots.GetProperty("Mvid").GetGuid())
    throw new InvalidDataException("Expected pool roots from the audited original");

var types = module.GetTypes().ToDictionary(t => t.FullName, StringComparer.Ordinal);
var registry = types["MegaCrit.Sts2.Core.Models.AbstractModelSubtypes"];
var registered = Instructions(registry).Select(row => row.Instruction)
    .Where(i => i.OpCode == OpCodes.Ldtoken && i.Operand is TypeReference)
    .Select(i => types[((TypeReference)i.Operand).FullName]).Distinct().ToArray();
var encounters = registered.Where(t => Derives(t, "EncounterModel")).ToArray();
var monsters = registered.Where(t => Derives(t, "MonsterModel")).ToArray();
if (encounters.Length != 98 || monsters.Length != 126)
    throw new InvalidDataException("Unexpected encounter or monster registration count");

var rootsByEncounter = File.ReadLines(args[2]).Select(line => line.Split('\t'))
    .Where(row => row[0] == "encounter").ToDictionary(row => row[3], StringComparer.Ordinal);
var actCatalog = roots.GetProperty("acts").EnumerateArray().SelectMany(act => Strings(act.GetProperty("encounter")));
var catalog = actCatalog.Concat(Strings(roots.GetProperty("eventEncounterCatalog"))).ToHashSet(StringComparer.Ordinal);
if (catalog.Count != 85 || !rootsByEncounter.Keys.ToHashSet().SetEquals(Strings(roots.GetProperty("encounterCandidates"))))
    throw new InvalidDataException("Encounter generation candidates or native catalog differ");

var randomRosters = new Dictionary<string, string>(StringComparer.Ordinal)
{
    ["BowlbugsNormal"] = "BowlbugRock@first,2 distinct ordered picks(Egg,Silk,Nectar)@middle,last",
    ["BowlbugsWeak"] = "BowlbugRock@odd,pick(BowlbugEgg,BowlbugNectar)@even",
    ["FlyconidNormal"] = "pick(LeafSlimeM,TwigSlimeM),Flyconid",
    ["RubyRaidersNormal"] = "3 distinct ordered picks among the five declared Raiders",
    ["SlimesNormal"] = "TwigSlimeM,LeafSlimeM,permute(TwigSlimeS,LeafSlimeS)",
    ["SlimesWeak"] = "S1,pick(LeafSlimeM,TwigSlimeM),S2; (S1,S2)=permute(LeafSlimeS,TwigSlimeS)",
    ["SlitheringStranglerNormal"] = "pick one branch(SnappingJaxfruit | medium slime | two independent small slimes),SlitheringStrangler",
};
var encountersByType = encounters.ToDictionary(t => t.FullName, StringComparer.Ordinal);
var ids = encounters.Concat(monsters).ToDictionary(t => t, t => Id(t, encountersByType.ContainsKey(t.FullName) ? "ENCOUNTER" : "MONSTER"));
var encounterRefs = encounters.ToDictionary(t => t, _ => new SortedSet<string>(StringComparer.Ordinal));
var outsideMonsterRefs = monsters.ToDictionary(t => t, _ => new SortedSet<string>(StringComparer.Ordinal));
var encounterIdTypes = encounters.ToDictionary(t => ids[t], StringComparer.Ordinal);
foreach (var type in types.Values)
{
    var owner = Outer(type);
    if (owner == registry) continue;
    foreach (var (method, instruction) in Instructions(type))
    {
        var site = $"{Short(method.DeclaringType.FullName)}::{method.Name}@{instruction.Offset:x4}";
        foreach (var target in ConcreteReferences(instruction.Operand))
            if (encountersByType.TryGetValue(target, out var encounter) && encounter != owner)
                encounterRefs[encounter].Add(site);
        if (instruction.Operand is string literal && encounterIdTypes.TryGetValue(literal, out var idEncounter) && idEncounter != owner)
            encounterRefs[idEncounter].Add(site);
        if (GenericTarget(instruction, "CreatureCmd", "Add") is { } summoned && outsideMonsterRefs.TryGetValue(summoned, out var summoning))
            summoning.Add("CreatureCmd.Add:" + site);
        if (!encountersByType.ContainsKey(owner.FullName) && GenericTarget(instruction, "ModelDb", "Monster") is { } monster
            && monster != owner && outsideMonsterRefs.TryGetValue(monster, out var discovery))
            discovery.Add("ModelDb.Monster:" + site);
    }
}

var rows = encounters.Select(EncounterRow).ToArray();
var battleRows = rows.Where(r => r.Status == "regular_battle").ToArray();
if (battleRows.Length != 87 || rows.Count(r => r.Shape == "random_composition") != randomRosters.Count)
    throw new InvalidDataException("Unexpected encounter entry or random-composition split");
Console.WriteLine("category\tid\tfull_type\tstatus\tentry_sources\tnative_catalog\tinitial_shape\tinitial_roster\tinitial_monsters\tdeclared_noninitial_or_all_possible\tdeclared_slots\tvariant_setup_or_other_encounters\treference_sites");
foreach (var row in rows.OrderBy(r => ids[r.Type], StringComparer.Ordinal))
{
    Print("encounter", ids[row.Type], row.Type.FullName, row.Status, row.Source,
        catalog.Contains(row.Type.Name) ? "yes" : "no", row.Shape, row.Roster, Join(row.Initial.Select(t => ids[t])),
        Join(row.Possible.Select(t => ids[t])), Join(row.Slots), row.Variants, Join(encounterRefs[row.Type]));
}

foreach (var monster in monsters.OrderBy(t => ids[t], StringComparer.Ordinal))
{
    var initial = battleRows.Where(r => r.Initial.Contains(monster)).Select(r => ids[r.Type]).Order(StringComparer.Ordinal).ToArray();
    var later = battleRows.Where(r => r.Possible.Contains(monster) && !r.Initial.Contains(monster)).Select(r => ids[r.Type]).Order(StringComparer.Ordinal).ToArray();
    var outside = rows.Where(r => r.Status != "regular_battle" && r.Possible.Contains(monster)).Select(r => ids[r.Type]).Order(StringComparer.Ordinal);
    var inCatalog = rows.Any(r => catalog.Contains(r.Type.Name) && r.Possible.Contains(monster));
    var status = initial.Length > 0 ? "initial_member"
        : later.Length > 0 ? "declared_noninitial"
        : monster.Namespace.EndsWith(".Mocks", StringComparison.Ordinal) ? "test_model"
        : rows.Any(r => r.Status == "scene_only" && r.Initial.Contains(monster)) ? "scene_only"
        : "no_initial_entry";
    Print("monster", ids[monster], monster.FullName, status, Join(initial), inCatalog ? "yes" : "no",
        "-", "-", "-", Join(later), "-", Join(outside), Join(outsideMonsterRefs[monster]));
}

Encounter EncounterRow(TypeDefinition type)
{
    var generate = type.Methods.Single(m => m.Name == "GenerateMonsters");
    var declared = type.Methods.Single(m => m.Name == "get_AllPossibleMonsters");
    var slots = type.Methods.SingleOrDefault(m => m.Name == "get_Slots")?.Body.Instructions
        .Where(i => i.OpCode == OpCodes.Ldstr).Select(i => (string)i.Operand).ToArray() ?? [];
    var possible = DeclaredMonsters(declared).Distinct().OrderBy(t => ids[t], StringComparer.Ordinal).ToArray();
    var direct = FactoryTargets(generate, "Monster").ToArray();
    var initial = direct;
    var source = rootsByEncounter.TryGetValue(type.Name, out var root) ? root[1] + "/" + root[2] : "-";
    var status = root?[2] switch
    {
        "event_layout" => "scene_only",
        not null => "regular_battle",
        _ when type.Name == "DeprecatedEncounter" => "load_fallback",
        _ when type.Namespace.EndsWith(".Mocks", StringComparison.Ordinal) &&
            type.Methods.Single(m => m.Name == "get_IsMock").Body.Instructions[0].OpCode == OpCodes.Ldc_I4_1
            && encounterRefs[type].Count == 0 => "test_model",
        _ when encounterRefs[type].Count == 0 => "registered_only",
        _ => throw new InvalidDataException("Unreviewed encounter source: " + type.FullName)
    };
    var setup = generate.Body.Instructions
        .Where(i => i.Operand is MethodReference m &&
            (m.DeclaringType.Name == "Rng" || m.Name.StartsWith("set_", StringComparison.Ordinal)
                || m.Name == "EnsureCorpseSlugsStartWithDifferentMoves"))
        .Select(i => $"{((MethodReference)i.Operand).DeclaringType.Name}.{((MethodReference)i.Operand).Name}@{i.Offset:x4}");
    var variants = Join(setup);
    var shape = "fixed";
    string roster;
    if (randomRosters.TryGetValue(type.Name, out var expression))
    {
        if (!generate.Body.Instructions.Any(i => i.Operand is MethodReference m && m.DeclaringType.Name == "Rng"))
            throw new InvalidDataException("Expected roster RNG: " + type.FullName);
        initial = possible;
        shape = "random_composition";
        roster = expression;
    }
    else
    {
        string[] attachedSlots;
        if (type.Name == "DenseVegetationEventEncounter")
        {
            initial = Enumerable.Repeat(initial.Single(), slots.Length).ToArray();
            attachedSlots = slots;
        }
        else
        {
            attachedSlots = generate.Body.Instructions.Where(i => i.Operand is MethodReference reference
                && reference.DeclaringType.Name == "ValueTuple`2" && reference.Name == ".ctor")
                .Select(i => Slot(i.Previous, slots)).ToArray();
        }
        if (initial.Length != attachedSlots.Length || initial.Any(m => !possible.Contains(m)))
            throw new InvalidDataException("Encounter tuple or declared species mismatch: " + type.FullName);
        roster = Join(initial.Zip(attachedSlots, (monster, slot) => ids[monster] + "@" + slot));
        if (variants != "-") shape = "fixed_with_setup";
        if (initial.Length == 0) shape = "empty";
    }
    return new(type, status, source, shape, roster, initial.Distinct().ToArray(), possible, slots, variants);
}

IEnumerable<TypeDefinition> DeclaredMonsters(MethodDefinition getter)
{
    var helpers = getter.Body.Instructions.Select(i => i.Operand).OfType<MethodReference>()
        .Where(m => m.DeclaringType.FullName == getter.DeclaringType.FullName && m.Name == "get_Bugs")
        .Select(m => m.Resolve()).Prepend(getter).ToArray();
    var initializers = helpers.SelectMany(m => m.Body.Instructions).Select(i => i.Operand).OfType<FieldReference>()
        .Select(field => types.GetValueOrDefault(field.DeclaringType.FullName)?.Methods.SingleOrDefault(m => m.Name == ".cctor"))
        .OfType<MethodDefinition>().Distinct();
    return helpers.Concat(initializers).SelectMany(m => FactoryTargets(m, "Monster"));
}

IEnumerable<TypeDefinition> FactoryTargets(MethodDefinition method, string factory) =>
    method.Body.Instructions.Select(i => GenericTarget(i, "ModelDb", factory)).OfType<TypeDefinition>();

TypeDefinition? GenericTarget(Instruction i, string owner, string method) =>
    i.Operand is GenericInstanceMethod target && target.DeclaringType.Name == owner && target.Name == method
        ? types.GetValueOrDefault(target.GenericArguments.Single().FullName) : null;

bool Derives(TypeDefinition type, string name)
{
    for (var parent = type.BaseType; parent != null; parent = types.GetValueOrDefault(parent.FullName)?.BaseType)
        if (parent.FullName == "MegaCrit.Sts2.Core.Models." + name) return true;
    return false;
}

static IEnumerable<string> ConcreteReferences(object operand) => operand switch
{
    TypeReference t => [t.GetElementType().FullName],
    GenericInstanceMethod g => g.GenericArguments.Select(t => t.GetElementType().FullName).Append(g.DeclaringType.GetElementType().FullName),
    MethodReference m => [m.DeclaringType.GetElementType().FullName],
    FieldReference f => [f.DeclaringType.GetElementType().FullName, f.FieldType.GetElementType().FullName],
    _ => []
};

static string Slot(Instruction instruction, string[] slots) => instruction.OpCode.Code switch
{
    Code.Ldnull => "-",
    Code.Ldstr => (string)instruction.Operand,
    Code.Callvirt when instruction.Operand is MethodReference { Name: "get_Item" } => slots[instruction.Previous.OpCode.Code switch
    {
        Code.Ldc_I4_2 => 2,
        Code.Ldc_I4_3 => 3,
        Code.Ldc_I4_4 => 4,
        _ => throw new InvalidDataException("Unreviewed slot index: " + instruction.Previous)
    }],
    _ => throw new InvalidDataException("Unreviewed slot expression: " + instruction)
};

static TypeDefinition Outer(TypeDefinition t) => t.DeclaringType == null ? t : Outer(t.DeclaringType);
static string Short(string fullName) => fullName.Replace("MegaCrit.Sts2.Core.", "", StringComparison.Ordinal);
static string Id(TypeDefinition t, string category) =>
    category + "." + Regex.Replace(Regex.Replace(t.Name, @"([A-Za-z0-9]|\G(?!^))([A-Z])", "$1_$2")
        .ToUpperInvariant(), "[^A-Z0-9_]", "");
static IEnumerable<string> Strings(JsonElement array) => array.EnumerateArray().Select(x => x.GetString()!);
static IEnumerable<(MethodDefinition Method, Instruction Instruction)> Instructions(TypeDefinition type) =>
    type.Methods.Where(m => m.HasBody).SelectMany(m => m.Body.Instructions.Select(i => (m, i)));
static string Join(IEnumerable<string> items) => string.Join(',', items) is { Length: > 0 } value ? value : "-";
static void Print(params string[] cells) => Console.WriteLine(string.Join('\t', cells));

internal sealed record Encounter(TypeDefinition Type, string Status, string Source, string Shape, string Roster,
    TypeDefinition[] Initial, TypeDefinition[] Possible, string[] Slots, string Variants);
