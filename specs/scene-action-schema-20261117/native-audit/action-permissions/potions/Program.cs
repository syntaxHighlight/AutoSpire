using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string core = "MegaCrit.Sts2.Core.";
const string potionModel = core + "Models.PotionModel";
const string potionPool = core + "Models.PotionPoolModel";
const string modelDb = core + "Models.ModelDb";
const string combatManager = core + "Combat.CombatManager";
const string player = core + "Entities.Players.Player";
const string targetManager = core + "Nodes.Combat.NTargetManager";
const string popup = core + "Nodes.Potions.NPotionPopup";
const string holder = core + "Nodes.Potions.NPotionHolder";
const string queue = core + "GameActions.Multiplayer.ActionQueueSynchronizer";

if (args.Length != 2 || args[1] is not ("models" or "calls" or "simple-lifecycle"))
    throw new ArgumentException("Expected the fixed original sts2.dll and models, calls, or simple-lifecycle");
using var source = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(source)) != original)
    throw new InvalidDataException("Unexpected source assembly SHA-256");
source.Position = 0;
using var module = ModuleDefinition.ReadModule(source);
var types = module.GetTypes().ToDictionary(type => type.FullName);

bool Inherits(TypeDefinition type, string family)
{
    for (var cursor = type; cursor.BaseType is { } parent && types.TryGetValue(parent.FullName, out cursor);)
        if (cursor.FullName == family) return true;
    return false;
}

MethodDefinition EffectiveMethod(TypeDefinition type, string name)
{
    for (var cursor = type; ; cursor = types[cursor.BaseType.FullName])
        if (cursor.Methods.SingleOrDefault(method => method.Name == name) is { } method)
            return method;
}

string EnumConstant(TypeReference type, Instruction value)
{
    var constant = value.OpCode.Code switch
    {
        Code.Ldc_I4_0 => 0,
        Code.Ldc_I4_1 => 1,
        Code.Ldc_I4_2 => 2,
        Code.Ldc_I4_3 => 3,
        Code.Ldc_I4_4 => 4,
        Code.Ldc_I4_5 => 5,
        Code.Ldc_I4_6 => 6,
        Code.Ldc_I4_7 => 7,
        Code.Ldc_I4_8 => 8,
        Code.Ldc_I4 or Code.Ldc_I4_S => Convert.ToInt32(value.Operand),
        _ => throw new InvalidDataException("Unexpected enum constant: " + value),
    };
    return types[type.FullName].Fields.Single(field => field.HasConstant && (int)field.Constant == constant).Name;
}

string EnumValue(MethodDefinition getter)
{
    var il = getter.Body.Instructions.ToArray();
    if (il is [var value, { OpCode.Code: Code.Ret }])
        return EnumConstant(getter.ReturnType, value);
    if (il is [ { Operand: MethodReference instance }, { Operand: MethodReference inProgress },
            { OpCode.Code: Code.Brtrue_S or Code.Brtrue, Operand: Instruction inCombat },
            var outside, { OpCode.Code: Code.Ret }, var inside, { OpCode.Code: Code.Ret } ]
        && instance.DeclaringType.FullName == combatManager && instance.Name == "get_Instance"
        && inProgress.DeclaringType.FullName == combatManager && inProgress.Name == "get_IsInProgress"
        && ReferenceEquals(inCombat, inside))
        return $"in-combat:{EnumConstant(getter.ReturnType, inside)};outside:{EnumConstant(getter.ReturnType, outside)}";
    throw new InvalidDataException("Unreviewed enum getter: " + getter.FullName);
}

string Short(string name) => name.Replace(core, "", StringComparison.Ordinal);
string Site(MethodDefinition method) => $"{Short(method.DeclaringType.FullName)}@{method.MetadataToken.ToUInt32():x8}";

var potions = types.Values.Where(type => !type.IsAbstract && Inherits(type, potionModel))
    .OrderBy(type => type.FullName, StringComparer.Ordinal).ToArray();
var potionTypes = potions.Select(type => type.FullName).ToHashSet(StringComparer.Ordinal);
var methods = types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody).ToArray();
IEnumerable<MethodDefinition> PoolSources(MethodDefinition generator)
{
    yield return generator;
    foreach (var instruction in generator.Body.Instructions)
        if (instruction.Operand is MethodReference { Name: "get_Potions" } getter
            && getter.DeclaringType.Namespace == core + "Timeline.Epochs")
            yield return types[getter.DeclaringType.FullName].Methods.Single(method => method.Name == getter.Name);
}

var pools = methods.Where(method => method.Name == "GenerateAllPotions" && Inherits(method.DeclaringType, potionPool))
    .SelectMany(generator => PoolSources(generator).SelectMany(method => method.Body.Instructions)
        .Where(il => il.Operand is GenericInstanceMethod call
            && call.DeclaringType.FullName == modelDb && call.Name == "Potion"
            && call.GenericArguments.Count == 1 && potionTypes.Contains(call.GenericArguments[0].FullName))
        .Select(il => (Model: ((GenericInstanceMethod)il.Operand).GenericArguments[0].FullName, Pool: generator.DeclaringType.Name)))
    .ToLookup(row => row.Model, row => row.Pool, StringComparer.Ordinal);

Console.WriteLine($"# sha256={original} mvid={module.Mvid}");
if (args[1] == "simple-lifecycle")
{
    SimplePotionLifecycle.Write(potions, methods);
    return;
}
if (args[1] == "models")
{
    Console.WriteLine("type\tpools\tusage\tusage_getter\ttarget\ttarget_getter\tcustom_check\tcombat_generation_getter\tnative_effect");
    foreach (var type in potions)
    {
        var membership = pools[type.FullName].Distinct().Order(StringComparer.Ordinal).ToArray();
        if (membership.Length == 0) throw new InvalidDataException("Potion has no known pool: " + type.FullName);
        var usage = EffectiveMethod(type, "get_Usage");
        var target = EffectiveMethod(type, "get_TargetType");
        Console.WriteLine(string.Join('\t',
            Short(type.FullName), string.Join(',', membership), EnumValue(usage), Site(usage), EnumValue(target), Site(target),
            Site(EffectiveMethod(type, "get_PassesCustomUsabilityCheck")),
            Site(EffectiveMethod(type, "get_CanBeGeneratedInCombat")), Site(EffectiveMethod(type, "OnUse"))));
    }
    return;
}

var potionEntrypoints = new HashSet<string>(StringComparer.Ordinal)
{
    "get_Usage", "get_TargetType", "get_PassesCustomUsabilityCheck", "get_CanBeGeneratedInCombat",
    "get_IsQueued", "CanUse", "ShouldQueue", "CanThrowAtAlly", "IsValidTarget",
    "EnqueueManualUse", "OnUseWrapper", "OnUse", "add_BeforeUse", "remove_BeforeUse",
};
var targetEntrypoints = new HashSet<string>(StringComparer.Ordinal)
{
    "AllowedToTargetNode", "AllowedToTargetCreature", "_Process", "OnCreatureHovered", "StartTargeting",
};
bool IsEdge(MethodReference call)
    => (call.DeclaringType.FullName == potionModel && potionEntrypoints.Contains(call.Name))
        || (call.DeclaringType.FullName == player && call.Name is "get_CanUseOrRemovePotions" or "set_CanUseOrRemovePotions")
        || (call.DeclaringType.FullName == targetManager && targetEntrypoints.Contains(call.Name));

string DeclaredTopLevel(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type.FullName;
}

bool OnPotionPath(MethodDefinition method) => DeclaredTopLevel(method.DeclaringType) is potionModel or popup or holder
    or core + "GameActions.UsePotionAction" or core + "GameActions.DiscardPotionGameAction";

bool ExtraEdge(MethodDefinition method, MethodReference call)
    => OnPotionPath(method) && ((call.DeclaringType.FullName == queue && call.Name == "RequestEnqueue")
        || (call.DeclaringType.FullName == targetManager && call.Name == "SelectionFinished")
        || (call.Name == ".ctor" && call.DeclaringType.FullName is core + "GameActions.UsePotionAction" or core + "GameActions.DiscardPotionGameAction")
        || call.DeclaringType.FullName is core + "Combat.ICombatState" or core + "Commands.PotionCmd")
    || (potionTypes.Contains(DeclaredTopLevel(method.DeclaringType))
        && (call.DeclaringType.FullName == core + "Commands.CardSelectCmd"
            || (call.DeclaringType.FullName == core + "Commands.CardPileCmd" && call.Name == "AutoPlayFromDrawPile")))
    || (DeclaredTopLevel(method.DeclaringType) == targetManager && call.Name is "get_IsHittable" or "ShouldAllowTargeting");

Console.WriteLine("kind\tsource\ttoken\toffset\tdispatch\ttarget");
foreach (var type in new[] { types[potionModel] }.Concat(potions))
foreach (var member in type.Methods.Where(method => potionEntrypoints.Contains(method.Name)))
{
    if (type.FullName != potionModel && member.Name is not ("get_PassesCustomUsabilityCheck" or "get_CanBeGeneratedInCombat"))
        continue;
    var dispatch = !member.IsVirtual ? "direct" : member.IsNewSlot ? "virtual-root" : "override";
    Console.WriteLine($"method\t{Short(member.FullName)}\t{member.MetadataToken.ToUInt32():x8}\t-\t{dispatch}\t-");
}
foreach (var method in methods.OrderBy(method => method.FullName, StringComparer.Ordinal))
foreach (var instruction in method.Body.Instructions)
{
    if (instruction.Operand is MethodReference call && (IsEdge(call) || ExtraEdge(method, call)))
        Console.WriteLine($"edge\t{Short(method.FullName)}\t{method.MetadataToken.ToUInt32():x8}\t{instruction.Offset:x4}\t{instruction.OpCode}\t{Short(call.FullName)}");
}
