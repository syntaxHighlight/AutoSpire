using Mono.Cecil;
using Mono.Cecil.Cil;

using var module = ModuleDefinition.ReadModule(args[0]);
var types = module.GetTypes().ToDictionary(type => type.FullName);
const string prefix = "MegaCrit.Sts2.Core.";
if (args is [_, "--target-state"])
{
    var targetMethods = new Dictionary<string, string[]>(StringComparer.Ordinal)
    {
        [prefix + "Commands.CreatureCmd"] = [
            "Heal", "GainMaxHp", "SetCurrentHp", "SetMaxHp", "SetMaxAndCurrentHp",
        ],
        [prefix + "Entities.Creatures.Creature"] = [
            "HealInternal", "SetCurrentHpInternal", "set_CurrentHp", "SetMaxHpInternal", "LoseHpInternal",
            "SetUniqueMonsterHpValue", "ScaleMonsterHpForMultiplayer",
        ],
        [prefix + "Models.Powers.AdaptablePower"] = ["DoRevive"],
        [prefix + "Models.Powers.ReattachPower"] = ["DoReattach"],
        [prefix + "Models.Powers.IllusionPower"] = ["ReviveMove"],
    };
    var fields = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        [prefix + "Entities.Creatures.Creature"] = "_currentHp",
        [prefix + "Models.Powers.AdaptablePower/Data"] = "isReviving",
        [prefix + "Models.Powers.IllusionPower/Data"] = "isReviving",
        [prefix + "Models.Powers.ReattachPower/Data"] = "isReviving",
    };
    foreach (var (type, field) in fields)
        _ = types[type].Fields.Single(member => member.Name == field);
    var revivalPowers = new HashSet<string>(StringComparer.Ordinal)
    {
        prefix + "Models.Powers.AdaptablePower",
        prefix + "Models.Powers.IllusionPower",
        prefix + "Models.Powers.ReattachPower",
    };
    var writes = new List<string>();
    foreach (var method in types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            var code = instruction.OpCode.Code;
            if ((code is Code.Call or Code.Callvirt or Code.Ldftn or Code.Ldvirtftn) &&
                instruction.Operand is MethodReference call &&
                targetMethods.TryGetValue(call.DeclaringType.FullName, out var names) && names.Contains(call.Name))
                writes.Add($"method\t{call.FullName}\t{method.FullName}@{instruction.Offset:x4}\t{instruction.OpCode}");
            if ((code is Code.Stfld or Code.Ldflda) && instruction.Operand is FieldReference field &&
                fields.TryGetValue(field.DeclaringType.FullName, out var name) && field.Name == name)
                writes.Add($"field\t{field.FullName}\t{method.FullName}@{instruction.Offset:x4}\t{instruction.OpCode}");
            if (instruction.Operand is GenericInstanceMethod generic &&
                generic.GenericArguments.Any(argument => revivalPowers.Contains(argument.FullName)))
                writes.Add($"revival-model-reference\t{generic.FullName}\t{method.FullName}@{instruction.Offset:x4}\t{instruction.OpCode}");
        }
    Console.WriteLine("kind\ttarget\tcaller\topcode");
    foreach (var site in writes.Order(StringComparer.Ordinal))
        Console.WriteLine(site.Replace(prefix, "", StringComparison.Ordinal));
    return;
}
if (args.Length != 1) throw new ArgumentException("Expected an original DLL and optional --target-state");
var entryPoints = new (string Type, string Name)[]
{
    ("Models.CardModel", "get_IsPlayable"),
    ("Models.PotionModel", "get_PassesCustomUsabilityCheck"),
    ("Entities.RestSite.RestSiteOption", "get_IsEnabled"),
    ("Entities.Merchant.MerchantEntry", "get_IsStocked"),
    ("Entities.Merchant.MerchantEntry", "get_EnoughGold"),
};

var rows = new List<string>();
foreach (var (typeName, name) in entryPoints)
{
    var declaration = types[prefix + typeName].Methods.Single(method =>
        method.Name == name && method.Parameters.Count == 0 && method.ReturnType.FullName == "System.Boolean");
    var member = declaration.FullName;
    rows.Add($"declaration\t{member}\t{member}");
    var concrete = new HashSet<string>(StringComparer.Ordinal) { member };
    foreach (var type in types.Values)
    {
        var ancestor = type.BaseType;
        while (ancestor != null && ancestor.GetElementType().FullName != declaration.DeclaringType.FullName)
            ancestor = types.GetValueOrDefault(ancestor.GetElementType().FullName)?.BaseType;
        if (ancestor == null) continue;
        foreach (var method in type.Methods.Where(method => method.Name == name && method.IsVirtual
            && !method.IsNewSlot && method.Parameters.Count == 0 && method.ReturnType.FullName == "System.Boolean"))
        {
            rows.Add($"override\t{member}\t{method.FullName}");
            concrete.Add(method.FullName);
        }
    }
    foreach (var method in types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody))
        foreach (var instruction in method.Body.Instructions)
            if ((instruction.OpCode.Code is Code.Call or Code.Callvirt) &&
                instruction.Operand is MethodReference target && concrete.Contains(target.FullName))
                rows.Add($"call\t{member}\t{method.FullName}@{instruction.Offset:x4} -> {target.FullName}");
}
Console.WriteLine("kind\tguard\tlocation");
foreach (var row in rows.Order(StringComparer.Ordinal))
    Console.WriteLine(row.Replace(prefix, "", StringComparison.Ordinal));
