using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

using var index = JsonDocument.Parse(File.ReadAllText(args[1]));
var mockNames = index.RootElement.GetProperty("model").EnumerateObject()
    .SelectMany(group => group.Value.GetProperty("unexplained").EnumerateArray())
    .Select(entry => entry.GetString()!).ToHashSet();
var hookNames = index.RootElement.GetProperty("hooks").GetProperty("nativeOnly").EnumerateArray()
    .Select(entry => entry.GetString()!).ToHashSet();
var trackedRootNames = new HashSet<string>(mockNames) { "Deprived", "DeprivedCardPool", "MockPotionPool" };

using var module = ModuleDefinition.ReadModule(args[0]);
var types = module.GetTypes().ToArray();
var modelDbMethods = new HashSet<string> {
    "get_All", "get_AllAbstractModelSubtypes", "get_AllPowers", "get_AllPotions", "get_AllCards", "get_AllCardPools", "get_DebugEnchantments", "get_DebugAfflictions",
    "Init", "Inject", "DebugCard", "DebugPower", "DebugRelic", "DebugMonster",
    "Get", "GetByIdOrNull", "Contains", "GetCategoryType", "GetId"
};
var broadModelDb = new HashSet<string> {
    "get_All", "get_AllAbstractModelSubtypes", "get_AllPowers", "get_AllPotions", "get_AllCards", "get_AllCardPools", "get_DebugEnchantments",
    "get_DebugAfflictions", "Init", "Inject", "DebugCard", "DebugPower", "DebugRelic", "DebugMonster"
};
var details = new List<Site>();
var typeRefs = new HashSet<MockRef>();
var abstractMethods = new List<Site>();
TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}

IEnumerable<TypeReference> Refs(TypeReference type) => type switch {
    GenericInstanceType generic => new[] { generic.ElementType }.Concat(generic.GenericArguments.SelectMany(Refs)),
    TypeSpecification spec => Refs(spec.ElementType),
    _ => new[] { type },
};
IEnumerable<TypeReference> OperandTypes(object operand) => operand switch {
    TypeReference type => Refs(type),
    GenericInstanceMethod generic => Refs(generic.DeclaringType).Concat(generic.GenericArguments.SelectMany(Refs)),
    MethodReference method => Refs(method.DeclaringType),
    FieldReference field => Refs(field.DeclaringType).Concat(Refs(field.FieldType)),
    _ => Array.Empty<TypeReference>(),
};

foreach (var type in types)
{
    var owner = Outer(type);
    foreach (var method in type.Methods.Where(method => method.HasBody))
    {
        foreach (var instruction in method.Body.Instructions)
        {
            var operand = instruction.Operand;
            if (operand == null) continue;
            foreach (var target in OperandTypes(operand).Where(target => trackedRootNames.Contains(target.Name)))
                typeRefs.Add(new(target.Name, owner.FullName, method.FullName, instruction.OpCode.Name!, instruction.Offset));
            if (operand is not MethodReference callee) continue;
            if (callee.DeclaringType.Name == "Hook" && hookNames.Contains(callee.Name))
                details.Add(new("hook_call", callee.Name, owner.FullName, method.FullName, instruction.Offset, callee.FullName));
            if (owner.Name == "Hook" && callee.DeclaringType.Name.Contains("Model") && hookNames.Contains(method.Name.Split('<').Last().Split('>')[0]))
                abstractMethods.Add(new("dispatch", method.Name, owner.FullName, method.FullName, instruction.Offset, callee.FullName));
            if (callee.DeclaringType.Name == "ModelDb" && modelDbMethods.Contains(callee.Name)
                && (callee is not GenericInstanceMethod || broadModelDb.Contains(callee.Name)))
                details.Add(new("model_db", callee.Name, owner.FullName, method.FullName, instruction.Offset, callee.FullName));
            if (callee.DeclaringType.Name == "ReflectionHelper"
                && callee.Name.Contains("GetSubtypes", StringComparison.Ordinal))
                details.Add(new("reflection", callee.Name, owner.FullName, method.FullName, instruction.Offset, callee.FullName));
        }
    }
}
var abstractModel = types.Single(type => type.FullName == "MegaCrit.Sts2.Core.Models.AbstractModel");
var continuationSlot = abstractModel.Methods.Single(method => method.Name == "ShouldAllowSelectingMoreCardRewards");
var explicitOrDefaultSlotOverrides = types.SelectMany(type => type.Methods).Where(method => method != continuationSlot
    && (method.Overrides.Any(slot => slot.FullName == continuationSlot.FullName)
        || (method.IsVirtual && !method.IsNewSlot && method.Name == continuationSlot.Name
            && method.ReturnType.FullName == continuationSlot.ReturnType.FullName
            && method.Parameters.Select(parameter => parameter.ParameterType.FullName).SequenceEqual(
                continuationSlot.Parameters.Select(parameter => parameter.ParameterType.FullName)))))
    .Select(method => method.FullName).ToArray();

var mocks = trackedRootNames.Order().ToDictionary(name=>name, name=>typeRefs
    .Where(row=>row.Symbol == name && !row.Owner.EndsWith("."+name, StringComparison.Ordinal))
    .OrderBy(row=>row.Owner).ThenBy(row=>row.Caller).ThenBy(row=>row.Offset));
var hooks = hookNames.Order().ToDictionary(name=>name, name=>details
    .Where(row=>row.Kind=="hook_call" && row.Symbol==name)
    .OrderBy(row=>row.Owner).ThenBy(row=>row.Caller).ThenBy(row=>row.Offset));
Console.WriteLine(JsonSerializer.Serialize(new {
    module.Mvid, mocks, hooks, explicitOrDefaultSlotOverrides, modelDb = details.Where(x=>x.Kind is "model_db" or "reflection")
        .OrderBy(row=>row.Symbol).ThenBy(row=>row.Owner).ThenBy(row=>row.Caller).ThenBy(row=>row.Offset), dispatcher=abstractMethods
}));

internal sealed record Site(string Kind, string Symbol, string Owner, string Caller, int Offset, string Target);
internal sealed record MockRef(string Symbol, string Owner, string Caller, string Op, int Offset);
