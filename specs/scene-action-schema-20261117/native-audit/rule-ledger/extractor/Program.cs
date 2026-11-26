using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

using var module = ModuleDefinition.ReadModule(args[0]);
var types = module.GetTypes().ToDictionary(t => t.FullName);
if (args[1] == "--reward-sources")
{
    const string reward = "MegaCrit.Sts2.Core.Rewards.Reward";
    const string linked = "MegaCrit.Sts2.Core.Rewards.LinkedRewardSet";
    bool IsReward(TypeDefinition type)
    {
        var parent = type.BaseType;
        while (parent != null && types.TryGetValue(parent.FullName, out var definition))
        {
            if (definition.FullName == reward) return true;
            parent = definition.BaseType;
        }
        return false;
    }
    var rewards = types.Values.Where(IsReward).ToDictionary(type => type.FullName);
    var rows = rewards.Values.Select(type => $"type\t{type.FullName}\t-\t-").ToList();
    foreach (var method in types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is TypeReference { FullName: linked } linkedType)
                rows.Add($"{instruction.OpCode.Name}\t{method.FullName}\t{instruction.Offset:x4}\t{linkedType.FullName}");
            if (instruction.Operand is not MethodReference target) continue;
            bool constructor = instruction.OpCode.Code == Code.Newobj && rewards.ContainsKey(target.DeclaringType.FullName);
            bool parentAssignment = target.DeclaringType.FullName == reward && target.Name == "set_ParentRewardSet";
            bool customLabel = target.DeclaringType.FullName == "MegaCrit.Sts2.Core.Rewards.SpecialCardReward"
                && target.Name == "SetCustomDescriptionEncounterSource";
            bool linkedUse = target.DeclaringType.FullName == linked ||
                target is GenericInstanceMethod generic && generic.GenericArguments.Any(argument => argument.FullName == linked);
            if (constructor || parentAssignment || customLabel || linkedUse)
                rows.Add($"{instruction.OpCode.Name}\t{method.FullName}\t{instruction.Offset:x4}\t{target.FullName}");
        }
    Console.WriteLine("kind\tsource\til\ttarget");
    foreach (var row in rows.Order(StringComparer.Ordinal)) Console.WriteLine(row);
    return;
}
var hook = types["MegaCrit.Sts2.Core.Hooks.Hook"];
var names = hook.Methods.Where(m => m.IsPublic && m.IsStatic).Select(m => m.Name).ToHashSet();
TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}
var selectors = new List<object>();
var hookCallers = new List<object>();
var previews = new List<object>();
foreach (var type in types.Values)
    foreach (var method in type.Methods.Where(m => m.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.OpCode.Code is not (Code.Call or Code.Callvirt) || instruction.Operand is not MethodReference call) continue;
            var target = call.DeclaringType.GetElementType();
            var site = new { owner = Outer(type).FullName, caller = method.FullName, il = instruction.Offset, target = call.FullName };
            if (target.FullName is "MegaCrit.Sts2.Core.Commands.CardSelectCmd" or "MegaCrit.Sts2.Core.Commands.RelicSelectCmd") selectors.Add(site);
            if (target.FullName == hook.FullName && names.Contains(call.Name)) hookCallers.Add(site);
            if (target.FullName == "MegaCrit.Sts2.Core.Commands.CardCmd" && call.Name is "Preview" or "PreviewCardPileAdd" or "PreviewInternal") previews.Add(site);
        }
var definitions = JsonSerializer.Deserialize<Dictionary<string,string[]>>(File.ReadAllText(args[1]))!;
var anchors = new List<object>();
foreach (var (rule, members) in definitions)
    foreach (var member in members)
    {
        var parts = member.Split('.');
        var type = module.Types.Single(t => t.Name == parts[0]);
        var methods = type.Methods.Where(m => m.Name == parts[1]).ToList();
        if (methods.Count == 0) throw new InvalidDataException(member);
        foreach (var method in methods) anchors.Add(new { rule, signature = method.FullName });
    }
Console.WriteLine(JsonSerializer.Serialize(new { mvid = module.Mvid, anchors, selectors, hookCallers, previews }));
