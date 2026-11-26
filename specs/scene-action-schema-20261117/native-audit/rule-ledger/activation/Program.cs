using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string prefix = "MegaCrit.Sts2.Core.";
const string expectedHash = "9CB4F1AD8C9F284AA8FEC3122FFD6D780BBF543D875C817ABDD12FF63FBF12B4";
if (args.Length != 2)
    throw new ArgumentException("Usage: Activation <fixed-original-dll> hooks|sites|overrides|lifecycle");
using (var input = File.OpenRead(args[0]))
    if (Convert.ToHexString(SHA256.HashData(input)) != expectedHash)
        throw new InvalidDataException("Fixed original DLL hash mismatch.");
using var module = ModuleDefinition.ReadModule(args[0]);
var types = module.GetTypes().ToDictionary(t => t.FullName);
var hook = types[prefix + "Hooks.Hook"];
var roots = hook.Methods.Where(m => m.IsStatic && m.IsPublic).OrderBy(m => m.Name)
    .ThenBy(m => m.MetadataToken.ToUInt32()).ToArray();
if (roots.Length != 148)
    throw new InvalidDataException("Unexpected Hook root count.");

const string run = prefix + "Runs.IRunState";
const string combat = prefix + "Combat.ICombatState";
const string listener = "IterateHookListeners";

TypeDefinition? GetType(TypeReference type) => types.GetValueOrDefault(type.GetElementType().FullName);

bool DefinedInHook(TypeDefinition type)
{
    for (TypeDefinition? current = type; current != null; current = current.DeclaringType)
        if (current == hook) return true;
    return false;
}

bool IsWithinModel(TypeDefinition type)
{
    for (TypeDefinition? current = type; current != null;
         current = current.BaseType == null ? null : GetType(current.BaseType))
        if (current.FullName == prefix + "Models.AbstractModel") return true;
    return false;
}

string ActivationFamily(TypeDefinition type)
{
    for (TypeDefinition? current = type; current != null;
         current = current.BaseType == null ? null : GetType(current.BaseType))
    {
        if (current.FullName == prefix + "Models.Singleton.MultiplayerScalingModel")
            return current.Name;
        if (current.Namespace == prefix + "Models" && current.Name is
            "AchievementModel" or "AfflictionModel" or "BadgeModel" or "CardModel" or
            "EnchantmentModel" or "ModifierModel" or "MonsterModel" or
            "OrbModel" or "PotionModel" or "PowerModel" or "RelicModel")
            return current.Name;
    }
    return "outside_builtin_lists";
}

MethodDefinition Slot(MethodDefinition method)
{
    if (method.HasOverrides)
        return Slot(method.Overrides.Single().Resolve());
    if (method.IsNewSlot || !method.IsVirtual) return method;
    for (var ancestor = method.DeclaringType.BaseType; ancestor != null;)
    {
        var type = GetType(ancestor);
        if (type == null) break;
        var candidate = type.Methods.SingleOrDefault(m => m.IsVirtual && m.Name == method.Name
            && m.GenericParameters.Count == method.GenericParameters.Count
            && m.ReturnType.FullName == method.ReturnType.FullName
            && m.Parameters.Select(p => p.ParameterType.FullName)
                .SequenceEqual(method.Parameters.Select(p => p.ParameterType.FullName)));
        if (candidate != null) return Slot(candidate);
        ancestor = type.BaseType;
    }
    return method;
}

IEnumerable<MethodDefinition> LoweredBodies(MethodDefinition method)
{
    foreach (var attribute in method.CustomAttributes)
        if (attribute.AttributeType.FullName is
            "System.Runtime.CompilerServices.AsyncStateMachineAttribute" or
            "System.Runtime.CompilerServices.IteratorStateMachineAttribute" or
            "System.Runtime.CompilerServices.AsyncIteratorStateMachineAttribute")
        {
            var generated = (TypeReference)attribute.ConstructorArguments.Single().Value;
            yield return types[generated.FullName].Methods.Single(m => m.Name == "MoveNext");
        }
}

string? Route(Instruction site, MethodReference call)
{
    var owner = call.DeclaringType.FullName;
    if (owner == hook.FullName && call.Name == "IterateCombatHookListeners") return "guarded_combat";
    if (call.Name == listener)
    {
        if (owner is combat or (prefix + "Combat.CombatState")) return "raw_combat";
        if (owner is run or (prefix + "Runs.RunState"))
            return site.Previous.OpCode.Code == Code.Ldnull ? "run_null_child" : "run_supplied_child";
    }

    if (call.Name == "Contains" && call is GenericInstanceMethod generic &&
        generic.GenericArguments.Any(t => t.FullName == prefix + "Models.AbstractModel")) return "contains_model";

    var declared = GetType(call.DeclaringType);
    if (site.OpCode.Code is Code.Callvirt or Code.Ldvirtftn && declared != null && IsWithinModel(declared))
    {
        var definition = call.GetElementMethod().Resolve();
        if (definition.IsVirtual && !definition.IsFinal) return "model_virtual";
    }
    return null;
}

IEnumerable<(MethodDefinition Body, Instruction Site, MethodReference Call, string Route)> Sites(MethodDefinition root)
{
    var pending = new Stack<MethodDefinition>();
    pending.Push(root);
    var seen = new HashSet<MethodDefinition>();
    while (pending.TryPop(out var body))
    {
        if (!seen.Add(body)) continue;
        foreach (var lowered in LoweredBodies(body)) pending.Push(lowered);
        if (!body.HasBody) continue;
        foreach (var site in body.Body.Instructions)
        {
            if (site.OpCode.Code is not (Code.Call or Code.Callvirt or Code.Ldftn or Code.Ldvirtftn) ||
                site.Operand is not MethodReference call) continue;
            var route = Route(site, call);
            if (route != null) yield return (body, site, call, route);
            var owner = GetType(call.DeclaringType);
            if (route == "guarded_combat" || owner == null || !DefinedInHook(owner)) continue;
            var callee = call.GetElementMethod().Resolve();
            if (callee.IsPublic && owner == hook)
            {
                yield return (body, site, call, "hook_call");
                continue;
            }
            if (owner == hook)
                yield return (body, site, call, "local_call");
            pending.Push(callee);
        }
    }
}

switch (args[1])
{
    case "hooks":
        Console.WriteLine("hook\ttoken\tguarded_combat\traw_combat\trun_null_child\trun_supplied_child\tcontains_model\tmodel_virtual\thook_calls");
        foreach (var root in roots)
        {
            var sites = Sites(root).ToLookup(s => s.Route);
            var counts = new[] { "guarded_combat", "raw_combat", "run_null_child", "run_supplied_child", "contains_model", "model_virtual", "hook_call" }
                .Select(route => sites[route].Count());
            Console.WriteLine($"{root.Name}\t{root.MetadataToken.ToUInt32():x8}\t{string.Join("\t", counts)}");
        }
        break;
    case "sites":
        Console.WriteLine("hook\ttoken\tbody\til\troute\tcallee\tchild_load");
        foreach (var root in roots)
            foreach (var site in Sites(root).OrderBy(s => s.Body.MetadataToken.ToUInt32()).ThenBy(s => s.Site.Offset))
            {
                var child = site.Route == "run_supplied_child" ? site.Site.Previous.ToString() : "-";
                Console.WriteLine($"{root.Name}\t{root.MetadataToken.ToUInt32():x8}\t{site.Body.DeclaringType.Name}.{site.Body.Name}\t{site.Site.Offset:x4}\t{site.Route}\t{site.Call.FullName}\t{child}");
            }
        break;
    case "overrides":
        var dispatch = roots.SelectMany(root => Sites(root)
            .Where(site => site.Route == "model_virtual")
            .Select(site => (root, Slot: Slot(site.Call.GetElementMethod().Resolve()))))
            .ToLookup(edge => edge.Slot, edge => edge.root.Name);
        Console.WriteLine("family\tmethod\tslot\thooks");
        foreach (var type in types.Values.Where(IsWithinModel).OrderBy(t => t.FullName, StringComparer.Ordinal))
            foreach (var method in type.Methods.Where(m => m.IsVirtual && (!m.IsNewSlot || m.HasOverrides)))
            {
                var slot = Slot(method);
                var sources = dispatch[slot].Distinct().OrderBy(s => s, StringComparer.Ordinal).ToArray();
                if (sources.Length > 0)
                    Console.WriteLine($"{ActivationFamily(type)}\t{method.FullName}\t{slot.FullName}\t{string.Join(",", sources)}");
            }
        break;
    case "lifecycle":
        var watched = new Dictionary<string, string[]>
        {
            [prefix + "Entities.Players.Player"] = ["ActivateHooks", "DeactivateHooks", "set_IsActiveForHooks", "AddRelicInternal", "RemoveRelicInternal", "MeltRelicInternal", "AddPotionInternal", "RemovePotionInternal"],
            [prefix + "Modding.ModHelper"] = ["SubscribeForRunStateHooks", "SubscribeForCombatStateHooks", "IterateAllRunStateSubscribers", "IterateAllCombatStateSubscribers"],
            [prefix + "Models.AbstractModel"] = ["get_ShouldReceiveCombatHooks"],
            [prefix + "Models.RelicModel"] = ["set_IsMelted", "set_HasBeenRemovedFromState"],
            [prefix + "Models.PotionModel"] = ["set_HasBeenRemovedFromState"],
            [prefix + "Models.CardModel"] = ["set_HasBeenRemovedFromState"],
            [prefix + "Entities.Creatures.Creature"] = ["set_CombatState", "ApplyPowerInternal", "RemovePowerInternal", "RemoveAllPowersAfterDeath"],
            [prefix + "Combat.CombatState"] = ["AddCreature", "RemoveCreature", listener],
            [prefix + "Runs.RunState"] = [listener],
            [combat] = [listener],
            [run] = [listener],
        };
        Console.WriteLine("kind\tmember\tmethod\til");
        foreach (var type in types.Values.OrderBy(t => t.FullName, StringComparer.Ordinal))
            foreach (var method in type.Methods)
            {
                if (method.Name.EndsWith(listener, StringComparison.Ordinal))
                    Console.WriteLine($"definition\t{type.FullName}\t{method.FullName}\t-");
                if (!method.HasBody) continue;
                foreach (var site in method.Body.Instructions)
                {
                    if (site.OpCode.Code is not (Code.Call or Code.Callvirt or Code.Ldftn or Code.Ldvirtftn) ||
                        site.Operand is not MethodReference call) continue;
                    var owner = call.DeclaringType.GetElementType().FullName;
                    if (watched.GetValueOrDefault(owner)?.Contains(call.Name) == true)
                        Console.WriteLine($"use\t{owner}.{call.Name}\t{method.FullName}\t{site.Offset:x4}");
                }
            }
        break;
    default:
        throw new ArgumentException(args[1]);
}
