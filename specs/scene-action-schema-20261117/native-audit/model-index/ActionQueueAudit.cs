using Mono.Cecil;
using Mono.Cecil.Cil;

internal static class ActionQueueAudit
{
    internal static void Write(ModuleDefinition module)
    {
        const string gameAction = "MegaCrit.Sts2.Core.GameActions.GameAction";
        const string queue = "MegaCrit.Sts2.Core.GameActions.Multiplayer.ActionQueue";
        var types = module.GetTypes().ToDictionary(type => type.FullName, StringComparer.Ordinal);
        var actions = types.Values.Where(type => IsAction(type, gameAction, types))
            .ToDictionary(type => type.FullName, StringComparer.Ordinal);
        var sinks = new HashSet<string>(StringComparer.Ordinal)
        {
            queue + "Synchronizer::RequestEnqueue",
            queue + "Synchronizer::RequestEnqueueHookAction",
            queue + "Set::EnqueueWithoutSynchronizing",
        };
        var declarations = types.Values.SelectMany(type => type.Methods)
            .Where(method => sinks.Contains(method.DeclaringType.FullName + "::" + method.Name))
            .Select(method => method.FullName).ToHashSet(StringComparer.Ordinal);
        if (declarations.Count != sinks.Count || !types.ContainsKey(gameAction) || actions.Count == 0)
            throw new InvalidDataException("Expected GameAction and three queue entries in the original assembly");

        var rows = actions.Values.Select(type => $"type\t{type.FullName}\t{type.BaseType.FullName}")
            .Concat(declarations.Select(signature => $"entry\t{signature}")).ToList();
        foreach (var method in types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is not MethodReference target) continue;
            string kind;
            if (instruction.OpCode.Code == Code.Newobj && actions.ContainsKey(target.DeclaringType.FullName))
                kind = "construct";
            else if (declarations.Contains(target.FullName))
                kind = "queue-reference";
            else continue;
            rows.Add($"{kind}\t{method.FullName}\t{instruction.Offset:x4}\t{instruction.OpCode.Name}\t{target.FullName}");
        }
        rows.Sort(StringComparer.Ordinal);
        foreach (var row in rows) Console.WriteLine(row);
    }

    private static bool IsAction(TypeDefinition type, string root, Dictionary<string, TypeDefinition> types)
    {
        var parent = type.BaseType;
        while (parent != null)
        {
            if (parent.FullName == root) return true;
            if (!types.TryGetValue(parent.FullName, out var definition)) break;
            parent = definition.BaseType;
        }
        return false;
    }
}
