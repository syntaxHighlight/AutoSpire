using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 1) throw new ArgumentException("Usage: PathOrigins sts2.dll.original");
using var input = File.OpenRead(args[0]);
var hash = Convert.ToHexStringLower(SHA256.HashData(input));
if (hash != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
    throw new InvalidDataException("Expected the fixed original assembly");
input.Position = 0;
using var module = ModuleDefinition.ReadModule(input);
var types = module.GetTypes().ToDictionary(type => type.FullName, StringComparer.Ordinal);
var bodies = types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody).ToArray();
const string core = "MegaCrit.Sts2.Core.";
var fields = new HashSet<string>(StringComparer.Ordinal);
var gettersUsed = new HashSet<string>(StringComparer.Ordinal);
var rows = new List<string>();
foreach (var method in bodies)
{
    BlockReader? reader = null;
    foreach (var instruction in method.Body.Instructions)
    {
        if (instruction.OpCode.Code is not (Code.Call or Code.Callvirt) ||
            instruction.Operand is not MethodReference called)
            continue;
        foreach (var parameter in ForwardedPathArguments(called))
        {
            reader ??= new BlockReader(method);
            rows.Add(Row("forwarder", method.FullName, instruction, $"{called.FullName} arg[{parameter}]",
                reader.Read(instruction, called.Parameters.Count - 1 - parameter)));
        }
        if (!PathArgument(called)) continue;
        reader ??= new BlockReader(method);
        var origin = reader.Read(instruction, called.Parameters.Count - 1);
        if (origin.Kind == "field") fields.Add(origin.Value);
        if (origin.Kind == "call") gettersUsed.Add(origin.Value);
        rows.Add(Row("loader", method.FullName, instruction, called.FullName, origin));
    }
}

foreach (var method in bodies.Where(method => gettersUsed.Contains(method.FullName)))
{
    var reader = new BlockReader(method);
    foreach (var instruction in method.Body.Instructions.Where(instruction => instruction.OpCode.Code == Code.Ret))
    {
        var origin = reader.Read(instruction, 0);
        if (origin.Kind == "field") fields.Add(origin.Value);
        rows.Add(Row("getter_return", method.FullName, instruction, method.FullName, origin));
    }
}

foreach (var method in bodies)
{
    BlockReader? reader = null;
    foreach (var instruction in method.Body.Instructions)
    {
        if (instruction.OpCode.Code is not (Code.Stfld or Code.Stsfld) ||
            instruction.Operand is not FieldReference field || !fields.Contains(field.FullName))
            continue;
        reader ??= new BlockReader(method);
        rows.Add(Row("field_store", method.FullName, instruction, field.FullName, reader.Read(instruction, 0)));
    }
}

var modelTypes = types[core + "Models.AbstractModelSubtypes"].Methods.Where(method => method.HasBody)
    .SelectMany(method => method.Body.Instructions).Where(instruction => instruction.OpCode.Code == Code.Ldtoken)
    .Select(instruction => (instruction.Operand as TypeReference)?.FullName).OfType<string>().Distinct(StringComparer.Ordinal);
foreach (var name in modelTypes.Where(types.ContainsKey))
{
    var type = types[name];
    var hierarchy = new List<TypeDefinition>();
    for (TypeDefinition? ancestor = type; ancestor != null; ancestor = types.GetValueOrDefault(ancestor.BaseType?.FullName ?? ""))
        hierarchy.Add(ancestor);
    foreach (var (model, getters) in new (string Model, string[] Getters)[]
    {
        ("MonsterModel", ["get_VisualsPath"]),
        ("EncounterModel", ["get_HasScene", "get_HasCustomBackground"]),
        ("EventModel", ["get_LayoutType"]),
        ("CharacterModel", ["get_IconPath"]),
        ("CardModel", ["get_HasBuiltInOverlay"]),
    })
    {
        if (!hierarchy.Any(ancestor => ancestor.FullName == core + "Models." + model)) continue;
        foreach (var getter in getters)
        {
            var method = hierarchy.SelectMany(ancestor => ancestor.Methods).First(entry => entry.Name == getter && !entry.HasParameters);
            var returns = method.Body.Instructions.Where(instruction => instruction.OpCode.Code == Code.Ret).ToArray();
            var origin = returns is [var result] ? new BlockReader(method).Read(result, 0) : new Origin("multiple_returns", "");
            rows.Add(Row("model_getter", name, null, method.FullName, origin));
        }
    }
}
foreach (var value in types[core + "Events.EventLayoutType"].Fields.Where(field => field.HasConstant))
    rows.Add(Row("layout_enum", value.Name, null, value.DeclaringType.FullName, new("integer", value.Constant.ToString()!)));

Console.WriteLine($"# sha256={hash} mvid={module.Mvid}");
Console.WriteLine("kind\towner\toffset\tmember\torigin\tvalue_json");
foreach (var row in rows.Order(StringComparer.Ordinal)) Console.WriteLine(row);

static string Row(string kind, string owner, Instruction? instruction, string member, Origin origin) =>
    $"{kind}\t{owner}\t{(instruction == null ? "-" : $"IL_{instruction.Offset:x4}")}\t{member}\t{origin.Kind}\t{JsonSerializer.Serialize(origin.Value)}";

static bool PathArgument(MethodReference called) =>
    called.Parameters.Count > 0 && called.Parameters[0].ParameterType.FullName == "System.String" &&
    (called.DeclaringType.FullName == "MegaCrit.Sts2.Core.Assets.AssetCache" && called.Name == "GetScene"
        || called.DeclaringType.FullName == "MegaCrit.Sts2.Core.Helpers.SceneHelper"
            && called.Name is "GetScenePath" or "Load" or "Instantiate"
        || called.DeclaringType.FullName == "Godot.ResourceLoader" && called.Name == "Load"
            && called is GenericInstanceMethod generic && generic.GenericArguments.Any(arg => arg.FullName == "Godot.PackedScene"));

static int[] ForwardedPathArguments(MethodReference called)
{
    const string prefix = "MegaCrit.Sts2.Core.";
    int[] indices = (called.DeclaringType.FullName, called.Name) switch
    {
        (prefix + "Commands.VfxCmd", "PlayNonCombatVfx") => [2],
        (prefix + "Commands.VfxCmd", "PlayFullScreenInCombat") => [0],
        (prefix + "Commands.VfxCmd", "PlayVfx" or "PlayOnSide" or "PlayOnCreature" or "PlayOnCreatures"
            or "PlayOnCreatureCenter" or "PlayOnCreatureCenters") => [1],
        (prefix + "Commands.Builders.AttackCommand", "WithAttackerFx" or "WithHitFx") => [0],
        (prefix + "Nodes.Vfx.Utilities.NVfxProjectileHandler", "Create") => [0, 1],
        _ => [],
    };
    return indices.Where(index => index < called.Parameters.Count &&
        called.Parameters[index].ParameterType.FullName == "System.String").ToArray();
}

internal readonly record struct Origin(string Kind, string Value);

internal sealed class BlockReader
{
    private readonly MethodDefinition _method;
    private readonly HashSet<Instruction> _joins;
    private readonly HashSet<Instruction> _exceptionEntries;
    private readonly ILookup<Instruction, Instruction> _incoming;

    internal BlockReader(MethodDefinition method)
    {
        _method = method;
        _incoming = method.Body.Instructions.SelectMany(instruction => instruction.Operand switch
            {
                Instruction target => [(Target: target, From: instruction)],
                Instruction[] targets => targets.Select(target => (Target: target, From: instruction)),
                _ => Enumerable.Empty<(Instruction Target, Instruction From)>(),
            }).ToLookup(entry => entry.Target, entry => entry.From);
        _exceptionEntries = method.Body.ExceptionHandlers.SelectMany(handler => new[] { handler.HandlerStart, handler.FilterStart })
            .OfType<Instruction>().ToHashSet();
        _joins = _incoming.Select(entry => entry.Key).Concat(_exceptionEntries).ToHashSet();
    }

    internal Origin Read(Instruction use, int depth, int budget = 12)
    {
        if (budget <= 0) return new("open_budget", "");
        for (var cursor = use; cursor != null; cursor = cursor.Previous)
        {
            if (_exceptionEntries.Contains(cursor)) return new("open_handler", $"IL_{cursor.Offset:x4}");
            var previous = cursor.Previous;
            var fallsThrough = previous != null && previous.OpCode.FlowControl is not (FlowControl.Branch or FlowControl.Return or FlowControl.Throw);
            if (_incoming.Contains(cursor))
            {
                var predecessors = fallsThrough ? _incoming[cursor].Append(previous!) : _incoming[cursor];
                var origins = predecessors.Distinct().Select(branch => ReadFrom(branch, depth, budget - 1)).Distinct().ToArray();
                return origins is [var common] ? common : new("open_control_flow", $"IL_{cursor.Offset:x4}");
            }
            if (!fallsThrough) return new("open_entry", "");
            if (CountStack(previous!, push: true) is not { } pushed) return new("open_stack", previous!.OpCode.Name);
            if (depth < pushed) return Resolve(previous!, budget - 1);
            if (CountStack(previous!, push: false) is not { } popped) return new("open_stack", previous!.OpCode.Name);
            depth += popped - pushed;
        }
        return new("open_entry", "");
    }

    private Origin ReadFrom(Instruction instruction, int depth, int budget)
    {
        if (budget <= 0) return new("open_budget", "");
        if (CountStack(instruction, push: true) is not { } pushed) return new("open_stack", instruction.OpCode.Name);
        if (depth < pushed) return Resolve(instruction, budget - 1);
        if (CountStack(instruction, push: false) is not { } popped) return new("open_stack", instruction.OpCode.Name);
        return Read(instruction, depth + popped - pushed, budget);
    }

    private Origin Resolve(Instruction value, int budget)
    {
        if (value.Operand is string literal && value.OpCode.Code == Code.Ldstr) return new("literal", literal);
        if (SmallInteger(value) is { } integer) return new("integer", integer.ToString());
        if (value.Operand is FieldReference field && value.OpCode.Code is Code.Ldfld or Code.Ldsfld)
            return new("field", field.FullName);
        if (value.Operand is MethodReference called && value.OpCode.Code is Code.Call or Code.Callvirt)
        {
            if (called.DeclaringType.FullName == "MegaCrit.Sts2.Core.Helpers.SceneHelper" && called.Name == "GetScenePath")
            {
                var inner = Read(value, 0, budget);
                return inner.Kind == "literal"
                    ? new("literal", "scenes/" + (inner.Value.StartsWith('/') ? inner.Value[1..] : inner.Value) + ".tscn")
                    : new("scene_helper", $"[{inner.Kind}] {inner.Value}");
            }
            if (called.DeclaringType.FullName == "System.String" && called.Name == "Concat" &&
                called.Parameters.Count <= 4 && called.Parameters.All(parameter => parameter.ParameterType.FullName == "System.String"))
            {
                var terms = Enumerable.Range(0, called.Parameters.Count).Reverse()
                    .Select(depth => Read(value, depth, budget)).ToArray();
                if (terms.All(term => term.Kind == "literal"))
                    return new("literal", string.Concat(terms.Select(term => term.Value)));
                return new("concatenate", string.Join(" + ", terms.Select(term =>
                    term.Kind == "literal" ? JsonSerializer.Serialize(term.Value) : $"[{term.Kind}] {term.Value}")));
            }
            return new("call", called.FullName);
        }
        if (Local(value, stores: false) is { } local)
        {
            for (var cursor = value.Previous; cursor != null; cursor = cursor.Previous)
            {
                if (_joins.Contains(cursor.Next) || cursor.OpCode.FlowControl is FlowControl.Branch or FlowControl.Cond_Branch
                    or FlowControl.Return or FlowControl.Throw) break;
                if (Local(cursor, stores: true) == local) return Read(cursor, 0, budget);
            }
            return new("open_local", local.ToString());
        }
        if (value.OpCode.Name.StartsWith("ldarg", StringComparison.Ordinal))
            return new("argument", value.Operand is ParameterReference parameter ? parameter.Name : value.OpCode.Name);
        if (value.OpCode.Code == Code.Dup) return Read(value, 0, budget);
        if (value.OpCode.Code == Code.Ldnull) return new("null", "");
        return new("open_value", $"{_method.Name}:{value.OpCode.Name}");
    }

    private static int? Local(Instruction value, bool stores) => (value.OpCode.Code, stores) switch
    {
        (Code.Ldloc_0, false) or (Code.Stloc_0, true) => 0,
        (Code.Ldloc_1, false) or (Code.Stloc_1, true) => 1,
        (Code.Ldloc_2, false) or (Code.Stloc_2, true) => 2,
        (Code.Ldloc_3, false) or (Code.Stloc_3, true) => 3,
        (Code.Ldloc or Code.Ldloc_S, false) or (Code.Stloc or Code.Stloc_S, true) => ((VariableReference)value.Operand).Index,
        _ => null,
    };

    private static int? SmallInteger(Instruction value) => value.OpCode.Code switch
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
        Code.Ldc_I4 or Code.Ldc_I4_S => Convert.ToInt32(value.Operand),
        _ => null,
    };

    private static int? CountStack(Instruction instruction, bool push)
    {
        var behaviour = push ? instruction.OpCode.StackBehaviourPush : instruction.OpCode.StackBehaviourPop;
        if (behaviour is StackBehaviour.Varpush or StackBehaviour.Varpop)
        {
            if (instruction.Operand is not MethodReference called) return null;
            if (push) return instruction.OpCode.Code == Code.Newobj || called.ReturnType.MetadataType != MetadataType.Void ? 1 : 0;
            return called.Parameters.Count + (called.HasThis && instruction.OpCode.Code != Code.Newobj ? 1 : 0);
        }
        var name = behaviour.ToString();
        if (name is "Pop0" or "Push0") return 0;
        if (name == "PopAll") return null;
        return name.Count(character => character == '_') + 1;
    }
}
