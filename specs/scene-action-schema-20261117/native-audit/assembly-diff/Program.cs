using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args is ["--setup-yield-matches", var path])
{
    using var assembly = AssemblyDefinition.ReadAssembly(path);
    var matches = assembly.MainModule.Types.SelectMany(type => type.NestedTypes)
        .SelectMany(nested => nested.NestedTypes)
        .Where(nested => nested.Name.Contains("YieldAwaiter") || nested.Name == "<>c")
        .SelectMany(nested => nested.Methods)
        .Where(method => method.Name == "get_IsCompleted" && method.Body is not null)
        .Select(Method).Order(StringComparer.Ordinal).ToArray();
    Console.WriteLine($"sha256\t{FileHash(path)}");
    Console.WriteLine($"setup_yield_matches\t{matches.Length}");
    foreach (var match in matches) Console.WriteLine($"match\t{match}");
    return;
}
if (args.Length != 2)
    throw new ArgumentException("Usage: AssemblyDiff original.dll patched.dll | --setup-yield-matches original.dll");
using var original = AssemblyDefinition.ReadAssembly(args[0]);
using var patched = AssemblyDefinition.ReadAssembly(args[1]);

var left = Methods(original);
var right = Methods(patched);
var compared = 0;
var changed = 0;
var added = 0;
var removed = 0;
var bodyPresence = 0;

Console.WriteLine($"original_sha256\t{FileHash(args[0])}");
Console.WriteLine($"patched_sha256\t{FileHash(args[1])}");
Console.WriteLine("difference\tmethod\tparts\tdetail");
foreach (var id in left.Keys.Union(right.Keys).Order(StringComparer.Ordinal))
{
    if (!left.TryGetValue(id, out var before))
    {
        added++;
        Console.WriteLine($"added\t{id}\tmethod\t{(right[id].HasBody ? "body" : "no-body")}");
        continue;
    }
    if (!right.TryGetValue(id, out var after))
    {
        removed++;
        Console.WriteLine($"removed\t{id}\tmethod\t{(before.HasBody ? "body" : "no-body")}");
        continue;
    }
    if (before.HasBody != after.HasBody)
    {
        bodyPresence++;
        Console.WriteLine($"changed\t{id}\tbody-presence\t{before.HasBody} -> {after.HasBody}");
        continue;
    }
    if (!before.HasBody) continue;

    compared++;
    var a = Normalize(before.Body);
    var b = Normalize(after.Body);
    var parts = new List<string>();
    if (a.InitLocals != b.InitLocals) parts.Add($"initlocals({a.InitLocals}->{b.InitLocals})");
    if (!a.Locals.SequenceEqual(b.Locals)) parts.Add("locals");
    if (!a.Handlers.SequenceEqual(b.Handlers)) parts.Add("handlers");
    if (!a.Instructions.SequenceEqual(b.Instructions)) parts.Add("instructions");
    if (parts.Count == 0) continue;

    changed++;
    var detail = new List<string>();
    if (parts.Contains("locals")) detail.Add($"locals{FirstChange(a.Locals, b.Locals)}");
    if (parts.Contains("handlers")) detail.Add($"handlers{FirstChange(a.Handlers, b.Handlers)}");
    if (parts.Contains("instructions")) detail.Add($"il{FirstChange(a.Instructions, b.Instructions)}");
    Console.WriteLine($"changed\t{id}\t{string.Join(",", parts)}\t{string.Join(" | ", detail)}");
}

Console.WriteLine($"original_methods\t{left.Count}");
Console.WriteLine($"patched_methods\t{right.Count}");
Console.WriteLine($"original_managed_bodies\t{left.Values.Count(method => method.HasBody)}");
Console.WriteLine($"patched_managed_bodies\t{right.Values.Count(method => method.HasBody)}");
Console.WriteLine($"compared_bodies\t{compared}");
Console.WriteLine($"unchanged_bodies\t{compared - changed}");
Console.WriteLine($"changed_bodies\t{changed}");
Console.WriteLine($"body_presence_changes\t{bodyPresence}");
Console.WriteLine($"added_methods\t{added}");
Console.WriteLine($"removed_methods\t{removed}");

static string FileHash(string path)
{
    using var stream = File.OpenRead(path);
    return Convert.ToHexStringLower(SHA256.HashData(stream));
}

static Dictionary<string, MethodDefinition> Methods(AssemblyDefinition assembly) =>
    assembly.Modules.SelectMany(module => module.GetTypes())
        .SelectMany(type => type.Methods)
        .ToDictionary(method => $"{method.Module.Name}:{Method(method)}", StringComparer.Ordinal);

static string FirstChange(string[] before, string[] after)
{
    var index = 0;
    while (index < before.Length && index < after.Length && before[index] == after[index]) index++;
    var oldLine = index < before.Length ? before[index] : "<end>";
    var newLine = index < after.Length ? after[index] : "<end>";
    return $"[{index}; {before.Length}->{after.Length}] {oldLine} -> {newLine}";
}

static (bool InitLocals, string[] Locals, string[] Handlers, string[] Instructions) Normalize(MethodBody body)
{
    var positions = new Dictionary<Instruction, int>();
    var index = 0;
    foreach (var instruction in body.Instructions)
    {
        positions.Add(instruction, index);
        if (instruction.OpCode.Code != Code.Nop) index++;
    }

    int Position(Instruction? target) => target is null ? index : positions[target];
    string InstructionText(Instruction instruction)
    {
        var (name, value) = ShortForm(instruction);
        if (value is not null) return $"{name} {value}";
        var operand = instruction.Operand switch
        {
            null => null,
            Instruction target => $"@{Position(target)}",
            Instruction[] targets => $"[{string.Join(",", targets.Select(target => $"@{Position(target)}"))}]",
            VariableReference local => local.Index.ToString(CultureInfo.InvariantCulture),
            ParameterReference parameter => (parameter.Index + (body.Method.HasThis ? 1 : 0)).ToString(CultureInfo.InvariantCulture),
            TypeReference type => Type(type),
            MethodReference method => Method(method),
            FieldReference field => $"{Type(field.DeclaringType)}::{field.Name}:{Type(field.FieldType)}",
            CallSite call => Signature(call),
            string literal => JsonSerializer.Serialize(literal),
            float single => $"f32:{BitConverter.SingleToUInt32Bits(single):x8}",
            double @double => $"f64:{BitConverter.DoubleToUInt64Bits(@double):x16}",
            int or sbyte or byte or long => Convert.ToString(instruction.Operand, CultureInfo.InvariantCulture),
            _ => throw new InvalidDataException($"Unknown IL operand on {instruction}: {instruction.Operand.GetType()}"),
        };
        return operand is null ? name : $"{name} {operand}";
    }

    var locals = body.Variables.Select(local => Type(local.VariableType)).ToArray();
    var handlers = body.ExceptionHandlers.Select(handler =>
        $"{handler.HandlerType} try {Position(handler.TryStart)}..{Position(handler.TryEnd)} " +
        $"handler {Position(handler.HandlerStart)}..{Position(handler.HandlerEnd)} " +
        $"filter {(handler.FilterStart is null ? "-" : Position(handler.FilterStart))} " +
        $"catch {(handler.CatchType is null ? "-" : Type(handler.CatchType))}").ToArray();
    var instructions = body.Instructions.Where(instruction => instruction.OpCode.Code != Code.Nop)
        .Select(InstructionText).ToArray();
    return (body.InitLocals, locals, handlers, instructions);
}

static (string Name, string? Value) ShortForm(Instruction instruction) => instruction.OpCode.Code switch
{
    Code.Ldarg_0 => ("ldarg", "0"),
    Code.Ldarg_1 => ("ldarg", "1"),
    Code.Ldarg_2 => ("ldarg", "2"),
    Code.Ldarg_3 => ("ldarg", "3"),
    Code.Ldloc_0 => ("ldloc", "0"),
    Code.Ldloc_1 => ("ldloc", "1"),
    Code.Ldloc_2 => ("ldloc", "2"),
    Code.Ldloc_3 => ("ldloc", "3"),
    Code.Stloc_0 => ("stloc", "0"),
    Code.Stloc_1 => ("stloc", "1"),
    Code.Stloc_2 => ("stloc", "2"),
    Code.Stloc_3 => ("stloc", "3"),
    Code.Ldc_I4_M1 => ("ldc.i4", "-1"),
    Code.Ldc_I4_0 => ("ldc.i4", "0"),
    Code.Ldc_I4_1 => ("ldc.i4", "1"),
    Code.Ldc_I4_2 => ("ldc.i4", "2"),
    Code.Ldc_I4_3 => ("ldc.i4", "3"),
    Code.Ldc_I4_4 => ("ldc.i4", "4"),
    Code.Ldc_I4_5 => ("ldc.i4", "5"),
    Code.Ldc_I4_6 => ("ldc.i4", "6"),
    Code.Ldc_I4_7 => ("ldc.i4", "7"),
    Code.Ldc_I4_8 => ("ldc.i4", "8"),
    // Other .s forms with the same opcode semantics use short operands or branch displacements.
    _ when instruction.OpCode.OperandType is OperandType.ShortInlineBrTarget or OperandType.ShortInlineArg
        or OperandType.ShortInlineVar || instruction.OpCode.Code == Code.Ldc_I4_S
        => (instruction.OpCode.Name[..^2], null),
    _ => (instruction.OpCode.Name, null),
};

static string Signature(IMethodSignature method) =>
    $"{method.CallingConvention}/{method.HasThis}/{method.ExplicitThis}" +
    $"({string.Join(",", method.Parameters.Select(parameter => Type(parameter.ParameterType)))}):{Type(method.ReturnType)}";

static string Method(MethodReference method)
{
    if (method is GenericInstanceMethod generic)
        return $"{Method(generic.ElementMethod)}<{string.Join(",", generic.GenericArguments.Select(Type))}>";
    return $"{Type(method.DeclaringType)}::{method.Name}`{method.GenericParameters.Count}{Signature(method)}";
}

static string Type(TypeReference type) => type switch
{
    GenericParameter parameter => $"{(parameter.Type == GenericParameterType.Method ? "!!" : "!")}{parameter.Position}",
    GenericInstanceType generic => $"{Type(generic.ElementType)}<{string.Join(",", generic.GenericArguments.Select(Type))}>",
    ByReferenceType reference => $"{Type(reference.ElementType)}&",
    PointerType pointer => $"{Type(pointer.ElementType)}*",
    ArrayType array => $"{Type(array.ElementType)}[{(array.IsVector ? "" : string.Join(",", array.Dimensions.Select(dimension =>
        $"{dimension.LowerBound}..{dimension.UpperBound}")))}]",
    PinnedType pinned => $"{Type(pinned.ElementType)} pinned",
    SentinelType sentinel => $"{Type(sentinel.ElementType)} sentinel",
    RequiredModifierType required => $"{Type(required.ElementType)} modreq({Type(required.ModifierType)})",
    OptionalModifierType optional => $"{Type(optional.ElementType)} modopt({Type(optional.ModifierType)})",
    FunctionPointerType pointer => $"fnptr {Signature(pointer)}",
    TypeSpecification => throw new InvalidDataException($"Unknown TypeSpec {type.FullName}"),
    _ => $"[{Scope(type.Scope)}]{type.FullName}",
};

static string Scope(IMetadataScope scope) => scope switch
{
    AssemblyNameReference assembly => assembly.FullName,
    ModuleDefinition module => module.Assembly.Name.FullName,
    ModuleReference module => module.Name,
    _ => throw new InvalidDataException($"Unknown metadata scope {scope}"),
};
