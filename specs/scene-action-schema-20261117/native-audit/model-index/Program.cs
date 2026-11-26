using System.Text.Json;
using System.Text.RegularExpressions;

using Mono.Cecil;
using Mono.Cecil.Cil;

using var native = ModuleDefinition.ReadModule(args[0]);
var types = native.Types.ToDictionary(type => type.FullName);
var allTypes = native.GetTypes().ToArray();
if (args.Length == 2 && args[1] == "--action-queue")
{
    ActionQueueAudit.Write(native);
    return;
}
if (args.Length > 1)
{
    var members = args.Skip(1).ToHashSet(StringComparer.Ordinal);
    foreach (var type in allTypes)
    foreach (var method in type.Methods.Where(method => method.HasBody))
    foreach (var instruction in method.Body.Instructions)
    {
        if (instruction.OpCode.Code is not (Code.Call or Code.Callvirt)
            || instruction.Operand is not MethodReference called) continue;
        var member = called.DeclaringType.Name + "." + called.Name;
        if (members.Contains(member)) Console.WriteLine($"{member}\t{method.FullName}");
    }
    return;
}
var generated = types["MegaCrit.Sts2.Core.Models.AbstractModelSubtypes"];
var modelTypes = new HashSet<TypeDefinition>();
foreach (var instruction in generated.Methods.Where(method => method.HasBody).SelectMany(method => method.Body.Instructions))
{
    if (instruction.OpCode == OpCodes.Ldtoken && instruction.Operand is TypeReference reference
         && types.TryGetValue(reference.FullName, out var type))
        modelTypes.Add(type);
}
const string abstractModel = "MegaCrit.Sts2.Core.Models.AbstractModel";
string Slug(string txt) => Regex.Replace(Regex.Replace(Regex.Replace(txt.Trim(), @"([A-Za-z0-9]|\G(?!^))([A-Z])", "$1_$2").ToUpperInvariant(), @"\s+", "_"), "[^A-Z0-9_]", "");
string? GameId(TypeDefinition type) => ModelKind(type) is { } kind ? Slug(kind).Replace("_MODEL", "") + "." + Slug(type.Name) : null;

string? ModelKind(TypeDefinition type)
{
    while (type.BaseType != null)
    {
        if (type.BaseType.FullName == abstractModel) return type.Name;
        var baseRef = type.BaseType.GetElementType();
        if (!types.TryGetValue(baseRef.FullName, out var parent)) return null;
        type = parent;
    }
    return null;
}
TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}
var hooks = native.Types.Single(type => type.Name == "Hook");
var hookMethods = hooks.Methods.Where(method => method.IsStatic && method.IsPublic).ToArray();
var hookOverrides = native.Types
    .Where(type => ModelKind(type) != null)
    .SelectMany(type => type.Methods.Where(method => method.IsVirtual && !method.IsNewSlot)
        .Select(method => new { owner = type.Name, method = method.Name }))
    .Where(entry => hookMethods.Any(method => method.Name == entry.method))
    .ToArray();

var direct = allTypes.SelectMany(type => type.Methods.Where(method => method.HasBody)
    .SelectMany(method => method.Body.Instructions
        .Where(instruction => instruction.OpCode == OpCodes.Call || instruction.OpCode == OpCodes.Callvirt)
        .Select(instruction => instruction.Operand as MethodReference)
        .Where(callee => callee?.DeclaringType.Name is "CardSelectCmd" or "RelicSelectCmd")
        .Select(callee => new { type = Outer(type).Name, kind = ModelKind(Outer(type)), caller = method.FullName,
            callee = callee!.Name, target = callee.DeclaringType.Name }))).ToArray();

// Godot registers scripts from the whole assembly. Several live top-bar
// controls use a different namespace spelling, and labels also live outside Nodes.
var godotSharp = native.AssemblyReferences.Single(assembly => assembly.Name == "GodotSharp");
bool IsGodotAttribute(CustomAttribute attribute, string name) =>
    attribute.AttributeType.Scope is AssemblyNameReference scope && scope.FullName == godotSharp.FullName
    && attribute.AttributeType.FullName == name;
var registration = native.Assembly.CustomAttributes.Single(attribute =>
    IsGodotAttribute(attribute, "Godot.AssemblyHasScriptsAttribute"));
var scriptTypes = (CustomAttributeArgument[])registration.ConstructorArguments.Single().Value;
var registeredScripts = scriptTypes.Select(argument => (TypeReference)argument.Value).ToArray();
var scriptPaths = new Dictionary<TypeDefinition, string>();
var uniquePaths = new HashSet<string>(StringComparer.Ordinal);
foreach (var type in allTypes)
{
    var pathAttribute = type.CustomAttributes.SingleOrDefault(attribute =>
        IsGodotAttribute(attribute, "Godot.ScriptPathAttribute"));
    if (pathAttribute == null) continue;
    if (pathAttribute.ConstructorArguments.Single().Value is not string path
        || !path.StartsWith("res://", StringComparison.Ordinal) || !path.EndsWith(".cs", StringComparison.Ordinal)
        || !uniquePaths.Add(path))
        throw new InvalidDataException($"Invalid or duplicate Godot script path on {type.FullName}");
    scriptPaths.Add(type, path);
}
if (registeredScripts.Length != scriptPaths.Count || registeredScripts.Any(type => type.Scope != native)
    || !registeredScripts.Select(type => type.FullName).ToHashSet(StringComparer.Ordinal)
        .SetEquals(scriptPaths.Keys.Select(type => type.FullName)))
    throw new InvalidDataException("Godot's assembly registration and per-type script paths disagree");
const string nodesNamespace = "MegaCrit.Sts2.Core.Nodes";
var nodeHelpers = native.Types.Where(type => type.Namespace.Equals(nodesNamespace, StringComparison.OrdinalIgnoreCase)
    || type.Namespace.StartsWith(nodesNamespace + ".", StringComparison.OrdinalIgnoreCase));
var uiTypes = nodeHelpers.Union(scriptPaths.Keys)
    .Select(type => new { type = type.Name, fqcn = type.FullName, scriptPath = scriptPaths.GetValueOrDefault(type) })
    .OrderBy(row => row.fqcn, StringComparer.Ordinal);

Console.WriteLine(JsonSerializer.Serialize(new {
    mvid = native.Mvid,
    registered = modelTypes.Select(type => new { type = type.Name, fqcn = type.FullName, kind = ModelKind(type), id = GameId(type), is_abstract = type.IsAbstract, has_public_noargs = type.Methods.Any(method => method.IsConstructor && method.IsPublic && !method.HasParameters) }).OrderBy(row => row.fqcn),
    hooks = hookMethods.Select(method => new { symbol = method.Name, signature = method.FullName }).OrderBy(row => row.signature),
    hookOverrides,
    direct,
    uiTypes
}));
