using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 1) throw new ArgumentException("Usage: DynamicSources sts2.dll.original");
const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
using var stream = File.OpenRead(args[0]);
var sha = Convert.ToHexStringLower(SHA256.HashData(stream));
if (sha != original) throw new InvalidDataException("Unexpected game assembly");
stream.Position = 0;
using var module = ModuleDefinition.ReadModule(stream);

const string ns = "MegaCrit.Sts2.Core.";
var loaders = new HashSet<(string Type, string Method)>
{
    (ns + "Helpers.SceneHelper", "GetScenePath"),
    (ns + "Helpers.SceneHelper", "Instantiate"),
    (ns + "Helpers.SceneHelper", "Load"),
    ("Godot.PackedScene", "Instantiate"),
    ("Godot.ResourceLoader", "Load"),
};
var sceneCallers = new List<string>();
foreach (var type in module.GetTypes())
{
    foreach (var field in type.Fields)
    {
        if (field.HasConstant && field.Constant is string path && IsExact(path))
            sceneCallers.Add(Row("scene_constant", field, "-", path));
    }
    foreach (var method in type.Methods.Where(method => method.HasBody))
    {
        foreach (var instruction in method.Body.Instructions)
        {
            var site = $"IL_{instruction.Offset:x4}";
            if (instruction.OpCode.Code == Code.Ldstr && instruction.Operand is string path)
            {
                if (IsExact(path))
                    sceneCallers.Add(Row("scene_literal", method, site, path));
                else if (path.StartsWith("res://scenes/", StringComparison.Ordinal))
                    sceneCallers.Add(Row("scene_fragment", method, site, path));
                continue;
            }
            if (instruction.OpCode.Code is not (Code.Call or Code.Callvirt) ||
                instruction.Operand is not MethodReference reference)
                continue;
            var called = reference is GenericInstanceMethod generic ? generic.ElementMethod : reference;
            if (called.Name is "GetScene" && called.DeclaringType.Namespace == ns + "Assets"
                || loaders.Contains((called.DeclaringType.FullName, called.Name)))
            {
                sceneCallers.Add(Row("loader_call", method, site, reference.FullName));
                if (called.DeclaringType.FullName == ns + "Helpers.SceneHelper" &&
                    called.Name is "GetScenePath" or "Instantiate" &&
                    instruction.Previous is { OpCode.Code: Code.Ldstr, Operand: string inner })
                    sceneCallers.Add(Row("scene_helper_literal", method, site, "scenes/" + inner.TrimStart('/') + ".tscn"));
            }
        }
    }
}
Console.WriteLine($"# sha256={sha} mvid={module.Mvid}");
Console.WriteLine("kind\ttoken\toffset\tmember\treference_json");
foreach (var entry in sceneCallers.Order(StringComparer.Ordinal)) Console.WriteLine(entry);

static string Row(string kind, IMemberDefinition member, string offset, string reference) =>
    $"{kind}\t{member.MetadataToken.ToUInt32():x8}\t{offset}\t{member.FullName}\t{JsonSerializer.Serialize(reference)}";

static bool IsExact(string path) =>
    (path.StartsWith("res://", StringComparison.Ordinal) || path.StartsWith("scenes/", StringComparison.Ordinal))
    && path.EndsWith(".tscn", StringComparison.Ordinal);
