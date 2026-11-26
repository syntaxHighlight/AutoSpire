using System.Security.Cryptography;
using Mono.Cecil;

const string sha = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string models = "MegaCrit.Sts2.Core.Models.";
const string variables = "MegaCrit.Sts2.Core.Localization.DynamicVars.";
if (args.Length != 1) throw new ArgumentException("Expected the original sts2.dll");
using var source = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(source)) != sha)
    throw new InvalidDataException("Unexpected source assembly identity");
source.Position = 0;
using var module = ModuleDefinition.ReadModule(source);
var types = module.GetTypes().ToDictionary(type => type.FullName);
var rows = new List<string>();
foreach (var type in types.Values)
{
    var owner = type;
    while (owner.DeclaringType != null) owner = owner.DeclaringType;
    var family = Family(owner);
    foreach (var method in type.Methods.Where(method => method.HasBody))
    foreach (var site in method.Body.Instructions)
    {
        if (site.Operand is not MethodReference target) continue;
        var targetType = target.DeclaringType.GetElementType().FullName;
        var dynamicVar = targetType.StartsWith(variables, StringComparison.Ordinal);
        var kind = targetType == models + "RelicModel" && target.Name is "get_StackCount" or "set_StackCount" or "IncrementStackCount"
            ? "stack"
            : family == null && target.Name == "get_DynamicVars" &&
                (targetType == models + "RelicModel" || targetType == models + "PotionModel")
                ? "external_context"
            : family != null && method.Name == "get_CanonicalVars" && dynamicVar && target.Name == ".ctor"
                ? "declaration"
                : family != null && dynamicVar && (target.Name.StartsWith("set_", StringComparison.Ordinal)
                    || target.Name is "UpgradeValue" or "ResetToBase" or "FinalizeUpgrade") ? "write" : null;
        if (kind != null)
            rows.Add(string.Join('\t', kind, family ?? "-", owner.FullName, method.FullName,
                $"{method.MetadataToken.ToUInt32():x8}", $"IL_{site.Offset:x4}", target.FullName));
    }
}
Console.WriteLine($"# sha256={sha} mvid={module.Mvid}");
Console.WriteLine("kind\tfamily\towner\tcaller\ttoken\toffset\tmember");
foreach (var row in rows.OrderBy(row => row, StringComparer.Ordinal)) Console.WriteLine(row);

string? Family(TypeDefinition type)
{
    for (var cursor = type; ; cursor = types[cursor.BaseType.FullName])
    {
        if (cursor.FullName == models + "RelicModel") return "relic";
        if (cursor.FullName == models + "PotionModel") return "potion";
        if (cursor.BaseType == null || !types.ContainsKey(cursor.BaseType.FullName)) return null;
    }
}
