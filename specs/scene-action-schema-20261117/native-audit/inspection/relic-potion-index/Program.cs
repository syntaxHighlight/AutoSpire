using System.Security.Cryptography;
using Mono.Cecil;

const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string modelPrefix = "MegaCrit.Sts2.Core.Models.";
if (args.Length != 1) throw new ArgumentException("Expected the fixed original sts2.dll");
using var source = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(source)) != original)
    throw new InvalidDataException("Unexpected source assembly SHA-256");
source.Position = 0;
using var module = ModuleDefinition.ReadModule(source);
var types = module.GetTypes().ToDictionary(type => type.FullName);
string? Family(TypeDefinition type)
{
    for (var cursor = type; cursor.BaseType != null && types.TryGetValue(cursor.BaseType.FullName, out var parent); cursor = parent)
    {
        if (parent.FullName == modelPrefix + "RelicModel") return "relic";
        if (parent.FullName == modelPrefix + "PotionModel") return "potion";
    }
    return null;
}

string Name(TypeReference type) => type.FullName.StartsWith(modelPrefix, StringComparison.Ordinal)
    ? type.FullName[modelPrefix.Length..] : type.FullName;

var facets = new[] { "Title", "CanonicalVars", "ExtraHoverTips", "ShowCounter", "DisplayAmount", "IsUsedUp", "IsStackable" };
var rows = types.Values.Where(type => !type.IsAbstract).Select(type => (Type: type, Family: Family(type)))
    .Where(row => row.Family != null).OrderBy(row => row.Family, StringComparer.Ordinal)
    .ThenBy(row => row.Type.FullName, StringComparer.Ordinal);

Console.WriteLine($"# sha256={original} mvid={module.Mvid}");
Console.WriteLine(string.Join('\t', new[] { "family", "model" }.Concat(facets)));
foreach (var (type, family) in rows)
{
    var columns = new List<string> { family!, Name(type) };
    foreach (var facet in facets)
    {
        var method = EffectiveGetter(type, facet);
        columns.Add(method == null ? "-" : $"{Name(method.DeclaringType)}@{method.MetadataToken.ToUInt32():x8}");
    }
    Console.WriteLine(string.Join('\t', columns));
}

MethodDefinition? EffectiveGetter(TypeDefinition type, string facet)
{
    for (var cursor = type; ; cursor = types[cursor.BaseType.FullName])
    {
        var property = cursor.Properties.SingleOrDefault(property => property.Name == facet && property.GetMethod?.IsVirtual == true);
        if (property?.GetMethod is { } getter) return getter;
        if (cursor.FullName is modelPrefix + "RelicModel" or modelPrefix + "PotionModel") return null;
    }
}
