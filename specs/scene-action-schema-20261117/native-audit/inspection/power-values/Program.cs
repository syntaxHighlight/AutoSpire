using System.Security.Cryptography;
using Mono.Cecil;

const string sha = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string powerModel = "MegaCrit.Sts2.Core.Models.PowerModel";
const string dynamicVars = "MegaCrit.Sts2.Core.Localization.DynamicVars.";
if (args.Length != 1) throw new ArgumentException("Expected the fixed original sts2.dll");
using var source = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(source)) != sha)
    throw new InvalidDataException("Unexpected source assembly identity");
source.Position = 0;
using var module = ModuleDefinition.ReadModule(source);
var types = module.GetTypes().ToDictionary(type => type.FullName);
var powers = types.Values.Where(IsPower).Select(type => type.FullName).ToHashSet();
var rows = new List<string>();
foreach (var type in types.Values)
foreach (var method in type.Methods.Where(method => method.HasBody))
{
    var root = type;
    while (root.DeclaringType != null) root = root.DeclaringType;
    var insidePower = powers.Contains(root.FullName);
    if (insidePower && method.Name is "get_Description" or "get_SmartDescriptionLocKey" or "get_RemoteDescriptionLocKey"
        or "get_ExtraHoverTips" or "get_DisplayAmount" or "get_StackType" or "get_IsVisibleInternal")
        Add("tooltip-getter", root, method, "-", method.FullName);
    var references = method.Body.Instructions.Where(site => site.Operand is MethodReference).ToArray();
    var accesses = references.Where(site => site.Operand is MethodReference target
        && target.Name == "get_DynamicVars" && powers.Contains(target.DeclaringType.GetElementType().FullName)).ToArray();
    foreach (var site in accesses)
        Add(insidePower ? "power-var-access" : "external-power-var-access", root, method,
            $"IL_{site.Offset:x4}", ((MethodReference)site.Operand).FullName);
    foreach (var site in references)
    {
        var target = (MethodReference)site.Operand;
        var family = target.DeclaringType.GetElementType().FullName;
        if (!family.StartsWith(dynamicVars, StringComparison.Ordinal)) continue;
        var kind = insidePower && method.Name == "get_CanonicalVars" && target.Name == ".ctor" ? "declaration"
            : (insidePower || accesses.Length != 0) && (target.Name.StartsWith("set_", StringComparison.Ordinal)
                    || target.Name is "ResetToBase" or "UpgradeValueBy" or "FinalizeUpgrade")
                ? insidePower ? "value-write" : "external-value-write-candidate"
                : null;
        if (kind != null) Add(kind, root, method, $"IL_{site.Offset:x4}", target.FullName);
    }
}
Console.WriteLine($"# sha256={sha} mvid={module.Mvid}");
Console.WriteLine("kind	owner	caller	token	offset	member");
foreach (var row in rows.OrderBy(row => row, StringComparer.Ordinal)) Console.WriteLine(row);

bool IsPower(TypeDefinition type)
{
    for (var current = type; ; current = types[current.BaseType.FullName])
    {
        if (current.FullName == powerModel) return true;
        if (current.BaseType == null || !types.ContainsKey(current.BaseType.FullName)) return false;
    }
}

void Add(string kind, TypeDefinition root, MethodDefinition method, string offset, string member) =>
    rows.Add(string.Join('\t', kind, root.FullName, method.FullName,
        $"{method.MetadataToken.ToUInt32():x8}", offset, member));
