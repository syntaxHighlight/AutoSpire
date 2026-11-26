using System.Security.Cryptography;
using Mono.Cecil;

const string core = "MegaCrit.Sts2.Core.";
const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
if (args is not [_, "sites" or "helpers"])
    throw new ArgumentException("Expected fixed original sts2.dll and sites or helpers");
using var source = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(source)) != original)
    throw new InvalidDataException("Unexpected game assembly SHA-256");
source.Position = 0;
using var module = ModuleDefinition.ReadModule(source);

bool Match(MethodReference target) => args[1] == "sites"
    ? target.DeclaringType.FullName == core + "Commands.CardCmd" && target.Name == "PreviewCardPileAdd"
    : target.DeclaringType.FullName switch
    {
        core + "Commands.CardPileCmd" => target.Name is "AddToCombatAndPreview" or "AddCurseToDeck" or "AddCursesToDeck",
        core + "Models.EventModel" => target.Name == "SelectCardsToAddToDeckFromGrid",
        core + "Models.Events.Bugslayer" => target.Name == "AddAndPreview",
        _ => false,
    };

static TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}
static string Short(string name) => name.Replace(core, "", StringComparison.Ordinal)
    .Replace("System.Collections.Generic.", "scg.", StringComparison.Ordinal);

Console.WriteLine($"# sha256={original} mvid={module.Mvid}");
Console.WriteLine("owner\tcaller\ttoken\toffset\topcode\toverload\tprior_instruction");
foreach (var method in module.GetTypes().SelectMany(type => type.Methods).Where(method => method.HasBody)
             .OrderBy(method => method.FullName, StringComparer.Ordinal))
foreach (var il in method.Body.Instructions)
{
    // Include any MethodReference opcode so call variants or method-value uses
    // would be visible separately from the direct-call census.
    if (il.Operand is not MethodReference target || !Match(target)) continue;
    var before = il.Previous;
    var previous = before == null ? "-" : before.OpCode.Name + (before.Operand == null ? "" : " " + before.Operand);
    Console.WriteLine($"{Short(Outer(method.DeclaringType).FullName)}\t{Short(method.FullName)}\t{method.MetadataToken.ToUInt32():x8}"
        + $"\t{il.Offset:x4}\t{il.OpCode.Name}\t{Short(target.FullName)}\t{Short(previous)}");
}
