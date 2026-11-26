using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length == 0 || (args.Length > 1 && (args[1] != "--il" || args.Length < 3)))
    throw new ArgumentException("Expected sts2.dll.original or sts2.dll.original --il <caller token> ...");

const string TestModeName = "MegaCrit.Sts2.Core.TestSupport.TestMode";
const string OriginalSha = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
using var file = File.OpenRead(args[0]);
var sha = Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant();
if (sha != OriginalSha) throw new InvalidDataException("Input does not match the fixed original game DLL.");
file.Position = 0;
using var module = ModuleDefinition.ReadModule(file);
var types = module.GetTypes().ToArray();
var definition = types.Single(type => type.FullName == TestModeName);
var methods = types.SelectMany(type => type.Methods).Where(method => method.HasBody).ToArray();
string Token(IMetadataTokenProvider member) => member.MetadataToken.ToUInt32().ToString("x8");
bool IsTestMode(TypeReference? type) => type?.GetElementType().FullName == TestModeName;
string At(Instruction instruction) => $"IL_{instruction.Offset:x4}";

// Group only identical observed control flow. The public significance of a
// skipped constructor, VFX or callback is a separate review.
string EntryGuard(MethodDefinition caller, Instruction instruction, string access)
{
    if (access != "mode-read" || instruction.Offset != 0 || instruction.OpCode.Code != Code.Call
        || instruction.Operand is not MethodReference getter || instruction.Next is not { } branch
        || branch.Operand is not Instruction normal || branch.Next is not { } test)
        return "-";
    var branchToNormal = getter.Name == "get_IsOn"
        ? branch.OpCode.Code is Code.Brfalse or Code.Brfalse_S
        : branch.OpCode.Code is Code.Brtrue or Code.Brtrue_S;
    if (!branchToNormal) return "-";
    if (test.OpCode.Code == Code.Ret && test.Next == normal && caller.ReturnType.MetadataType == MetadataType.Void)
        return "test-returns-void-at-entry";
    if (test.Next is not { } ret || ret.OpCode.Code != Code.Ret || ret.Next != normal)
        return "-";
    return test.OpCode.Code switch
    {
        Code.Ldnull => "test-returns-null-at-entry",
        Code.Ldc_I4_0 when caller.ReturnType.MetadataType == MetadataType.Boolean => "test-returns-false-at-entry",
        Code.Ldc_I4_1 when caller.ReturnType.MetadataType == MetadataType.Boolean => "test-returns-true-at-entry",
        _ => "-",
    };
}

if (args.Length > 1)
{
    var tokens = args.Skip(2).Select(value => Convert.ToUInt32(value, 16));
    var byToken = methods.ToDictionary(method => method.MetadataToken.ToUInt32());
    foreach (var token in tokens.Distinct())
    {
        var method = byToken.GetValueOrDefault(token) ?? throw new ArgumentException($"No method body for {token:x8}");
        Console.WriteLine($"{Token(method)} {method.FullName}");
        foreach (var instruction in method.Body.Instructions)
        {
            string? operand = instruction.Operand switch
            {
                Instruction branch => At(branch),
                Instruction[] branches => string.Join(", ", branches.Select(At)),
                MethodReference member => member.FullName,
                FieldReference field => field.FullName,
                string text => System.Text.Json.JsonSerializer.Serialize(text),
                _ => instruction.Operand?.ToString(),
            };
            Console.WriteLine($"  {At(instruction)} {instruction.OpCode} {operand}".TrimEnd());
        }
    }
    return;
}

Console.WriteLine($"# sha256={sha} mvid={module.Mvid}");
Console.WriteLine("kind\taccess\tmember\tmethod\ttoken\toffset\topcode\tentry_guard");
IEnumerable<IMemberDefinition> declarations = definition.Fields.Cast<IMemberDefinition>()
    .Concat(definition.Properties).Concat(definition.Methods);
foreach (var member in declarations.OrderBy(member => member.FullName, StringComparer.Ordinal))
    Console.WriteLine($"declaration\t{member.GetType().Name}\t{member.FullName}\t-\t{Token(member)}\t-\t-\t-");

var rows = new List<string>();
foreach (var caller in methods)
{
    foreach (var instruction in caller.Body.Instructions)
    {
        var access = instruction.Operand switch
        {
            MethodReference member when IsTestMode(member.DeclaringType) => member.Name switch
            {
                "get_IsOn" or "get_IsOff" => "mode-read",
                "set_IsOn" or "TurnOnInternal" => "mode-write-entry",
                "AssertOn" or "AssertOff" => "assert-entry",
                "IsTestRunFromCmdline" => "command-line-detector",
                _ => "other-method-reference",
            },
            FieldReference field when IsTestMode(field.DeclaringType) => instruction.OpCode.Code switch
            {
                Code.Ldfld or Code.Ldsfld => "field-read",
                Code.Stfld or Code.Stsfld => "field-write",
                Code.Ldflda or Code.Ldsflda => "field-address",
                _ => "field-reference",
            },
            TypeReference type when IsTestMode(type) => "type-reference",
            string literal when literal == TestModeName || literal == definition.Name => "matching-name",
            MethodReference member when member is
            {
                DeclaringType.FullName: "MegaCrit.Sts2.Core.Helpers.NonInteractiveMode",
                Name: "get_IsActive",
            } => "forwarded-mode-read",
            _ => null,
        };
        if (access != null)
        {
            var kind = access == "forwarded-mode-read" ? "derived" : "site";
            rows.Add($"{kind}\t{access}\t{instruction.Operand}\t{caller.FullName}\t{Token(caller)}\t{At(instruction)}\t{instruction.OpCode}\t{EntryGuard(caller, instruction, access)}");
        }
    }
}
foreach (var row in rows.Order(StringComparer.Ordinal))
    Console.WriteLine(row);
