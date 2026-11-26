using System.Security.Cryptography;
using Mono.Cecil;

const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string screen = "MegaCrit.Sts2.Core.Nodes.Screens.NSimpleCardsViewScreen";
using var stream = File.OpenRead(args.Single());
if (Convert.ToHexStringLower(SHA256.HashData(stream)) != original)
    throw new InvalidDataException("Expected Steam build 24724944 sts2.dll");
stream.Position = 0;
using var module = ModuleDefinition.ReadModule(stream);
bool IsShowScreen(MethodReference method) =>
    method.DeclaringType.FullName == screen && method.Name == "ShowScreen";

Console.WriteLine("kind\tmethod_token\tmethod\toffset\topcode\ttarget");
foreach (var target in module.GetType(screen).Methods.Where(IsShowScreen))
    Console.WriteLine($"definition\t{target.MetadataToken.ToUInt32():x8}\t{target.FullName}\t-\t-\t-");
foreach (var type in module.GetTypes())
foreach (var method in type.Methods.Where(method => method.HasBody))
foreach (var instruction in method.Body.Instructions)
{
    if (instruction.Operand is MethodReference target && IsShowScreen(target))
        Console.WriteLine($"reference\t{method.MetadataToken.ToUInt32():x8}\t{method.FullName}\tIL_{instruction.Offset:x4}\t{instruction.OpCode.Name}\t{target.FullName}");
}
