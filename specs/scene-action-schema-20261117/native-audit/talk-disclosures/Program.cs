using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 1)
    throw new ArgumentException("Expected the original sts2.dll");
using (var source = File.OpenRead(args[0]))
{
    if (Convert.ToHexStringLower(SHA256.HashData(source))
        != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
        throw new InvalidDataException("Expected original Steam build 24724944");
}

using var module = ModuleDefinition.ReadModule(args[0]);
const string talk = "MegaCrit.Sts2.Core.Commands.TalkCmd";

Console.WriteLine("record\towner\tcaller\toffset\topcode\tnext_opcode\tmember");
foreach (var method in module.GetType(talk).Methods.Where(method => method.Name == "Play"))
    Console.WriteLine(string.Join('\t', "overload", talk, "-", "-", "-", "-", method.FullName));

var rows = new List<(TypeDefinition Owner, MethodDefinition Method, Instruction Site, MethodReference Callee)>();
foreach (var type in module.GetTypes())
foreach (var method in type.Methods.Where(method => method.HasBody))
foreach (var site in method.Body.Instructions)
{
    if (site.Operand is MethodReference { Name: "Play" } callee && callee.DeclaringType.FullName == talk)
        rows.Add((Outer(type), method, site, callee));
}
foreach (var row in rows.OrderBy(row => row.Owner.FullName, StringComparer.Ordinal)
    .ThenBy(row => row.Method.FullName, StringComparer.Ordinal).ThenBy(row => row.Site.Offset))
{
    var next = row.Site.Next;
    while (next?.OpCode.Code == Code.Nop) next = next.Next;
    Console.WriteLine(string.Join('\t', "site", row.Owner.FullName, row.Method.FullName,
        $"IL_{row.Site.Offset:x4}", row.Site.OpCode.Name, next?.OpCode.Name ?? "-", row.Callee.FullName));
}

static TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}
