using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string native = "MegaCrit.Sts2.Core.";
const string modelDb = native + "Models.ModelDb";
const string helper = native + "Helpers.ReflectionHelper";
const string reader = native + "Multiplayer.Serialization.PacketReader";
using var file = File.OpenRead(args[0]);
if (Convert.ToHexString(SHA256.HashData(file)) != "9CB4F1AD8C9F284AA8FEC3122FFD6D780BBF543D875C817ABDD12FF63FBF12B4")
    throw new InvalidDataException("Unexpected game build");
file.Position = 0;
using var module = ModuleDefinition.ReadModule(file);
Console.WriteLine($"MVID {module.Mvid}");

var names = new HashSet<string> { "Inject", "Contains", "Remove", "DebugOrb", "GetSubtypesFromAssembly" };
var inbound = new List<string>();
var constructors = new List<string>();
var lookups = new Dictionary<string, int>();
var decodeSites = 0;
foreach (var type in module.GetTypes())
{
    if (type.FullName is modelDb or helper)
    {
        Console.WriteLine($"owner {type.FullName} abstract={type.IsAbstract} sealed={type.IsSealed} base={type.BaseType} interfaces={type.Interfaces.Count}");
        foreach (var item in type.CustomAttributes.Concat(type.Methods.Where(m => names.Contains(m.Name)).SelectMany(m => m.CustomAttributes)))
            Console.WriteLine($"  attribute {item.AttributeType.FullName}");
    }
    foreach (var method in type.Methods.Where(m => m.HasBody))
    {
        var caller = type.FullName.Replace(native, "") + "::" + method.Name;
        foreach (var op in method.Body.Instructions)
        {
            var site = $"{caller}@{op.Offset:x4}";
            if (op.OpCode.Code == Code.Calli) Console.WriteLine("calli " + site);
            if (op.Operand is string s && (names.Contains(s) || s == modelDb || s == helper || s is "ModelDb" or "ReflectionHelper"))
                Console.WriteLine($"literal {site} {s}");
            if (op.Operand is TypeReference t && (t.FullName is modelDb or helper or reader))
                Console.WriteLine($"type-operand {site} {op.OpCode} {t.FullName}");
            if (op.Operand is not MethodReference m) continue;
            var owner = m.DeclaringType.FullName;
            if ((owner == modelDb && (m.Name is "Inject" or "Contains" or "Remove" or "DebugOrb"))
                || (owner == helper && m.Name == "GetSubtypesFromAssembly"))
                inbound.Add($"{site} {op.OpCode} {m.FullName}");
            if (owner == reader && m.Name == ".ctor") constructors.Add($"{site} {op.OpCode} {m.FullName}");
            if (owner == native + "Multiplayer.Serialization.PacketReaderExtensions" && m.Name == "ReadModelIdAssumingType") decodeSites++;
            if ((owner == "System.Type" && (m.Name is "GetMethod" or "GetMethods" or "GetMember" or "GetMembers" or "InvokeMember"))
                || (owner is "System.Reflection.MethodBase" or "System.Reflection.MethodInfo" && (m.Name is "Invoke" or "CreateDelegate"))
                || (owner == "System.Delegate" && (m.Name is "DynamicInvoke" or "CreateDelegate"))
                || (owner == "System.Runtime.CompilerServices.RuntimeHelpers" && m.Name == "PrepareMethod")
                || owner.StartsWith("Microsoft.CSharp.RuntimeBinder.")
                || (owner == "System.Linq.Expressions.Expression" && m.Name == "Call"))
            {
                var key = $"{caller} -> {owner}::{m.Name}";
                lookups[key] = lookups.GetValueOrDefault(key) + 1;
            }
        }
    }
}
foreach (var row in inbound) Console.WriteLine("incoming " + row);
foreach (var row in constructors) Console.WriteLine("reader " + row);
foreach (var (key, count) in lookups.OrderBy(k => k.Key)) Console.WriteLine($"dispatch {count} {key}");
Console.WriteLine($"read-model-id-scalar sites={decodeSites}");
if (args.Length == 2)
{
    var count = 0;
    foreach (var path in Directory.EnumerateFiles(args[1], "*.dll", SearchOption.TopDirectoryOnly))
    {
        using var dependency = ModuleDefinition.ReadModule(path);
        if (dependency.Mvid == module.Mvid) continue;
        count++;
        if (dependency.AssemblyReferences.Any(a => a.Name == module.Assembly.Name.Name))
            Console.WriteLine($"reverse-assembly-reference {dependency.Assembly.Name.Name}");
    }
    Console.WriteLine($"other-shipped-managed-modules {count}");
}
