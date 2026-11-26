using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string expectedSha = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string card = "MegaCrit.Sts2.Core.Models.CardModel";
const string target = "MegaCrit.Sts2.Core.Entities.Cards.TargetType";
const string constraint = "MegaCrit.Sts2.Core.Entities.Cards.CardMultiplayerConstraint";
var starterEffects = args is [_, "--starter-effects"];
using var file = File.OpenRead(starterEffects ? args[0] : args.Single());
if (!Convert.ToHexString(SHA256.HashData(file)).Equals(expectedSha, StringComparison.OrdinalIgnoreCase))
    throw new InvalidDataException("Unexpected original game assembly");
file.Position = 0;
using var module = ModuleDefinition.ReadModule(file);
var types = module.GetTypes().ToDictionary(type => type.FullName);
var cardTypes = types.Values.Where(type => DerivesFrom(type, card)).ToArray();
if (starterEffects)
{
    Console.WriteLine("full_type\tmethod_bodies\tbody_sha256");
    var owners = new[] { "Ironclad", "Silent", "Regent", "Necrobinder", "Defect" };
    foreach (var family in new[] { "Defend", "Strike" })
    foreach (var owner in owners.Order(StringComparer.Ordinal))
    {
        var type = types[$"MegaCrit.Sts2.Core.Models.Cards.{family}{owner}"];
        var bodies = type.Methods.Concat(type.NestedTypes.SelectMany(nested => nested.Methods)).ToArray();
        var lines = bodies.SelectMany(method => new[] { method.FullName }
            .Concat(method.Body.Instructions.Select(instruction => instruction.ToString()))
            .Concat(method.Body.ExceptionHandlers.Select(handler =>
                $"{handler.HandlerType} {handler.CatchType} {handler.TryStart} {handler.TryEnd} {handler.HandlerStart} {handler.HandlerEnd}")));
        var text = string.Join("\n", lines).Replace(type.FullName, "CARD_OWNER", StringComparison.Ordinal);
        var digest = SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(text));
        Console.WriteLine($"{type.FullName}\t{bodies.Length}\t{Convert.ToHexString(digest).ToLowerInvariant()}");
    }
    return;
}
var cardNames = cardTypes.Select(type => type.FullName).ToHashSet();
var targetNames = EnumNames(target);
var constraintNames = EnumNames(constraint);
HashSet<string> entries = ["CanPlay", "CanPlayTargeting", "IsValidTarget", "TryManualPlay", "EnqueueManualPlay"];
HashSet<string> slots = ["get_TargetType", "get_IsPlayable", "get_MultiplayerConstraint"];

Console.WriteLine($"source\t{expectedSha}\t{module.Mvid}");
var concreteCards = cardTypes.Where(type => !type.IsAbstract).ToArray();
Console.WriteLine($"card_types\t{cardTypes.Length}\t{concreteCards.Length}\t{concreteCards.Count(type => type.Namespace.EndsWith(".Mocks", StringComparison.Ordinal))}");
foreach (var (value, name) in targetNames.OrderBy(pair => pair.Key))
    Console.WriteLine($"target_type\t{value}\t{name}");
foreach (var type in cardTypes.OrderBy(type => type.FullName, StringComparer.Ordinal))
foreach (var method in type.Methods.Where(method => slots.Contains(method.Name) || entries.Contains(method.Name)))
{
    Console.WriteLine($"declaration\t{method.MetadataToken}\t{method.FullName}\t{method.IsVirtual}");
    if (method.Name == "get_MultiplayerConstraint" && method.HasBody)
    {
        var instructions = method.Body.Instructions;
        string value = instructions.Count == 2 && instructions[^1].OpCode.Code == Code.Ret
            && Literal(instructions[0]) is { } literal && constraintNames.TryGetValue(literal, out string? name)
            ? name : "unresolved";
        Console.WriteLine($"multiplayer_constraint\t{type.FullName}\t{value}");
    }
}

foreach (var type in types.Values.OrderBy(type => type.FullName, StringComparer.Ordinal))
foreach (var method in type.Methods.Where(method => method.HasBody))
foreach (var instruction in method.Body.Instructions)
{
    if (instruction.Operand is FieldReference field && field.DeclaringType.FullName == card
        && field.Name == "<TargetType>k__BackingField" && instruction.OpCode.Code is (Code.Stfld or Code.Ldflda))
        Console.WriteLine($"target_type_write\t{method.FullName}\t{instruction.Offset:x4}\t{instruction.OpCode}");
    if (instruction.OpCode.Code is not (Code.Call or Code.Callvirt)
        || instruction.Operand is not MethodReference callee || !cardNames.Contains(callee.DeclaringType.GetElementType().FullName))
        continue;

    if (entries.Contains(callee.Name))
        Console.WriteLine($"call\t{method.FullName}\t{instruction.Offset:x4}\t{callee.FullName}");
    if (callee.DeclaringType.FullName != card || callee.Name != ".ctor") continue;
    if (callee.Parameters.Count != 5 || callee.Parameters[3].ParameterType.FullName != target
        || callee.Parameters[4].ParameterType.FullName != "System.Boolean")
        throw new InvalidDataException($"Update constructor argument extraction for {callee.FullName}");
    // The final two literal arguments are TargetType and shouldShowInCardLibrary.
    // Report unresolved constructor arguments so they cannot be counted as a known target.
    int? literal = Literal(instruction.Previous) is (0 or 1) ? Literal(instruction.Previous?.Previous) : null;
    string targetName = literal is { } value && targetNames.TryGetValue(value, out string? name) ? name : "unresolved";
    Console.WriteLine($"constructor\t{method.DeclaringType.FullName}\t{method.MetadataToken}\t{instruction.Offset:x4}\t{targetName}");
}

Dictionary<int, string> EnumNames(string name) => types[name].Fields.Where(field => field.HasConstant)
    .ToDictionary(field => (int)field.Constant, field => field.Name);

bool DerivesFrom(TypeDefinition type, string fullName)
{
    for (TypeDefinition? current = type; current != null;)
    {
        if (current.FullName == fullName) return true;
        var parent = current.BaseType?.GetElementType().FullName;
        current = parent == null ? null : types.GetValueOrDefault(parent);
    }
    return false;
}

static int? Literal(Instruction? instruction) => instruction?.OpCode.Code switch
{
    Code.Ldc_I4_M1 => -1,
    Code.Ldc_I4_0 => 0,
    Code.Ldc_I4_1 => 1,
    Code.Ldc_I4_2 => 2,
    Code.Ldc_I4_3 => 3,
    Code.Ldc_I4_4 => 4,
    Code.Ldc_I4_5 => 5,
    Code.Ldc_I4_6 => 6,
    Code.Ldc_I4_7 => 7,
    Code.Ldc_I4_8 => 8,
    Code.Ldc_I4_S => (sbyte)instruction.Operand,
    Code.Ldc_I4 => (int)instruction.Operand,
    _ => null,
};
