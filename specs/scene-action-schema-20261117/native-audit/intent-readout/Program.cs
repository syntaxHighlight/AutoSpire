using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 1 && (args.Length != 2 || args[1] is not ("--attack-reuse" or "--hover")))
    throw new ArgumentException("Expected the original game assembly path and optional --attack-reuse or --hover");
using var assembly = ModuleDefinition.ReadModule(args[0]);
using var file = File.OpenRead(args[0]);
const string intentNamespace = "MegaCrit.Sts2.Core.MonsterMoves.Intents";
var types = assembly.GetTypes().ToArray();
if (args.Length == 2)
{
    var sha = Convert.ToHexStringLower(SHA256.HashData(file));
    if (args[1] == "--hover") PrintHover(types, sha);
    else PrintAttackReuse(types, sha);
    return;
}
var intentTypes = types.Where(type => type.Namespace == intentNamespace && type.IsClass && !type.IsAbstract && !type.IsValueType)
    .Select(type => type.FullName).ToHashSet(StringComparer.Ordinal);
var relevant = new HashSet<(string, string)>
{
    ("MoveState", "get_Intents"), ("MonsterModel", "get_IntendsToAttack"), ("MonsterModel", "set_NextMove"),
    ("NCreature", "UpdateIntent"), ("NCreature", "RefreshIntents"), ("NCreature", "PerformIntent"),
    ("NCreature", "RevealIntents"), ("NCreature", "AnimHideIntent"), ("NCombatUi", "get_IsDebugHidingIntent"),
    ("NCombatUi", "set_IsDebugHidingIntent"), ("Creature", "get_HoverTips"), ("NIntent", "UpdateIntent"),
    ("NIntent", "UpdateVisuals"), ("NIntent", "OnHovered"), ("NIntent", "SetFrozen"), ("NIntent", "PlayPerform"),
    ("AbstractIntent", "GetHoverTip"), ("AbstractIntent", "get_HasIntentTip"), ("AbstractIntent", "get_IntentType"),
    ("AttackIntent", "GetSingleDamage"), ("AttackIntent", "GetTotalDamage"),
};

var rows = new List<string>();
foreach (var type in types)
{
    if (intentTypes.Contains(type.FullName))
        rows.Add($"class\t{type.FullName}\t{type.MetadataToken.ToUInt32():x8}\t-\t{type.BaseType.FullName}\t-");
    if (type.Name.Contains("RunicDome", StringComparison.OrdinalIgnoreCase)
        || type.Name.Equals("BattleIntent", StringComparison.OrdinalIgnoreCase))
        rows.Add($"named-type\t{type.FullName}\t{type.MetadataToken.ToUInt32():x8}\t-\t-\t-");

    foreach (var caller in type.Methods.Where(method => method.HasBody))
    foreach (var instruction in caller.Body.Instructions)
    {
        if (instruction.Operand is not MethodReference called) continue;
        var allocation = instruction.OpCode == OpCodes.Newobj && intentTypes.Contains(called.DeclaringType.FullName);
        var monsterSource = called is GenericInstanceMethod generic && generic.GenericArguments.Any(argument => argument.Name is
            "ShrinkerBeetle" or "SoulNexus" or "GasBomb" or "LivingFog" or "WaterfallGiant" or "Architect"
            or "BigDummy" or "DeprecatedMonster" or "OneHpMonster" or "TenHpMonster"
            or "MockArtifactMonster" or "MockIntangibleMonster" or "MockPlatingMonster" or "MockReattachMonster");
        if (!allocation && !monsterSource && !relevant.Contains((called.DeclaringType.Name, called.Name))) continue;
        var detail = allocation && called.DeclaringType.Name == "DebuffIntent"
            ? instruction.Previous.OpCode.Code switch
            {
                Code.Ldc_I4_0 => "strong=false",
                Code.Ldc_I4_1 => "strong=true",
                _ => "strong=inspect-argument",
            }
            : "-";
        var kind = allocation ? "construct" : monsterSource ? "monster-source" : instruction.OpCode.Name;
        rows.Add($"{kind}\t{caller.FullName}\t{caller.MetadataToken.ToUInt32():x8}\tIL_{instruction.Offset:x4}\t{called.FullName}\t{detail}");
    }
}

Console.WriteLine($"assembly_sha256\t{Convert.ToHexStringLower(SHA256.HashData(file))}");
Console.WriteLine("kind\tsource\ttoken\toffset\ttarget\tdetail");
foreach (var row in rows.Order(StringComparer.Ordinal)) Console.WriteLine(row);

static void PrintHover(TypeDefinition[] types, string sha)
{
    const string ns = "MegaCrit.Sts2.Core.MonsterMoves.Intents";
    if (sha != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
        throw new InvalidDataException("Intent hover evidence requires the fixed original assembly");
    var hoverMethods = new HashSet<string>(StringComparer.Ordinal)
    {
        "get_HasIntentTip", "get_IntentPrefix", "get_IntentTitle", "GetIntentDescription", "GetHoverTip", "GetStaticHoverTip",
    };
    var rows = new List<string>();
    foreach (var type in types)
    foreach (var method in type.Methods.Where(method => method.HasBody))
    {
        if (type.Namespace == ns && hoverMethods.Contains(method.Name))
        {
            var operations = string.Join(' ', method.Body.Instructions
                .Where(instruction => instruction.Operand is string or MethodReference ||
                    instruction.OpCode.Code is Code.Ldc_I4_0 or Code.Ldc_I4_1)
                .Select(instruction => instruction.Operand is MethodReference called
                    ? called.DeclaringType.Name + "::" + called.Name
                    : instruction.Operand is string constant ? $"\"{constant}\"" : instruction.OpCode.Name));
            rows.Add($"body\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}\t-\t{operations}");
        }
        foreach (var site in method.Body.Instructions)
        {
            if (site.Operand is not MethodReference reference || reference.DeclaringType.Namespace != ns ||
                reference.Name is not ("GetHoverTip" or "GetStaticHoverTip")) continue;
            rows.Add($"caller\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}\tIL_{site.Offset:x4}\t{reference.FullName}");
        }
    }
    Console.WriteLine($"assembly_sha256\t{sha}");
    Console.WriteLine("kind\tmethod\ttoken\toffset\toperands");
    foreach (var row in rows.Order(StringComparer.Ordinal)) Console.WriteLine(row);
}

static void PrintAttackReuse(TypeDefinition[] types, string sha)
{
    const string intent = "MegaCrit.Sts2.Core.MonsterMoves.Intents.";
    const string model = "MegaCrit.Sts2.Core.Models.AbstractModel";
    if (sha != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
        throw new InvalidDataException("Attack reuse evidence requires the fixed original assembly");
    var byName = types.ToDictionary(type => type.FullName);
    var rows = new List<string>();
    foreach (var type in types)
    foreach (var method in type.Methods.Where(method => method.HasBody))
    {
        if (type.Namespace == intent.TrimEnd('.') &&
            method.Name is "GetTotalDamage" or "GetSingleDamage" or "GetIntentDescription" or "get_Repeats")
        {
            Add("intent-method", method, "-", string.Join(" ", method.Body.Instructions.Select(Part)));
        }
        if (type.FullName != model && DerivesFromModel(type) && method.IsVirtual &&
            method.Name is "ModifyDamageAdditive" or "ModifyDamageMultiplicative" or "ModifyDamageCap")
            Add("damage-override", method, "-", "-");
        foreach (var site in method.Body.Instructions)
        {
            if (site.OpCode != OpCodes.Newobj || site.Operand is not MethodReference constructor) continue;
            var owner = constructor.DeclaringType.FullName;
            if (owner != intent + "MultiAttackIntent" &&
                (!(owner == intent + "SingleAttackIntent" || owner == intent + "DeathBlowIntent") ||
                    !constructor.Parameters.Any(parameter => parameter.ParameterType.Name == "Func`1"))) continue;
            var inputs = method.Body.Instructions.TakeWhile(instruction => instruction != site).TakeLast(4);
            Add(owner == intent + "MultiAttackIntent" ? "multi-constructor" : "dynamic-damage-constructor",
                method, $"IL_{site.Offset:x4}", string.Join(" ", inputs.Select(Part)));
        }
    }
    Console.WriteLine($"assembly_sha256	{sha}");
    Console.WriteLine("kind	method	token	offset	operands");
    foreach (var row in rows.Order(StringComparer.Ordinal)) Console.WriteLine(row);

    bool DerivesFromModel(TypeDefinition source)
    {
        for (var current = source; current.BaseType != null && byName.TryGetValue(
             current.BaseType.GetElementType().FullName, out var parent); current = parent)
            if (parent.FullName == model) return true;
        return false;
    }

    void Add(string kind, MethodDefinition owner, string offset, string operands) =>
        rows.Add($"{kind}\t{owner.FullName}\t{owner.MetadataToken.ToUInt32():x8}\t{offset}\t{operands}");

    static string Part(Instruction site) => site.Operand switch
    {
        MethodReference method => $"{site.OpCode.Name}:{method.DeclaringType.Name}.{method.Name}",
        null => site.OpCode.Name,
        _ => $"{site.OpCode.Name}:{site.Operand}",
    };
}
