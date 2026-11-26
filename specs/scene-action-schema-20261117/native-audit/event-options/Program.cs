using Mono.Cecil;

if (args.Length != 2 || args[1] is not ("--warnings" or "--construction"))
    throw new ArgumentException("Usage: EventOptions <original sts2.dll> --warnings|--construction");

const string optionType = "MegaCrit.Sts2.Core.Events.EventOption";
const string modelType = "MegaCrit.Sts2.Core.Models.EventModel";
using var assembly = ModuleDefinition.ReadModule(args[0]);
var sites = new List<(string Owner, string Caller, int Offset, string Member, string Callback)>();
bool IsEventModel(TypeReference? candidate)
{
    for (var type = candidate; type != null; type = assembly.GetType(type.FullName)?.BaseType)
        if (type.FullName == modelType) return true;
    return false;
}

foreach (var type in assembly.GetTypes())
{
    var owner = type;
    while (owner.DeclaringType != null) owner = owner.DeclaringType;
    foreach (var method in type.Methods.Where(candidate => candidate.HasBody))
    foreach (var instruction in method.Body.Instructions)
    {
        if (instruction.Operand is not MethodReference called) continue;
        string? member = called.DeclaringType.FullName switch
        {
            optionType when called.Name is ".ctor" or "FromRelic" or "WithRelic" or "ThatDoesDamage" or
                "ThatDecreasesMaxHp" or "ThatWillKillPlayerIf" or "set_HoverTips" or "WithOverridenHistoryName" => called.Name,
            _ when called.Name is ("RelicOption" or "SetEventState") && IsEventModel(called.DeclaringType) => called.Name,
            _ => null
        };
        if (member == null) continue;
        if (member == ".ctor")
        {
            var types = called.Parameters.Select(parameter => parameter.ParameterType.Name).ToArray();
            member = types switch
            {
                ["EventOption"] => "copy",
                ["EventModel", "Func`1", "LocString", "LocString", ..] => "explicit_face",
                ["EventModel", "Func`1", "String", "Boolean", ..] => "key_flags",
                ["EventModel", "Func`1", "String", ..] => "key",
                _ => throw new InvalidOperationException($"Unhandled {called.FullName}")
            };
        }
        var callback = "-";
        if (member == "ThatWillKillPlayerIf" && owner.FullName != optionType)
        {
            var index = method.Body.Instructions.IndexOf(instruction);
            callback = method.Body.Instructions.Take(index).Reverse()
                .First(operand => operand.OpCode.Code == Mono.Cecil.Cil.Code.Ldftn).Operand.ToString()!;
        }
        sites.Add((owner.Name, $"{type.Name}::{method.Name}", instruction.Offset, member, callback));
    }
}

if (args[1] == "--warnings")
{
    Console.WriteLine("owner\tcaller\til\tmember\tcallback");
    foreach (var site in sites.Where(s => s.Member.StartsWith("That", StringComparison.Ordinal))
        .OrderBy(s => s.Owner, StringComparer.Ordinal).ThenBy(s => s.Caller, StringComparer.Ordinal).ThenBy(s => s.Offset))
        Console.WriteLine($"{site.Owner}\t{site.Caller}\t{site.Offset:x4}\t{site.Member}\t{site.Callback}");
}
else
{
    var kinds = new[] { "key", "key_flags", "explicit_face", "copy", "RelicOption", "FromRelic",
        "WithRelic", "SetEventState", "set_HoverTips", "WithOverridenHistoryName" };
    Console.WriteLine("owner\t" + string.Join('\t', kinds));
    foreach (var owner in sites.Where(s => kinds.Contains(s.Member)).GroupBy(s => s.Owner)
        .OrderBy(group => group.Key, StringComparer.Ordinal))
        Console.WriteLine(owner.Key + "\t" + string.Join('\t', kinds.Select(kind => owner.Count(s => s.Member == kind))));
}
