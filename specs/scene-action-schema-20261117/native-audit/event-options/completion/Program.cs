using Mono.Cecil;
using Mono.Cecil.Cil;

if (args.Length != 1) throw new ArgumentException("Usage: EventCompletionSites <original sts2.dll>");
const string eventModel = "MegaCrit.Sts2.Core.Models.EventModel";
const string room = "MegaCrit.Sts2.Core.Nodes.Rooms.NEventRoom";
const string layout = "MegaCrit.Sts2.Core.Nodes.Events.NEventLayout";
using var module = ModuleDefinition.ReadModule(args[0]);
bool EventType(TypeReference? candidate)
{
    for (var type = candidate; type != null; type = module.GetType(type.FullName)?.BaseType)
        if (type.FullName == eventModel) return true;
    return false;
}

var sites = new List<(string Kind, string Owner, string Member, uint Token, int? Offset, string Argument)>();
foreach (var type in module.GetTypes())
{
    var owner = type;
    while (owner.DeclaringType != null) owner = owner.DeclaringType;
    foreach (var method in type.Methods.Where(method => method.HasBody))
    {
        var token = method.MetadataToken.ToUInt32();
        var member = $"{type.Name}::{method.Name}";
        if (EventType(owner) && method.Name is "get_LayoutType" or "SetEventState" or "OnEventFinished" or "Resume")
        {
            var argument = string.Join(" ", method.Body.Instructions.Select(instruction => instruction.OpCode.Code)
                .Take(2));
            sites.Add(("implementation", owner.Name, member, token, null, argument));
        }
        if ((type.FullName == room && method.Name is "RefreshEventState" or "SetDescription" or "SetOptions" or "OnEnteringEventCombat") ||
            (type.FullName == layout && method.Name is "SetDescription" or "_Ready"))
            sites.Add(("presentation", owner.Name, member, token, null, "-"));

        string? page = null;
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.OpCode.Code == Code.Ldstr && instruction.Operand is string text &&
                text.Contains(".pages.", StringComparison.Ordinal)) page = text;
            if (instruction.Operand is not MethodReference called || !EventType(called.DeclaringType) ||
                called.Name is not ("SetEventFinished" or "SetEventState" or "EnterCombatWithoutExitingEvent")) continue;
            sites.Add((called.Name, owner.Name, member, token, instruction.Offset, page ?? "-"));
            page = null;
        }
    }
}

Console.WriteLine("kind\towner\tcaller\ttoken\til\tpreceding_page_literal");
foreach (var site in sites.OrderBy(item => item.Kind, StringComparer.Ordinal).ThenBy(item => item.Owner, StringComparer.Ordinal)
    .ThenBy(item => item.Token).ThenBy(item => item.Offset))
    Console.WriteLine($"{site.Kind}\t{site.Owner}\t{site.Member}\t{site.Token:x8}\t{site.Offset:x4}\t{site.Argument}");
