using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

using var module = ModuleDefinition.ReadModule(args[0]);
var allTypes = module.GetTypes().ToArray();
var topTypes = module.Types.ToDictionary(type => type.FullName);
const string modelDb = "MegaCrit.Sts2.Core.Models.ModelDb";
const string eventModel = "MegaCrit.Sts2.Core.Models.EventModel";
const string actModel = "MegaCrit.Sts2.Core.Models.ActModel";
const string runManager = "MegaCrit.Sts2.Core.Runs.RunManager";
TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null)
        type = type.DeclaringType;
    return type;
}

bool Extends(TypeDefinition? type, string baseName)
{
    while (type?.BaseType != null)
    {
        if (type.BaseType.FullName == baseName)
            return true;
        type = topTypes.GetValueOrDefault(type.BaseType.GetElementType().FullName);
    }
    return false;
}

var sites = new List<Site>();
foreach (var type in allTypes)
{
    var owner = Outer(type);
    foreach (var method in type.Methods.Where(method => method.HasBody))
    {
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is not MethodReference target)
                continue;
            var isRelevant = target.DeclaringType.FullName == modelDb
                    && target.Name is "get_Acts" or "get_ActsByIndex" or "Act" or "Encounter" or "AncientEvent" or "Event"
                || target.Name is "EnterCombatWithoutExitingEvent" or "get_CanonicalEncounter";
            if (!isRelevant)
                continue;
            var generic = target is GenericInstanceMethod instance && instance.GenericArguments.Count == 1
                ? instance.GenericArguments[0].FullName : null;
            sites.Add(new Site(owner.FullName, Extends(owner, eventModel), method.Name, method.FullName,
                instruction.Offset, instruction.OpCode.Name!, target.DeclaringType.FullName, target.Name, generic));
        }
    }
}

var actTypes = sites.Where(site => site is { Owner: modelDb, Method: "get_Acts", Name: "Act", Generic: not null })
    .Select(site => site.Generic!).Distinct().ToArray();
var actNames = actTypes.ToHashSet();
var actIndexCalls = sites.Where(site => site is { Owner: modelDb, Method: "get_ActsByIndex", Name: "get_Acts" }).ToArray();
if (actIndexCalls.Length != 1 || actTypes.Length == 0 || actTypes.Any(type => !Extends(topTypes[type], actModel)))
    throw new InvalidOperationException("Unexpected ActsByIndex declaration");

string Short(string fqn) => fqn.Split('.').Last();

var acts = actTypes.Select(name => new
{
    act = Short(name),
    fqcn = name,
    encounter = sites.Where(site => site is { Method: "GenerateAllEncounters", Name: "Encounter", Generic: not null } && site.Owner == name)
        .Select(site => Short(site.Generic!)).Distinct().Order().ToArray(),
    events = sites.Where(site => site is { Method: "get_AllEvents", Name: "Event", Generic: not null } && site.Owner == name)
        .Select(site => Short(site.Generic!)).Distinct().Order().ToArray(),
    ancients = sites.Where(site => site is { Method: "get_AllAncients", Name: "AncientEvent", Generic: not null } && site.Owner == name)
        .Select(site => Short(site.Generic!)).Distinct().Order().ToArray(),
}).ToArray();

var eventCombat = sites.Where(site => site is { EventDerived: true, Generic: not null }
    && site.Name is "Encounter" or "EnterCombatWithoutExitingEvent")
    .GroupBy(site => site.Owner).OrderBy(group => group.Key)
    .Select(group => new { owner = Short(group.Key), encounters = group.Select(site => Short(site.Generic!)).Distinct().Order().ToArray() }).ToArray();
var sharedEvents = sites.Where(site => site is { Owner: modelDb, Method: "get_AllSharedEvents", Name: "Event", Generic: not null })
    .Select(site => Short(site.Generic!)).Distinct().Order().ToArray();
var sharedAncients = sites.Where(site => site is { Owner: modelDb, Method: "get_AllSharedAncients", Name: "AncientEvent", Generic: not null })
    .Select(site => Short(site.Generic!)).Distinct().Order().ToArray();
var eventEncounterCatalog = sites.Where(site => site is { Owner: modelDb, Method: "get_EventEncounters", Name: "Encounter", Generic: not null })
    .Select(site => Short(site.Generic!)).Distinct().Order().ToArray();
var finale = sites.Where(site => site is { Owner: runManager, Name: "Event", Generic: not null })
    .Select(site => Short(site.Generic!)).Distinct().Order().ToArray();

var liveEventRoots = acts.SelectMany(act => act.events).Concat(sharedEvents).Concat(finale).ToHashSet();
var nonCandidateEventRoots = eventCombat.Where(row => !liveEventRoots.Contains(row.owner)).ToArray();
var directEncounterNonRootSites = sites.Where(site => site.Name is "Encounter" or "EnterCombatWithoutExitingEvent"
    && !actNames.Contains(site.Owner) && !site.EventDerived && site.Owner != modelDb).ToArray();

Console.WriteLine(JsonSerializer.Serialize(new {
    module.Mvid, actIndexCalls, acts, sharedEvents, sharedAncients, eventEncounterCatalog, finale,
    eventCombat, nonCandidateEventRoots, directEncounterNonRootSites,
    encounterCandidates = acts.SelectMany(act=>act.encounter).Concat(eventEncounterCatalog)
        .Concat(eventCombat.Where(row => liveEventRoots.Contains(row.owner)).SelectMany(row=>row.encounters)).Distinct().Order(),
    eventCandidates = liveEventRoots.Order(),
    ancientCandidates = acts.SelectMany(act=>act.ancients).Concat(sharedAncients).Distinct().Order(),
    allSites = sites.OrderBy(site=>site.Owner).ThenBy(site=>site.Caller).ThenBy(site=>site.Offset)
}, new JsonSerializerOptions{WriteIndented=true}));

internal sealed record Site(string Owner, bool EventDerived, string Method, string Caller, int Offset,
    string OpCode, string Target, string Name, string? Generic);
