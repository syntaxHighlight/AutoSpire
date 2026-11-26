using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string root = "MegaCrit.Sts2.Core.";
const string option = root + "Events.EventOption";
const string eventModel = root + "Models.EventModel";
const string tip = root + "HoverTips.IHoverTip";
if (args.Length != 2 || args[1] is not ("sources" or "renderers" or "providers" or "deferred" or "discovery"))
    throw new ArgumentException("Usage: FocusSources <fixed-original-dll> sources|renderers|providers|deferred|discovery");
using (var file = File.OpenRead(args[0]))
    if (Convert.ToHexString(SHA256.HashData(file)) != "9CB4F1AD8C9F284AA8FEC3122FFD6D780BBF543D875C817ABDD12FF63FBF12B4")
        throw new InvalidDataException("Fixed original DLL hash mismatch.");
using var module = ModuleDefinition.ReadModule(args[0]);
var types = module.GetTypes().ToDictionary(t => t.FullName);

TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}
IEnumerable<TypeDefinition> Ancestors(TypeDefinition type)
{
    for (var current = type; current != null; current = current.BaseType == null
             ? null : types.GetValueOrDefault(current.BaseType.GetElementType().FullName))
        yield return current;
}
string Describe(Instruction code) =>
    $"IL_{code.Offset:x4} {code.OpCode.Name}{(code.Operand == null ? "" : " " + code.Operand)}".Replace('\t', ' ').Replace('\n', ' ').Replace('\r', ' ');

bool TipField(FieldReference field) =>
    field.DeclaringType.FullName == option && field.Name == "<HoverTips>k__BackingField";
bool IsEvent(TypeDefinition type) => Ancestors(type).Any(owner => owner.FullName == eventModel);
string? Source(MethodReference called)
{
    if (called.DeclaringType.FullName == option)
        return called.Name switch
        {
            ".ctor" => called.Parameters.Count == 1 ? "copy" : called.Parameters[^1].ParameterType.Name switch
            {
                "IHoverTip[]" => "array_ctor",
                "IEnumerable`1" => "enumerable_ctor",
                _ => throw new InvalidDataException(called.FullName),
            },
            "FromRelic" => "from_relic",
            "set_HoverTips" => "set_tips",
            "get_HoverTips" => "read_tips",
            "WithRelic" => "bind_relic",
            _ => null,
        };
    if (called.Name == "RelicOption" &&
        types.TryGetValue(called.DeclaringType.FullName, out var declaring) && IsEvent(declaring)) return "relic_option";
    return null;
}

bool IsEmpty(Instruction previous) =>
    previous.Operand is MethodReference called && called.DeclaringType.FullName == "System.Array"
    && called.Name == "Empty" && called is GenericInstanceMethod generic && generic.GenericArguments.Single().FullName == tip
    || previous.OpCode.Code == Code.Newarr && previous.Operand is TypeReference arrayType && arrayType.FullName == tip
    && previous.Previous.OpCode.Code == Code.Ldc_I4_0;
string Tail(Instruction site, string kind)
{
    var prev = site.Previous;
    if (prev == null) return "-";
    if (kind is not ("array_ctor" or "enumerable_ctor" or "set_tips")) return Describe(prev);
    if (IsEmpty(prev)) return "empty | " + Describe(prev);
    var tail = new List<string>();
    // Diagnostic context only. Source and scope judgments are recorded separately.
    for (var at = prev; at != null && tail.Count < 18; at = at.Previous)
    {
        tail.Add(Describe(at));
        if (at.OpCode.Code is Code.Ldstr or Code.Ret) break;
    }
    tail.Reverse();
    return string.Join(" | ", tail);
}
if (args[1] == "sources")
{
    Console.WriteLine("kind\towner\tcaller\ttoken\til\ttarget\tvalue_context");
    foreach (var type in types.Values.OrderBy(t => t.FullName, StringComparer.Ordinal))
        foreach (var method in type.Methods.Where(m => m.HasBody))
            foreach (var instruction in method.Body.Instructions)
            {
                string? kind = instruction.Operand switch
                {
                    MethodReference called => Source(called),
                    FieldReference field when TipField(field) => "backing_field",
                    _ => null,
                };
                if (kind != null)
                    Console.WriteLine($"{kind}\t{Outer(type).FullName}\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}\t{instruction.Offset:x4}\t{instruction.Operand}\t{Tail(instruction, kind)}");
            }
}
else if (args[1] == "renderers")
{
    Console.WriteLine("kind\ttype\tmethod\ttoken");
    foreach (var type in types.Values.OrderBy(t => t.FullName, StringComparer.Ordinal))
    {
        if (AncestorTip(type))
            Console.WriteLine($"tip_type\t{type.FullName}\t-\t{type.MetadataToken.ToUInt32():x8}");
        foreach (var method in type.Methods)
        {
            if (RenderAnchor(type, method))
                Console.WriteLine($"renderer\t{type.FullName}\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}");
            if (!method.HasBody) continue;
            foreach (var instruction in method.Body.Instructions)
                if (instruction.Operand is FieldReference field && field.DeclaringType.Name == "NHoverTipSet" &&
                    field.Name == "shouldBlockHoverTips")
                    Console.WriteLine($"{instruction.OpCode.Name}@IL_{instruction.Offset:x4}\t{type.FullName}\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}");
        }
    }
}
else if (args[1] == "providers")
{
    Console.WriteLine("kind\towner\tcaller\ttoken\til\ttarget\tpreceding");
    foreach (var type in types.Values.OrderBy(t => t.FullName, StringComparer.Ordinal))
    {
        var owner = Outer(type);
        if (!IsEvent(owner) && owner.FullName != option) continue;
        foreach (var method in type.Methods.Where(m => m.HasBody))
            foreach (var instruction in method.Body.Instructions)
            {
                if (instruction.Operand is not MethodReference called) continue;
                var declared = called.DeclaringType.GetElementType().FullName;
                var kind = declared switch
                {
                    root + "HoverTips.HoverTipFactory" => "factory",
                    root + "HoverTips.CardHoverTip" when called.Name == ".ctor" => "card_tip",
                    root + "HoverTips.HoverTip" when called.Name == ".ctor" => "text_tip",
                    root + "Models.Events.EndlessConveyor/Dish" when called.Name == ".ctor" => "dish",
                    _ when called.Name is "get_HoverTips" or "get_HoverTipsExcludingRelic" => "model_tips",
                    _ => null,
                };
                if (kind != null)
                    Console.WriteLine($"{kind}\t{owner.FullName}\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}\t{instruction.Offset:x4}\t{called.FullName}\t{Describe(instruction.Previous)}");
            }
    }
}
else if (args[1] == "discovery")
{
    Console.WriteLine("kind\towner\tcaller\ttoken\til\ttarget");
    foreach (var type in types.Values.OrderBy(t => t.FullName, StringComparer.Ordinal))
    {
        foreach (var method in type.Methods.Where(m => m.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            var kind = instruction.Operand switch
            {
                MethodReference called when called.Name is "get_DiscoveredCards" or "get_DiscoveredRelics" or
                    "get_DiscoveredPotions" or "IsRelicSeen" or "IsCardSeen" or "IsPotionSeen" => "read",
                MethodReference called when called.Name is "MarkCardAsSeen" or "MarkRelicAsSeen" or "MarkPotionAsSeen" or
                    "set_DiscoveredCards" or "set_DiscoveredRelics" or "set_DiscoveredPotions" => "write",
                FieldReference field when field.DeclaringType.Name is "Player" or "ProgressState" or
                    "SerializablePlayer" or "SerializableProgress" &&
                    field.Name is "_discoveredCards" or "_discoveredRelics" or "_discoveredPotions" or
                    "<DiscoveredCards>k__BackingField" or "<DiscoveredRelics>k__BackingField" or
                    "<DiscoveredPotions>k__BackingField" => "backing",
                _ => null,
            };
            if (kind != null)
                Console.WriteLine($"{kind}\t{Outer(type).FullName}\t{method.FullName}\t{method.MetadataToken.ToUInt32():x8}\t{instruction.Offset:x4}\t{instruction.Operand}");
        }
    }
}
else
{
    // Find deferral in the tip getters themselves and same-owner helpers.
    // A row is a static occurrence, not an inferred runtime effect.
    Console.WriteLine("kind\tgetter\tactual_body\til\tcallee");
    var getters = types.Values.Where(t => !t.IsNested && Ancestors(t).Any(a => a.FullName == root + "Models.AbstractModel"))
        .OrderBy(t => t.FullName, StringComparer.Ordinal)
        .SelectMany(t => t.Methods.Where(m => m.HasBody &&
            m.Name is "get_ExtraHoverTips" or "get_HoverTips" or "get_HoverTipsExcludingRelic"));
    foreach (var getter in getters)
    {
        var owner = Outer(getter.DeclaringType);
        var seen = new HashSet<MethodDefinition>();
        var queue = new Queue<MethodDefinition>();
        queue.Enqueue(getter);
        while (queue.TryDequeue(out var body))
        {
            if (!seen.Add(body) || !body.HasBody) continue;
            foreach (var state in body.CustomAttributes.Where(a => a.AttributeType.Name is
                "IteratorStateMachineAttribute" or "AsyncIteratorStateMachineAttribute"))
            {
                var generated = types[((TypeReference)state.ConstructorArguments.Single().Value).FullName];
                var moveNext = generated.Methods.Single(m => m.Name == "MoveNext");
                queue.Enqueue(moveNext);
                Console.WriteLine($"iterator\t{getter.FullName}\t{body.FullName}\t-\t{moveNext.FullName}");
            }
            foreach (var instruction in body.Body.Instructions)
            {
                if (instruction.Operand is not MethodReference called) continue;
                var declared = called.DeclaringType.GetElementType().FullName;
                if (types.TryGetValue(declared, out var target) && Outer(target) == owner)
                    queue.Enqueue(called.GetElementMethod().Resolve());
                var kind = instruction.OpCode.Code is Code.Ldftn or Code.Ldvirtftn ? "delegate" :
                    declared == "System.Linq.Enumerable" && called.Name is
                        "Concat" or "Distinct" or "Select" or "SelectMany" or "Where" or "Append" or "Prepend" ? "lazy_linq" :
                    declared.Contains(".Random", StringComparison.Ordinal) ||
                        called.Name is "get_Rng" or "get_PlayerRng" or "NextItem" or "NextFloat" or "UnstableShuffle" ? "rng_reference" : null;
                if (kind != null)
                    Console.WriteLine($"{kind}\t{getter.FullName}\t{body.FullName}\t{instruction.Offset:x4}\t{called.FullName}");
            }
        }
    }
}

bool AncestorTip(TypeDefinition type) => Ancestors(type).Any(t => t.Interfaces.Any(i => i.InterfaceType.FullName == tip));
bool RenderAnchor(TypeDefinition type, MethodDefinition method) => type.FullName switch
{
    root + "Nodes.Events.NEventOptionButton" => method.Name is "OnFocus" or "OnUnfocus" or "_Ready" or "OnRelease" or "EnableButton",
    root + "Nodes.Events.NEventLayout" => method.Name is "AddOptions" or "ClearOptions",
    root + "Nodes.Rooms.NEventRoom" => method.Name is "SetOptions" or "BeforeOptionChosen",
    root + "Nodes.GodotExtensions.NClickableControl" => method.Name is "RefreshFocus",
    root + "Nodes.HoverTips.NHoverTipSet" => method.Name is "CreateAndShow" or "Init",
    root + "Nodes.HoverTips.NHoverTipCardContainer" => method.Name == "Add",
    tip => method.Name == "RemoveDupes",
    root + "HoverTips.CardHoverTip" or root + "HoverTips.HoverTip" or root + "HoverTips.HoverTipFactory" => method.HasBody,
    root + "Nodes.Cards.NCard" => method.Name is "UpdateVisuals" or "UpdateText" or "UpdateDescription",
    _ => false,
};
