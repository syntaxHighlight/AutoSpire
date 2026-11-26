using System.Security.Cryptography;
using System.Text.RegularExpressions;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string core = "MegaCrit.Sts2.Core.";
const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
if (args.Length != 4 || args[3] is not ("cards" or "enchantments" or "registration"))
    throw new ArgumentException("Expected original DLL, card-sources/models.tsv, deck-enchant/calls.tsv and cards|enchantments|registration");
using var stream = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(stream)) != original) throw new InvalidDataException("Unexpected game assembly");
stream.Position = 0;
using var module = ModuleDefinition.ReadModule(stream);
var types = module.GetTypes().ToDictionary(type => type.FullName);
var cards = File.ReadLines(args[1]).Skip(2).Select(line => line.Split('\t'))
    .ToDictionary(row => types[core + row[1]], row => (Id: row[0], CardType: row[2], Players: row[4]));
var registered = types[core + "Models.AbstractModelSubtypes"].Methods.Where(method => method.HasBody)
    .SelectMany(method => method.Body.Instructions).Where(site => site.OpCode == OpCodes.Ldtoken)
    .Select(site => ((TypeReference)site.Operand).FullName).ToHashSet();
bool IsA(TypeDefinition type, string name)
{
    for (TypeDefinition? current = type; current != null; current = types.GetValueOrDefault(current.BaseType?.FullName ?? ""))
        if (current.FullName == core + name) return true;
    return false;
}
if (!types.Values.Where(type => !type.IsAbstract && registered.Contains(type.FullName) && IsA(type, "Models.CardModel")).ToHashSet().SetEquals(cards.Keys))
    throw new InvalidDataException("Card registry differs from card-sources/models.tsv");

string Short(string name) => name.Replace(core, "", StringComparison.Ordinal);
string List(IEnumerable<string> items)
{
    var value = string.Join(',', items.Distinct().Order(StringComparer.Ordinal));
    return value.Length == 0 ? "-" : value;
}
string Name(MethodReference method) => Short(method.DeclaringType.FullName) + "::" + method.Name;
if (args[3] == "registration")
{
    Console.WriteLine("caller\ttoken\til\topcode\toperand");
    foreach (var method in types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody))
    foreach (var site in method.Body.Instructions)
    {
        bool watched = site.Operand switch
        {
            FieldReference field => field.DeclaringType.FullName == core + "Runs.RunState" && field.Name == "_allCards",
            MethodReference call => call.Name == "ContainsCard" && (call.DeclaringType.FullName == core + "Runs.RunState"
                || call.DeclaringType.FullName == core + "Runs.IRunState" || call.DeclaringType.FullName == core + "Runs.ICardScope"),
            _ => false,
        };
        if (watched) Console.WriteLine($"{Short(method.FullName)}\t{method.MetadataToken.ToUInt32():x8}\t{site.Offset:x4}\t{site.OpCode}\t{Short(site.Operand.ToString()!)}");
    }
    return;
}

if (args[3] == "enchantments")
{
    var pickers = File.ReadLines(args[2]).Skip(1).Select(line => line.Split('\t')).Where(row => row[2] == "effect")
        .SelectMany(row => Regex.Matches(row[5], @"\b([A-Z][A-Z_]+) [0-9]+\b").Select(match =>
            (Name: match.Groups[1].Value.Replace("_", ""), Mode: row[4] == "1" ? "single" : "multiple"))).ToArray();
    var effects = types.Values.Where(type => !type.IsAbstract && IsA(type, "Models.EnchantmentModel"))
        .ToDictionary(type => type.Name.ToUpperInvariant());
    Console.WriteLine("enchantment\tconfirmation_modes\toverrides_on_face_path\tother_declared_overrides");
    var renderSlots = new HashSet<string>(["OnEnchant", "RecalculateValues", "DeepCloneFields", "AfterCloned", "get_CanonicalVars", "get_ShowAmount",
        "get_DisplayAmount", "get_HasExtraCardText", "EnchantBlockAdditive", "EnchantBlockMultiplicative", "EnchantDamageAdditive", "EnchantDamageMultiplicative", "EnchantPlayCount"]);
    foreach (var group in pickers.GroupBy(row => row.Name).OrderBy(group => group.Key, StringComparer.Ordinal))
    {
        var effect = effects[group.Key];
        var overrides = effect.Methods.Where(method => method.IsVirtual && !method.IsNewSlot).ToArray();
        var onFace = overrides.Where(method => renderSlots.Contains(method.Name)).Select(method => method.Name);
        var hooks = overrides.Where(method => !renderSlots.Contains(method.Name)).Select(method => method.Name);
        Console.WriteLine($"{Short(effect.FullName)}\t{List(group.Select(row => row.Mode))}\t{List(onFace)}\t{List(hooks)}");
    }
    return;
}

var surface = new HashSet<string>(StringComparer.Ordinal)
{
    "get_Title", "get_CanonicalEnergyCost", "get_HasEnergyCostX", "get_CanonicalStarCost", "get_CurrentStarCost", "get_HasStarCostX",
    "get_Type", "get_Rarity", "get_TargetType", "get_Pool", "get_VisualCardPool", "get_CanonicalKeywords", "get_GainsBlock",
    "get_MaxUpgradeLevel", "AddExtraArgsToDescription", "DeepCloneFields", "AfterCloned",
};
Console.WriteLine("card_id\tfull_type\tfixed_scope\tcard_type\tpool_player_constraint\tcanonical_var_types\tdeclared_face_members\tcombat_only_calculation_delegates\tinstance_checks");
foreach (var (type, model) in cards.OrderBy(pair => pair.Value.Id, StringComparer.Ordinal))
{
    var getter = type.Methods.SingleOrDefault(method => method.Name == "get_CanonicalVars");
    var varTypes = getter?.Body.Instructions.Where(i => i.OpCode == OpCodes.Newobj && i.Operand is MethodReference)
        .Select(i => ((MethodReference)i.Operand).DeclaringType.GetElementType()).Where(t => t.Namespace == core + "Localization.DynamicVars").Select(t => t.Name) ?? [];
    var slots = type.Methods.Where(method => surface.Contains(method.Name)).Select(method => method.Name);
    var funcs = getter?.Body.Instructions.Where(i => i.OpCode == OpCodes.Ldftn || i.OpCode == OpCodes.Ldvirtftn)
        .Select(i => Name((MethodReference)i.Operand)) ?? [];
    string status = type.Namespace == core + "Models.Cards.Mocks" ? "out_of_scope_mock"
        : model.CardType is "Status" or "Curse" or "Quest" ? "rejected_card_type" : "equivalent_when_offered";
    var instance = type.Name switch
    {
        "MadScience" => "saved_type_rider",
        "Shiv" => "owner_fan_of_knives",
        "SovereignBlade" => "owner_seeking_edge_parry_and_clone_reset",
        "Wither" => "instance_title_suffix",
        "TheScythe" or "GeneticAlgorithm" => "saved_starting_var",
        _ => "-",
    };
    Console.WriteLine($"{model.Id}\t{Short(type.FullName)}\t{status}\t{model.CardType}\t{model.Players}\t{List(varTypes)}\t{List(slots)}\t{List(funcs)}\t{instance}");
}
