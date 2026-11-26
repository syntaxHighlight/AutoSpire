using System.Security.Cryptography;
using System.Text.RegularExpressions;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
const string core = "MegaCrit.Sts2.Core.";
const string models = core + "Models.";
const string card = models + "CardModel";
const string pool = models + "CardPoolModel";
const string modelDb = models + "ModelDb";
const string registry = models + "AbstractModelSubtypes";
const string cardFactory = core + "Factories.CardFactory";
const string creationOptions = core + "Runs.CardCreationOptions";
const string trashHeapType = models + "Events.TrashHeap";
var sourceRelics = new HashSet<string>(StringComparer.Ordinal)
{
    "ArchaicTooth", "BiiigHug", "BlessedAntler", "BloodSoakedRose", "Byrdpip", "CallingBell",
    "Claws", "CursedPearl", "DingyRug", "DistinguishedCape", "DowsingRod", "DustyTome", "HeftyTablet",
    "JewelryBox", "NeowsBones", "NeowsSacrifice", "NeowsTorment", "PaelsHorn", "PreservedFog",
    "PrismaticGem", "RadiantPearl", "ScrollBoxes", "SereTalon", "Storybook", "TanxsWhistle",
};

if (args is not ([_, "models" or "sites"] or [_, "trash-heap", _]))
    throw new ArgumentException("Expected the fixed original sts2.dll and models, sites, or trash-heap <GodotSharp.dll>");
using var source = File.OpenRead(args[0]);
if (Convert.ToHexStringLower(SHA256.HashData(source)) != original)
    throw new InvalidDataException("Unexpected source assembly SHA-256");
source.Position = 0;
using var module = ModuleDefinition.ReadModule(source);
var types = module.GetTypes().ToDictionary(type => type.FullName);

bool IsA(TypeDefinition? type, string root)
{
    for (var current = type; current != null;)
    {
        if (current.FullName == root) return true;
        current = types.GetValueOrDefault(current.BaseType?.GetElementType().FullName ?? "");
    }
    return false;
}

static string Short(string name) => name.Replace(core, "", StringComparison.Ordinal);
static string Slug(string name) => Regex.Replace(
    Regex.Replace(Regex.Replace(name.Trim(), @"([A-Za-z0-9]|\G(?!^))([A-Z])", "$1_$2").ToUpperInvariant(), @"\s+", "_"),
    "[^A-Z0-9_]", "");
static string IdPart(TypeReference type) => Slug(type.Name);

TypeDefinition[] Concrete(string root) => types.Values
    .Where(type => !type.IsAbstract && IsA(type, root)).OrderBy(type => type.FullName, StringComparer.Ordinal).ToArray();
var cards = Concrete(card);
var cardsByName = cards.ToDictionary(type => type.FullName, StringComparer.Ordinal);
var cardsById = cards.ToDictionary(type => "CARD." + IdPart(type), StringComparer.Ordinal);
var cardsByEntry = cards.ToDictionary(IdPart, StringComparer.Ordinal);
var methods = types.Values.SelectMany(type => type.Methods).Where(method => method.HasBody).ToArray();

MethodDefinition Defined(TypeDefinition type, string name) => type.Methods.Single(method => method.Name == name && method.HasBody);
MethodDefinition Effective(TypeDefinition type, string name)
{
    for (var current = type; ; current = types[current.BaseType.FullName])
        if (current.Methods.SingleOrDefault(method => method.Name == name && method.HasBody) is { } member)
            return member;
}

static IEnumerable<(Instruction Instruction, MethodReference Method)> Calls(MethodDefinition method)
    => method.Body.Instructions.Where(il => il.Operand is MethodReference)
        .Select(il => (il, (MethodReference)il.Operand));

IEnumerable<TypeReference> ModelsReferenced(MethodDefinition method, string getter)
    => Calls(method).Select(site => site.Method).OfType<GenericInstanceMethod>()
        .Where(call => call.DeclaringType.FullName == modelDb && call.Name == getter)
        .Select(call => call.GenericArguments.Single());

if (args[1] == "trash-heap")
{
    var trashHeap = types[trashHeapType];
    var eventCards = ModelsReferenced(Defined(trashHeap, "get_Cards"), "Card")
        .Select(type => "CARD." + IdPart(type)).ToArray();
    var firstActs = ModelsReferenced(Defined(types[modelDb], "get_Acts"), "Act")
        .Where(type => Literal(Effective(types[type.FullName], "get_Index").Body.Instructions[0]) == 0)
        .Select(type => "ACT." + IdPart(type)).ToArray();
    Console.WriteLine($"# sha256={original} mvid={module.Mvid}");
    TrashHeapSeeds.Write(args[0], args[2], eventCards, firstActs);
    return;
}

var registered = types[registry].Methods.Where(method => method.HasBody).SelectMany(method => method.Body.Instructions)
    .Where(il => il.OpCode.Code == Code.Ldtoken && il.Operand is TypeReference type && cardsByName.ContainsKey(type.FullName))
    .Select(il => ((TypeReference)il.Operand).FullName).ToHashSet(StringComparer.Ordinal);
if (!registered.SetEquals(cardsByName.Keys))
    throw new InvalidDataException("Concrete CardModel subtype set differs from AbstractModelSubtypes");

var characters = ModelsReferenced(Defined(types[modelDb], "get_AllCharacters"), "Character")
    .Select(type => types[type.FullName]).ToArray();
var startSites = characters.SelectMany(character => ModelsReferenced(Effective(character, "get_StartingDeck"), "Card")
    .Select(model => (Card: model.FullName, Character: character.Name))).ToArray();
var startingDecks = startSites.ToLookup(item => item.Card, item => item.Character);
var characterPools = characters.SelectMany(character => ModelsReferenced(Effective(character, "get_CardPool"), "CardPool"))
    .Select(type => type.FullName).ToHashSet(StringComparer.Ordinal);
var ordinaryPools = ModelsReferenced(Defined(types[modelDb], "get_AllSharedCardPools"), "CardPool")
    .Select(type => type.FullName).Concat(characterPools).ToHashSet(StringComparer.Ordinal);

var poolTypes = Concrete(pool);
IEnumerable<TypeReference> PoolCards(TypeDefinition cardPool)
{
    var generator = Effective(cardPool, "GenerateAllCards");
    if (cardPool.Name != "DeprivedCardPool") return ModelsReferenced(generator, "Card");
    // Deprived creates mutable, rarity-specific test variants through its
    // own helper, which finishes by marking each variant canonical.
    return Calls(generator).Select(site => site.Method).OfType<GenericInstanceMethod>()
        .Where(call => call.DeclaringType.FullName == cardPool.FullName && call.Name == "MockCard")
        .Select(call => call.GenericArguments.Single());
}

var poolSites = poolTypes.SelectMany(cardPool => PoolCards(cardPool)
    .Select(model => (Card: model.FullName, Pool: cardPool))).ToArray();
var memberships = poolSites.ToLookup(item => item.Card, item => item.Pool);

// FilterThroughEpochs uses lambdas for card membership. Their native owners
// are descendants of the pool and reference the epoch's Cards getter.
TypeDefinition Outer(TypeDefinition type)
{
    while (type.DeclaringType != null) type = type.DeclaringType;
    return type;
}

var epochSites = methods.Where(method => IsA(Outer(method.DeclaringType), pool))
    .SelectMany(method => Calls(method).Where(site => site.Method.Name == "get_Cards"
        && site.Method.DeclaringType.Namespace == core + "Timeline.Epochs")
        .Select(site => (Pool: Outer(method.DeclaringType), Epoch: types[site.Method.DeclaringType.FullName]))).Distinct()
    .SelectMany(item => ModelsReferenced(Defined(item.Epoch, "get_Cards"), "Card")
        .Select(model => (Card: model.FullName, item.Pool, item.Epoch))).ToArray();
var epochs = epochSites.ToLookup(item => item.Card, item => item.Epoch.Name);

static int? Literal(Instruction? il) => il?.OpCode.Code switch
{
    Code.Ldc_I4_M1 => -1, Code.Ldc_I4_0 => 0, Code.Ldc_I4_1 => 1, Code.Ldc_I4_2 => 2, Code.Ldc_I4_3 => 3,
    Code.Ldc_I4_4 => 4, Code.Ldc_I4_5 => 5, Code.Ldc_I4_6 => 6, Code.Ldc_I4_7 => 7, Code.Ldc_I4_8 => 8,
    Code.Ldc_I4 or Code.Ldc_I4_S => Convert.ToInt32(il.Operand), _ => null,
};
string EnumValue(TypeReference enumType, Instruction? value) => Literal(value) is { } constant
    ? types[enumType.FullName].Fields.Single(field => field.HasConstant && (int)field.Constant == constant).Name
    : "unresolved";
string EnumGetter(MethodDefinition method) => method.Body.Instructions is [{ } value, { OpCode.Code: Code.Ret }]
    ? EnumValue(method.ReturnType, value) : "conditional";
string BoolGetter(MethodDefinition method) => method.Body.Instructions is [{ } value, { OpCode.Code: Code.Ret }]
    ? Literal(value) switch { 1 => "true", 0 => "false", _ => "conditional" } : "conditional";

(string Type, string Rarity) CardConstruction(TypeDefinition concrete)
{
    var calls = concrete.Methods.Where(method => method.IsConstructor && method.HasBody).SelectMany(Calls)
        .Where(site => site.Method.DeclaringType.FullName == card && site.Method.Name == ".ctor").ToArray();
    if (calls.Length != 1) return ("unresolved", "unresolved");
    var (il, ctor) = calls[0];
    if (ctor.Parameters.Count != 5 || ctor.Parameters[1].ParameterType.Name != "CardType"
        || ctor.Parameters[2].ParameterType.Name != "CardRarity")
        throw new InvalidDataException("Unexpected CardModel constructor");
    var rarity = il.Previous?.Previous?.Previous;
    return (EnumValue(ctor.Parameters[1].ParameterType, rarity?.Previous), EnumValue(ctor.Parameters[2].ParameterType, rarity));
}

static string Join(IEnumerable<string> rows) => string.Join(',', rows.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal));
static string ValueOrDash(string value) => value.Length == 0 ? "-" : value;
Console.WriteLine($"# sha256={original} mvid={module.Mvid}");
if (args[1] == "models")
{
    Console.WriteLine("id\ttype\tcard_type\trarity\tplayers\tcombat_random_flag\tmodifier_random_flag\tnative_pools\tunlock_epochs\tstarting_deck\tmodeldb_all_cards\tbase_shop_reward_candidate");
    foreach (var model in cards.OrderBy(IdPart, StringComparer.Ordinal))
    {
        var (type, rarity) = CardConstruction(model);
        var typeGetter = Effective(model, "get_Type");
        var rarityGetter = Effective(model, "get_Rarity");
        if (typeGetter.DeclaringType.FullName != card) type = EnumGetter(typeGetter);
        if (rarityGetter.DeclaringType.FullName != card) rarity = EnumGetter(rarityGetter);
        var constraint = EnumGetter(Effective(model, "get_MultiplayerConstraint"));
        var combatRandom = BoolGetter(Effective(model, "get_CanBeGeneratedInCombat"));
        var modifierRandom = BoolGetter(Effective(model, "get_CanBeGeneratedByModifiers"));
        var pools = memberships[model.FullName].ToArray();
        var starters = startingDecks[model.FullName].GroupBy(value => value)
            .Select(group => group.Key + ":" + group.Count());
        var route = "none";
        if (constraint != "MultiplayerOnly" && type is "Attack" or "Skill" or "Power")
        {
            if (pools.Any(item => characterPools.Contains(item.FullName)) && rarity is "Common" or "Uncommon" or "Rare")
                route = "character_shop_and_reward";
            if (pools.Any(item => item.Name == "ColorlessCardPool") && rarity is "Uncommon" or "Rare")
                route = "colorless_shop";
        }
        Console.WriteLine(string.Join('\t', "CARD." + IdPart(model), Short(model.FullName), type, rarity, constraint, combatRandom, modifierRandom,
            ValueOrDash(Join(pools.Select(item => "CARD_POOL." + IdPart(item)))),
            ValueOrDash(Join(epochs[model.FullName])), ValueOrDash(Join(starters)),
            pools.Any(item => ordinaryPools.Contains(item.FullName)) || startingDecks[model.FullName].Any() ? "yes" : "no", route));
    }
    return;
}

bool FactoryRoute(MethodReference call) => call.DeclaringType.FullName == cardFactory
    || call.DeclaringType.FullName == creationOptions
    || (call.DeclaringType.FullName == pool && call.Name is "GetUnlockedCards" or "get_AllCards")
    || (call.DeclaringType.FullName == modelDb && call.Name is "get_AllCards" or "get_AllCharacterCardPools"
        or "get_AllCardPools" or "get_AllSharedCardPools" or "CardPool")
    || (call.DeclaringType.FullName == modelDb && call.Name is "GetById" or "GetByIdOrNull" && call is GenericInstanceMethod lookup
        && lookup.GenericArguments.Single().FullName == card)
    || (call.DeclaringType.FullName == core + "Unlocks.UnlockState" && call.Name is "get_Cards" or "get_CardPools" or "get_CharacterCardPools")
    || (call.Name is "CreateCard" or "CreateCardCopy" && call.DeclaringType.FullName is core + "Runs.IRunState"
        or core + "Runs.RunState" or core + "Combat.CombatState" or core + "Combat.ICombatState" or core + "Runs.ICardScope")
    || (call.DeclaringType.FullName == core + "Commands.CardCmd" && call.Name.StartsWith("Transform", StringComparison.Ordinal))
    || (call.DeclaringType.FullName == core + "Commands.ForgeCmd" && call.Name == "Forge")
    || (call.DeclaringType.FullName == models + "Cards.Shiv" && call.Name == "CreateInHand")
    || (call.DeclaringType.FullName == models + "Cards.Soul" && call.Name == "Create");

Console.WriteLine("kind\tcard\tcaller\ttoken\toffset\toperation\ttarget");
foreach (var method in methods.OrderBy(method => method.FullName, StringComparer.Ordinal))
foreach (var il in method.Body.Instructions)
{
    void Emit(string kind, TypeReference? model, string target)
        => Console.WriteLine(string.Join('\t', kind, model == null ? "-" : "CARD." + IdPart(model),
            Short(method.FullName), method.MetadataToken.ToUInt32().ToString("x8"), il.Offset.ToString("x4"), il.OpCode.Name, Short(target)));
    if (il.Operand is MethodReference call)
    {
        if (call is GenericInstanceMethod generic)
        {
            foreach (var model in generic.GenericArguments.Where(type => cardsByName.ContainsKey(type.FullName)))
                Emit(call.DeclaringType.FullName == modelDb && call.Name == "Card" ? "lookup"
                    : call.Name == "CreateCard" ? "create" : "generic", model, call.FullName);
            if (generic.GenericArguments.Any(type => type.Namespace == models + "Relics" && sourceRelics.Contains(type.Name)))
                Emit("relic-root", null, call.FullName);
        }
        if (il.OpCode.Code == Code.Newobj && cardsByName.TryGetValue(call.DeclaringType.FullName, out var constructed))
            Emit("construct", constructed, call.FullName);
        bool trashHeapRoute = (call is GenericInstanceMethod eventLookup && call.DeclaringType.FullName == modelDb && call.Name == "Event"
            && eventLookup.GenericArguments.Single().FullName == trashHeapType)
            || (Outer(method.DeclaringType).FullName == trashHeapType && call.Name is "get_Cards" or "NextItem" or "Add" or "Obtain" or "GainGold");
        if (FactoryRoute(call) || trashHeapRoute)
            Emit("route", null, call.FullName);
    }
    else if (il.Operand is TypeReference operand && cardsByName.ContainsKey(operand.FullName) && Outer(method.DeclaringType).FullName != registry)
        Emit("type", operand, operand.FullName);
    else if (il.OpCode.Code == Code.Ldstr && il.Operand is string literal)
    {
        if (cardsById.TryGetValue(literal, out var model)) Emit("id", model, literal);
        if (cardsByEntry.TryGetValue(literal, out var entry)) Emit("entry-literal", entry, literal);
    }
}
