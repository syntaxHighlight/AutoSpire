using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string core = "MegaCrit.Sts2.Core.";
const string relicModel = core + "Models.RelicModel";
const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
if (args is not [var assembly, var nativeIndex]) throw new ArgumentException("Expected original DLL and NativeIndex JSON");
using var stream = File.OpenRead(assembly);
if (Convert.ToHexStringLower(SHA256.HashData(stream)) != original) throw new ArgumentException("Wrong original assembly");
stream.Position = 0;
using var module = ModuleDefinition.ReadModule(stream);
using var native = JsonDocument.Parse(File.ReadAllBytes(nativeIndex));
var n = native.RootElement;
if (n.GetProperty("mvid").GetGuid() != module.Mvid) throw new ArgumentException("Native index MVID differs");

var types = module.GetTypes().ToDictionary(t => t.FullName, StringComparer.Ordinal);
var registry = types[core + "Models.AbstractModelSubtypes"].Methods.Single(m => m.Name == ".cctor");
var models = registry.Body.Instructions.Where(i => i.OpCode.Code == Code.Ldtoken).Select(i => i.Operand)
    .OfType<TypeReference>().Select(t => types[t.FullName]).Distinct().Where(t => Inherits(t, relicModel)).ToArray();
var ids = n.GetProperty("registered").EnumerateArray().Where(t => t.GetProperty("kind").GetString() == "RelicModel")
    .ToDictionary(t => t.GetProperty("fqcn").GetString()!, t => t.GetProperty("id").GetString()!, StringComparer.Ordinal);
if (!models.Select(t => t.FullName).ToHashSet().SetEquals(ids.Keys)) throw new InvalidOperationException("Relic registry differs");

var rarityEnum = types[core + "Entities.Relics.RelicRarity"].Fields.Where(f => f.HasConstant)
    .ToDictionary(f => Convert.ToInt32(f.Constant), f => f.Name);
var definitions = models.Select(type =>
{
    var getter = Slot(type, "get_Rarity");
    if (getter.Body.Instructions.Count != 2 || getter.Body.Instructions[1].OpCode.Code != Code.Ret)
        throw new InvalidOperationException("Nonconstant rarity: " + getter.FullName);
    var rarity = rarityEnum[ReadConstant(getter.Body.Instructions[0])];
    var neow = Slot(type, "IsAllowedAtNeow");
    var allowed = Slot(type, "IsAllowed");
    return new Definition(ids[type.FullName], type.FullName, rarity, Token(getter),
        neow.FullName, Token(neow), allowed.FullName, Token(allowed));
}).OrderBy(row => row.id, StringComparer.Ordinal).ToArray();
var ancients = definitions.Where(row => row.rarity == "Ancient").ToDictionary(row => row.type, StringComparer.Ordinal);
var literals = ancients.Values.SelectMany(row => new[] { (value: row.id, row), (value: row.id[6..], row) })
    .ToDictionary(pair => pair.value, pair => pair.row, StringComparer.OrdinalIgnoreCase);
var references = new List<Reference>();
var dispatch = new List<Site>();
foreach (var method in types.Values.SelectMany(t => t.Methods).Where(m => m.HasBody))
{
    var owner = Outer(method.DeclaringType);
    foreach (var instruction in method.Body.Instructions)
    {
        if (instruction.Operand is MethodReference target && IsAcquisitionDispatch(target))
            dispatch.Add(MakeSite(method, instruction));

        var hits = new HashSet<string>(StringComparer.Ordinal);
        switch (instruction.Operand)
        {
            case TypeReference type:
                AddType(type);
                break;
            case GenericInstanceMethod generic:
                AddType(generic.DeclaringType);
                foreach (var arg in generic.GenericArguments) AddType(arg);
                break;
            case MemberReference member:
                AddType(member.DeclaringType);
                if (member is FieldReference field) AddType(field.FieldType);
                if (member is MethodReference naked)
                {
                    AddType(naked.ReturnType);
                    foreach (var param in naked.Parameters) AddType(param.ParameterType);
                }
                break;
            case string text when literals.TryGetValue(text, out var literal):
                hits.Add(literal.type);
                break;
        }
        // The generated registration initialization and each relic's own
        // async fields do not provide an incoming acquisition edge.
        foreach (var hit in hits.Where(hit => hit != owner.FullName && method != registry))
            references.Add(new Reference(ancients[hit].id, MakeSite(method, instruction)));

        void AddType(TypeReference type)
        {
            if (ancients.ContainsKey(type.FullName)) hits.Add(type.FullName);
            if (type is GenericInstanceType constructed)
                foreach (var arg in constructed.GenericArguments) AddType(arg);
            if (type is TypeSpecification spec && spec.ElementType != null) AddType(spec.ElementType);
        }
    }
}

Console.WriteLine(JsonSerializer.Serialize(new { sha256 = original, mvid = module.Mvid, definitions,
    references = references.OrderBy(r => r.id, StringComparer.Ordinal).ThenBy(r => r.site.token).ThenBy(r => r.site.offset),
    dispatch = dispatch.OrderBy(s => s.token).ThenBy(s => s.offset) }, new JsonSerializerOptions { WriteIndented = true }));

bool Inherits(TypeDefinition type, string ancestor)
    => type.BaseType is { } parent && (parent.FullName == ancestor
        || (types.TryGetValue(parent.GetElementType().FullName, out var next) && Inherits(next, ancestor)));

MethodDefinition Slot(TypeDefinition type, string name)
    => type.Methods.SingleOrDefault(m => m.Name == name)
        ?? Slot(types[type.BaseType!.GetElementType().FullName], name);

static TypeDefinition Outer(TypeDefinition type) => type.DeclaringType is { } parent ? Outer(parent) : type;
static string Token(MethodDefinition method) => method.MetadataToken.ToInt32().ToString("x8");
static Site MakeSite(MethodDefinition method, Instruction item) => new(Outer(method.DeclaringType).FullName,
    method.FullName, Token(method), item.Offset.ToString("x4"), item.OpCode.Name, item.Operand.ToString()!);

static bool IsAcquisitionDispatch(MethodReference target) => (target.DeclaringType.FullName, target.Name) switch
{
    (core + "Commands.RelicCmd", "Obtain" or "Replace") => true,
    (core + "Factories.RelicFactory", "PullNextRelicFromFront" or "PullNextRelicFromBack" or "RollRarity") => true,
    (core + "Rewards.RelicReward", ".ctor" or "Populate") => true,
    (core + "Models.ModelDb", "get_AllRelics" or "get_AllRelicPools" or "get_AllSharedRelicPools") => true,
    (core + "Unlocks.UnlockState", "get_Relics") => true,
    (core + "Entities.Players.Player", "AddRelicInternal" or "PopulateStartingRelics") => true,
    (core + "Runs.RelicGrabBag", "Populate" or "PullFromFront" or "PullFromBack" or "MoveToFallback" or "LoadFromSerializable") => true,
    (core + "Models.RelicModel", "FromSerializable" or "IsAllowedAtNeow") => true,
    (core + "Models.AncientEventModel", "set_DebugOption") => true,
    (core + "Models.Relics.NeowsBones", "GetValidRelics") => true,
    (core + "TestSupport.TestRngInjector", "SetRelicOverride" or "SetRelicRarityOverride") => true,
    (_, "RelicOrDeprecated") => true,
    (core + "Models.ModelDb", "GetById" or "GetByIdOrNull") when target is GenericInstanceMethod instance
        && instance.GenericArguments.Any(arg => arg.FullName == relicModel || arg.FullName == core + "Models.AbstractModel") => true,
    _ => false,
};

static int ReadConstant(Instruction i) => i.OpCode.Code switch
{
    Code.Ldc_I4_0 => 0, Code.Ldc_I4_1 => 1, Code.Ldc_I4_2 => 2, Code.Ldc_I4_3 => 3, Code.Ldc_I4_4 => 4,
    Code.Ldc_I4_5 => 5, Code.Ldc_I4_6 => 6, Code.Ldc_I4_7 => 7, Code.Ldc_I4_8 => 8,
    Code.Ldc_I4_M1 => -1, Code.Ldc_I4_S or Code.Ldc_I4 => Convert.ToInt32(i.Operand),
    _ => throw new InvalidOperationException("Expected a constant rarity"),
};

internal sealed record Definition(string id, string type, string rarity, string rarityToken, string neowGate, string neowToken,
    string allowedGate, string allowedToken);
internal sealed record Site(string owner, string caller, string token, string offset, string opcode, string target);
internal sealed record Reference(string id, Site site);
