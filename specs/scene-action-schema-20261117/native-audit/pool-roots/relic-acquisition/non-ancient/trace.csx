using System.Security.Cryptography;
using System.Text.Json;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string core = "MegaCrit.Sts2.Core.";
const string original = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4";
if (args is not [var assembly, var parentTrace]) throw new ArgumentException("Expected original DLL and parent trace");
using var stream = File.OpenRead(assembly);
if (Convert.ToHexStringLower(SHA256.HashData(stream)) != original) throw new ArgumentException("Wrong original assembly");
stream.Position = 0;
using var module = ModuleDefinition.ReadModule(stream);
using var parent = JsonDocument.Parse(File.ReadAllBytes(parentTrace));
if (parent.RootElement.GetProperty("sha256").GetString() != original
    || parent.RootElement.GetProperty("mvid").GetGuid() != module.Mvid)
    throw new ArgumentException("Parent trace differs from original assembly");

var definitions = parent.RootElement.GetProperty("definitions").EnumerateArray()
    .Where(row => row.GetProperty("rarity").GetString() != "Ancient").ToArray();
var models = definitions.ToDictionary(row => row.GetProperty("type").GetString()!, row => row.GetProperty("id").GetString()!);
var literals = models.Values.SelectMany(id => new[] { (key: id, id), (key: id[6..], id) })
    .ToDictionary(pair => pair.key, pair => pair.id, StringComparer.OrdinalIgnoreCase);
var shopGuards = new List<object>();
var references = new List<Reference>();
var flows = new List<Site>();
foreach (var type in module.GetTypes())
{
    var owner = Outer(type);
    if (models.TryGetValue(type.FullName, out var relicId)
        && type.Methods.SingleOrDefault(m => m.Name == "get_IsAllowedInShops") is { } guard)
    {
        if (guard.Body.Instructions is not [var value, { OpCode.Code: Code.Ret }]
            || value.OpCode.Code is not (Code.Ldc_I4_0 or Code.Ldc_I4_1))
            throw new InvalidOperationException("Nonconstant shop eligibility: " + guard.FullName);
        shopGuards.Add(new { id = relicId, token = Token(guard), method = guard.FullName, allowed = value.OpCode.Code == Code.Ldc_I4_1 });
    }

    foreach (var method in type.Methods.Where(m => m.HasBody))
    foreach (var instruction in method.Body.Instructions)
    {
        if (instruction.Operand is MethodReference call && IsFlow(call))
            flows.Add(MakeSite(method, instruction));
        if (owner.FullName == core + "Models.AbstractModelSubtypes") continue;
        var found = new HashSet<string>();
        switch (instruction.Operand)
        {
            case GenericInstanceMethod generic:
                foreach (var item in generic.GenericArguments) AddType(item);
                AddType(generic.DeclaringType);
                break;
            case TypeReference reference:
                AddType(reference);
                break;
            case MemberReference member:
                AddType(member.DeclaringType);
                if (member is FieldReference field) AddType(field.FieldType);
                if (member is MethodReference callee)
                {
                    AddType(callee.ReturnType);
                    foreach (var parameter in callee.Parameters) AddType(parameter.ParameterType);
                }
                break;
            case string literal when literals.TryGetValue(literal, out var id):
                found.Add(id);
                break;
        }
        models.TryGetValue(owner.FullName, out var self);
        foreach (var hit in found.Where(id => id != self))
            references.Add(new Reference(hit, MakeSite(method, instruction)));

        void AddType(TypeReference reference)
        {
            if (models.TryGetValue(reference.FullName, out var id)) found.Add(id);
            if (reference is GenericInstanceType instance)
                foreach (var arg in instance.GenericArguments) AddType(arg);
            if (reference is TypeSpecification spec) AddType(spec.ElementType);
        }
    }
}

Console.WriteLine(JsonSerializer.Serialize(new
{
    sha256 = original,
    mvid = module.Mvid,
    definitions,
    shopGuards,
    references = references.OrderBy(r => r.id, StringComparer.Ordinal).ThenBy(r => r.site.token).ThenBy(r => r.site.offset),
    flows = flows.OrderBy(s => s.token).ThenBy(s => s.offset),
}, new JsonSerializerOptions { WriteIndented = true }));

static bool IsFlow(MethodReference target) => (target.DeclaringType.FullName, target.Name) switch
{
    (core + "Models.RelicPoolModel", "GetUnlockedRelics") => true,
    (core + "Models.RelicModel", "IsBeforeAct3TreasureChest" or "get_IsAllowedInShops" or "IsAllowed") => true,
    (core + "Factories.RelicFactory", "get_FallbackRelic" or "RollRarity") => true,
    (core + "Entities.Merchant.MerchantInventory", "AddRelicEntry" or "CreateForNormalMerchant") => true,
    (core + "Entities.Merchant.MerchantRelicEntry", ".ctor") => true,
    (core + "Entities.Players.Player", "PopulateStartingRelics") => true,
    (core + "Models.CharacterModel", "get_StartingRelics") => true,
    (core + "TestSupport.TestRngInjector", "SetRelicRarityOverride" or "SetRelicOverride") => true,
    (var owner, "get_Relics") when owner.StartsWith(core + "Timeline.Epochs.", StringComparison.Ordinal) => true,
    _ => false,
};

static TypeDefinition Outer(TypeDefinition type) => type.DeclaringType is { } parent ? Outer(parent) : type;
static string Token(MethodDefinition method) => method.MetadataToken.ToInt32().ToString("x8");
static Site MakeSite(MethodDefinition method, Instruction il) => new(Outer(method.DeclaringType).FullName,
    method.FullName, Token(method), il.Offset.ToString("x4"), il.Operand.ToString()!);

sealed record Site(string owner, string caller, string token, string offset, string target);
sealed record Reference(string id, Site site);
