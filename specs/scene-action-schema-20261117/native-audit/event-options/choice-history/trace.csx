using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string core = "MegaCrit.Sts2.Core.";
const string option = core + "Events.EventOption";
const string sync = core + "Multiplayer.Game.EventSynchronizer";
const string playerEntry = core + "Runs.PlayerMapPointHistoryEntry";
const string history = core + "Runs.History.EventOptionHistoryEntry";
const string ancientHistory = core + "Runs.History.AncientChoiceHistoryEntry";
const string ancient = core + "Models.AncientEventModel";
const string tip = core + "Nodes.HoverTips.NMapPointHistoryHoverTip";
const string button = core + "Nodes.Events.NEventOptionButton";
const string room = core + "Nodes.Rooms.NEventRoom";
const string vars = core + "Localization.SerializableDynamicVar";
const string converter = core + "Localization.LocStringVariablesJsonConverter";

if (args is not [var original]) throw new ArgumentException("Expected fixed original assembly");
using var stream = File.OpenRead(original);
if (Convert.ToHexStringLower(SHA256.HashData(stream)) != "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4")
    throw new InvalidOperationException("Wrong original assembly");
stream.Position = 0;
using var module = ModuleDefinition.ReadModule(stream);
if (module.Mvid != new Guid("57785517-0b16-42b9-8b36-bad6fb28384b"))
    throw new InvalidOperationException("Wrong original MVID");
var rows = new List<Row>();
foreach (var type in module.GetTypes())
foreach (var method in type.Methods.Where(m => m.HasBody))
foreach (var instruction in method.Body.Instructions)
{
    if (instruction.Operand is FieldReference field)
    {
        if (instruction.OpCode.Code == Code.Stfld && field.DeclaringType.FullName == option
            && field.Name is "<ShouldSaveChoiceToHistory>k__BackingField" or "<ShouldSaveVariablesToHistory>k__BackingField")
            Add("flag_store", instruction.Previous.OpCode.Name);
        if (field.DeclaringType.FullName == playerEntry && field.Name == "<EventChoices>k__BackingField")
            Add("collection_field");
        continue;
    }
    if (instruction.Operand is not MethodReference target) continue;
    var name = target.Name;
    var declared = target.DeclaringType.FullName;
    var caller = type.FullName;
    if (declared == option && name == ".ctor")
    {
        var parameters = target.Parameters.Select(p => p.ParameterType.Name).ToArray();
        if (parameters is ["EventOption"]) Add("copy");
        else if (parameters is ["EventModel", "Func`1", "String", "Boolean", "Boolean", "IHoverTip[]"])
        {
            var array = instruction.Previous;
            if (array.Operand is not MethodReference { Name: "Empty", DeclaringType.FullName: "System.Array" })
                throw new InvalidOperationException("Unexpected option flag construction shape " + method.FullName);
            var proceed = array.Previous.OpCode.Code;
            var disable = array.Previous.Previous.OpCode.Code;
            if (proceed is not (Code.Ldc_I4_0 or Code.Ldc_I4_1) || disable is not (Code.Ldc_I4_0 or Code.Ldc_I4_1))
                throw new InvalidOperationException("Nonconstant option flags " + method.FullName);
            Add("proceed_constructor", $"disable_on_chosen={disable == Code.Ldc_I4_1},is_proceed={proceed == Code.Ldc_I4_1}");
        }
        continue;
    }
    if (declared == option && name is "WithOverridenHistoryName" or "ThatWontSaveToChoiceHistory" or "ThatHasDynamicTitle")
        Add("policy");
    else if (declared == option && name is "get_IsProceed" or "set_IsProceed" or "Chosen"
                or "get_HistoryName" or "set_HistoryName" or "get_ShouldSaveChoiceToHistory" or "set_ShouldSaveChoiceToHistory"
                or "get_ShouldSaveVariablesToHistory" or "set_ShouldSaveVariablesToHistory")
        Add("option_member", name is "set_ShouldSaveChoiceToHistory" or "set_ShouldSaveVariablesToHistory"
            ? instruction.Previous.OpCode.Name : "-");
    else if ((declared == sync && name is "ChooseLocalOption" or "ChooseOptionForEvent" or "ChooseOptionForSharedEvent"
                 or "SaveEventOptionToHistory")
         || (declared == room && name == "OptionButtonClicked" && caller == button))
        Add("dispatch");
    else if ((declared == ancient && name == "UpdateRunHistory")
        || (declared == playerEntry && name is "get_EventChoices" or "set_EventChoices" or "get_AncientChoices"
                                             or "set_AncientChoices" or "GetAncientPickedChoiceLoc" or "GetAncientSkippedChoiceLoc")
        || (name == "Add" && target.DeclaringType is GenericInstanceType instance
                          && instance.ElementType.FullName == "System.Collections.Generic.List`1"
                          && instance.GenericArguments.Single().FullName is history or ancientHistory))
        Add("history");
    else if ((declared == tip && name is "Create" or "PopulateActionStats")
        || (caller == button && method.Name == "_Ready" && name == "AddTo"
                && declared == core + "Localization.DynamicVars.DynamicVarSet")
        || (caller == tip && method.Name == "PopulateActionStats" && name is "EventOrDeprecated" or "AddObj" or "AddTo"
                  && declared.StartsWith(core, StringComparison.Ordinal)))
        Add("render");
    else if (declared == vars && name is "FromDynamicVar" or "ToDynamicVar"
        && (caller == history || caller == converter))
        Add("persistence");

    void Add(string kind, string evidence = "-") => rows.Add(new(kind, type.FullName, method.FullName,
        method.MetadataToken.ToInt32(), instruction.Offset, instruction.OpCode.Name, instruction.Operand.ToString()!, evidence));
}

var counts = rows.GroupBy(row => row.Kind).ToDictionary(group => group.Key, group => group.Count());
foreach (var (kind, expected) in new[] { ("policy", 7), ("copy", 1), ("proceed_constructor", 4), ("persistence", 4),
    ("flag_store", 8), ("collection_field", 3), ("dispatch", 8), ("history", 29), ("option_member", 21), ("render", 8) })
    if (counts.GetValueOrDefault(kind) != expected)
        throw new InvalidOperationException($"Wrong {kind} count {counts.GetValueOrDefault(kind)}");
var eventChoicesGetters = rows.Count(row => row.Target.Contains("::get_EventChoices()", StringComparison.Ordinal));
if (eventChoicesGetters != 8) throw new InvalidOperationException($"Wrong EventChoices getter count {eventChoicesGetters}");

Console.WriteLine("kind\tdeclaring_type\tcaller\ttoken\toffset\topcode\ttarget\tevidence");
foreach (var row in rows.OrderBy(row => row.Token).ThenBy(row => row.Offset).ThenBy(row => row.Kind, StringComparer.Ordinal))
    Console.WriteLine(string.Join('\t', row.Kind, row.Type, row.Caller, row.Token.ToString("x8"),
        row.Offset.ToString("x4"), row.Opcode, row.Target, row.Evidence));

sealed record Row(string Kind, string Type, string Caller, int Token, int Offset, string Opcode, string Target, string Evidence);
