using Mono.Cecil;
using Mono.Cecil.Cil;

internal static class EncounterRules
{
    private const string Prefix = "MegaCrit.Sts2.Core.";
    private const string Encounter = Prefix + "Models.EncounterModel";
    private const string Model = Prefix + "Models.AbstractModel";

    private static readonly IReadOnlyDictionary<string, string> AdditionalTargets = new Dictionary<string, string>
    {
        ["Rooms.CombatRoom.OnCombatEnded"] = "combat_settlement",
        ["Rooms.CombatRoom.MarkPreFinished"] = "combat_settlement",
        ["Rooms.CombatRoom.StartCombat"] = "combat_activation",
        ["Rooms.CombatRoom.StartPreFinishedCombat"] = "combat_restore",
        ["Rooms.CombatRoom.OfferRoomEndRewards"] = "reward_eligibility",
        ["Rooms.CombatRoom.FromSerializable"] = "combat_restore",
        ["Rooms.CombatRoom.AddExtraReward"] = "reward_additions",
        ["Rewards.RewardsSet.WithRewardsFromRoom"] = "reward_eligibility",
        ["Rewards.RewardsSet.GenerateRewardsFor"] = "reward_gold",
        ["Rewards.RewardsSet.TryGenerateTutorialRewards"] = "reward_eligibility",
        ["Rewards.SpecialCardReward.SetCustomDescriptionEncounterSource"] = "reward_copy",
        ["Rewards.SpecialCardReward.get_Description"] = "reward_copy",
        ["Rewards.Reward.get_Description"] = "reward_copy",
        ["Commands.CreatureCmd.Escape"] = "escaped_enemy_gold",
        ["Models.Powers.SwipePower.Steal"] = "held_card_readout",
        ["Models.Powers.SwipePower.get_StolenCard"] = "held_card_readout",
    };

    internal static void Write(ModuleDefinition module)
    {
        var types = module.GetTypes().ToArray();
        var byName = types.ToDictionary(type => type.FullName, StringComparer.Ordinal);
        var encounter = byName[Encounter];
        var registry = byName[Prefix + "Models.AbstractModelSubtypes"];
        var registered = registry.Methods.Where(m => m.HasBody).SelectMany(m => m.Body.Instructions)
            .Where(i => i.OpCode == OpCodes.Ldtoken && i.Operand is TypeReference)
            .Select(i => byName[((TypeReference)i.Operand).FullName])
            .Where(type => Ancestors(type, byName).Any(parent => parent == encounter))
            .Distinct().ToArray();
        if (registered.Length != 98) throw new InvalidDataException("Unexpected EncounterModel registration count");
        var implementationTypes = types.Where(type => Ancestors(type, byName).Any(parent => parent == encounter)).ToArray();
        if (implementationTypes.Any(type => !type.IsAbstract && !registered.Contains(type)))
            throw new InvalidDataException("Unexpected nonregistered concrete EncounterModel");

        var output = new List<RuleRow>();
        var dispatch = new Dictionary<string, RuleRow>(StringComparer.Ordinal);
        foreach (var method in encounter.Methods)
        {
            var row = new RuleRow("base", Family(method.Name), method, null, null);
            output.Add(row);
            dispatch.Add(method.FullName, row);
        }
        foreach (var type in implementationTypes)
        foreach (var method in type.Methods.Where(m => m.IsVirtual && !m.IsNewSlot))
        {
            var original = Ancestors(type, byName).SelectMany(parent => parent.Methods)
                .First(baseMethod => baseMethod.IsVirtual && SameSignature(baseMethod, method));
            if (original.DeclaringType != encounter &&
                !(original.DeclaringType.FullName == Model && original.Name == "get_IsMock"))
                throw new InvalidDataException("Unreviewed inherited slot " + original.FullName);
            var row = new RuleRow("override", Family(original.Name), method, null, original);
            dispatch.Add(method.FullName, row);
            output.Add(row);
        }

        foreach (var type in types)
        foreach (var method in type.Methods.Where(m => m.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is not MethodReference called) continue;
            if (dispatch.TryGetValue(called.FullName, out var direct))
            {
                output.Add(new("reference", direct.Family, method, instruction.Offset, called));
            }
            else
            {
                var qualified = Short(called.DeclaringType.FullName) + "." + called.Name;
                if (AdditionalTargets.TryGetValue(qualified, out var family))
                    output.Add(new("anchor", family, method, instruction.Offset, called));
                else if (method.DeclaringType.FullName.StartsWith(Prefix + "Models.Monsters.ThievingHopper/<ThieveryMove>", StringComparison.Ordinal)
                    && called.DeclaringType.Name == "NCard" && called.Name is "Create" or "UpdateVisuals")
                    output.Add(new("anchor", "held_card_readout", method, instruction.Offset, called));
                else if (method.DeclaringType.FullName.StartsWith(Prefix + "Models.Events.BattlewornDummy/<Resume>", StringComparison.Ordinal)
                    && called.Name == "SetEventFinished")
                    output.Add(new("anchor", "event_result", method, instruction.Offset, called));
            }
        }

        Console.WriteLine("record\tfamily\tfull_type\tmethod\tmethod_token\til_offset\ttarget");
        foreach (var row in output.OrderBy(row => row.Record, StringComparer.Ordinal)
            .ThenBy(row => row.Family, StringComparer.Ordinal).ThenBy(row => row.Method.FullName, StringComparer.Ordinal)
            .ThenBy(row => row.Offset))
            Console.WriteLine(string.Join('\t', row.Record, row.Family, row.Method.DeclaringType.FullName,
                row.Method.FullName, row.Method.MetadataToken.ToUInt32().ToString("x8"),
                row.Offset?.ToString("x4") ?? "-", row.Target?.FullName ?? "-"));
    }

    private static IEnumerable<TypeDefinition> Ancestors(TypeDefinition type, Dictionary<string, TypeDefinition> byName)
    {
        for (var parent = type.BaseType; parent != null && byName.TryGetValue(parent.FullName, out var resolved); parent = resolved.BaseType)
            yield return resolved;
    }

    private static bool SameSignature(MethodDefinition left, MethodDefinition right) =>
        left.Name == right.Name && left.ReturnType.FullName == right.ReturnType.FullName &&
        left.Parameters.Select(p => p.ParameterType.FullName).SequenceEqual(right.Parameters.Select(p => p.ParameterType.FullName));

    private static string Short(string name) => name.StartsWith(Prefix, StringComparison.Ordinal) ? name[Prefix.Length..] : name;

    private static string Family(string name) => name switch
    {
        ".ctor" or "ToMutable" or "get_CanonicalInstance" or "set_CanonicalInstance" => "encounter_identity",
        "get_ShouldReceiveCombatHooks" => "hook_audience",
        "get_IsMock" => "test_entry",
        "get_RoomType" or "get_IsWeak" or "get_Tags" or "SharesTagsWith" => "generation_pool",
        "get_Rng" or "get_HaveMonstersBeenGenerated" or "get_MonstersWithSlots" or "GenerateMonstersWithSlots" or "GenerateMonsters" => "initial_composition",
        "get_AllPossibleMonsters" => "declared_species",
        "get_Slots" or "GetNextSlot" => "formation",
        "OnCreatureSpawned" or "get_SpawnedEnemies" => "spawned_species",
        "get_ShouldGiveRewards" => "reward_eligibility",
        "get_MinGoldReward" or "get_MaxGoldReward" or "CalculateGoldProportion" => "reward_gold",
        "get_CustomRewardDescription" => "reward_copy",
        "SaveCustomState" or "LoadCustomState" => "combat_restore",
        "get_Title" or "L10NLookup" or "GetLossMessageFor" => "encounter_readout",
        "get_BossNodePath" or "get_BossNodeSpineResource" or "get_MapNodeAssetPaths" => "boss_icon",
        "get_FullyCenterPlayers" or "GetCameraScaling" or "GetCameraOffset" or "get_HasScene" or "get_ScenePath" or "CreateScene" => "room_layout",
        "get_HasCustomBackground" or "CreateBackground" or "GetBackgroundAssets" or "CreateBackgroundAssetsForCustom"
            or "GetAssetPaths" or "get_ExtraAssetPaths" => "room_preload",
        "get_CustomBgm" or "get_AmbientSfx" or "get_HasBgm" or "get_HasAmbientSfx" => "room_audio",
        "DebugRandomizeRng" => "debug_entry",
        _ => throw new InvalidDataException("Unreviewed EncounterModel rule " + name),
    };

    private sealed record RuleRow(string Record, string Family, MethodDefinition Method, int? Offset, MethodReference? Target);
}
