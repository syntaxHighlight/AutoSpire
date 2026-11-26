using Mono.Cecil;

internal static class BlockedCombatIndex
{
    const string Core = "MegaCrit.Sts2.Core.";

    public static void Write(ModuleDefinition module)
    {
        var roots = new HashSet<(string Type, string Method)>
        {
            ("Commands.RelicCmd", "Obtain"),
            ("Commands.RelicCmd", "Replace"),
            ("Commands.RewardsCmd", "GenerateForRoomEnd"),
            ("Commands.RewardsCmd", "OfferCustom"),
            ("Commands.RewardsCmd", "OfferForRoomEnd"),
            ("Entities.Players.Player", "AddRelicInternal"),
            ("Models.EventModel", "EnterCombatWithoutExitingEvent"),
            ("Models.RelicModel", "AfterObtained"),
            ("Multiplayer.Game.EventCombatSynchronizer", "EnterCombat"),
            ("Nodes.Screens.CardSelection.NCardRewardSelectionScreen", "ShowScreen"),
            ("Rewards.CardReward", ".ctor"),
            ("Rewards.CardReward", "OnSelect"),
            ("Rewards.Reward", "OnSelect"),
            ("Rewards.Reward", "SelectUnsynchronized"),
            ("Rewards.RewardsSet", "Offer"),
            ("Rewards.RewardsSet", "WithRewardsFromRoom"),
            ("Rooms.CombatRoom", "AddExtraReward"),
            ("Rooms.CombatRoom", "OfferRoomEndRewards"),
            ("Rooms.CombatRoom", "StartPreFinishedCombat"),
            ("Runs.RunManager", "FinalizeStartingRelics"),
            ("Runs.RunManager", "ResumePreviousRoom"),
            ("TestSupport.ICardSelector", "GetSelectedCardReward"),
        };

        var rows = new List<string>();
        foreach (var type in module.GetTypes())
        foreach (var method in type.Methods.Where(method => method.HasBody))
        foreach (var instruction in method.Body.Instructions)
        {
            if (instruction.Operand is not MethodReference target
                || !target.DeclaringType.FullName.StartsWith(Core, StringComparison.Ordinal)) continue;
            var targetType = ShortName(target.DeclaringType.FullName);
            if (!roots.Contains((targetType, target.Name))) continue;
            rows.Add(string.Join('\t', targetType + "." + target.Name,
                $"{ShortName(method.FullName)}@{instruction.Offset:x4}", instruction.OpCode.Name,
                ShortName(target.FullName)));
        }
        foreach (var row in rows.Order(StringComparer.Ordinal))
            Console.WriteLine(row);
    }

    private static string ShortName(string value) => value.Replace(Core, "", StringComparison.Ordinal);
}
