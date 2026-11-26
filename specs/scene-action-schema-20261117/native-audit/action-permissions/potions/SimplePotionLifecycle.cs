using Mono.Cecil;

internal static class SimplePotionLifecycle
{
    private const string Core = "MegaCrit.Sts2.Core.";

    private static readonly HashSet<string> Selected = new(StringComparer.Ordinal)
    {
        "BlockPotion", "EnergyPotion", "FruitJuice", "MockDiscardAndAddShivsPotion",
    };

    private static readonly HashSet<string> Hooks = new(StringComparer.Ordinal)
    {
        "BeforeBlockGained", "AfterBlockGained", "AfterModifyingBlockAmount",
        "ModifyBlockAdditive", "ModifyBlockMultiplicative", "ModifyEnergyGain", "AfterModifyingEnergyGain",
        "BeforePotionUsed", "AfterPotionUsed", "AfterPotionDiscarded", "AfterPotionProcured", "ShouldProcurePotion",
        "AfterCurrentHpChanged",
    };

    private static readonly HashSet<string> EffectRoots = new(StringComparer.Ordinal)
    {
        Core + "Commands.CreatureCmd", Core + "Commands.PlayerCmd", Core + "Commands.CardCmd",
        Core + "Commands.CardSelectCmd", Core + "Models.Cards.Shiv", Core + "HoverTips.HoverTipFactory",
        Core + "Localization.DynamicVars.BlockVar", Core + "Localization.DynamicVars.EnergyVar",
        Core + "Localization.DynamicVars.MaxHpVar", Core + "Localization.DynamicVars.CardsVar",
        Core + "Localization.DynamicVars.DynamicVar",
    };

    private static readonly HashSet<string> ContextPowers = new(StringComparer.Ordinal)
    {
        Core + "Models.Powers.NoEnergyGainPower", Core + "Models.Powers.ShadowmeldPower",
    };

    internal static void Write(TypeDefinition[] potions, MethodDefinition[] methods)
    {
        var models = potions.Where(type => Selected.Contains(type.Name)).ToArray();
        if (models.Length != Selected.Count) throw new InvalidDataException("Unresolved selected potion type");
        var names = models.Select(type => type.FullName).ToHashSet(StringComparer.Ordinal);
        Console.WriteLine("kind\tsource\ttoken\toffset\toperand");
        foreach (var type in models)
        foreach (var method in type.Methods.Where(method => method.Name != ".ctor"))
            Row("declaration", method, "-", method.IsVirtual && !method.IsNewSlot ? "override" : "direct");

        foreach (var method in methods.OrderBy(method => method.FullName, StringComparer.Ordinal))
        {
            if (method.IsVirtual && !method.IsNewSlot && Hooks.Contains(method.Name))
                Row("hook_override", method, "-", method.Name);

            var owner = method.DeclaringType;
            while (owner.DeclaringType != null) owner = owner.DeclaringType;
            foreach (var instruction in method.Body.Instructions)
            {
                var offset = instruction.Offset.ToString("x4");
                switch (instruction.Operand)
                {
                    case MethodReference target when names.Contains(owner.FullName) && EffectRoots.Contains(target.DeclaringType.FullName):
                        Row("effect", method, offset, target.FullName);
                        break;
                    case MethodReference target when target.DeclaringType.FullName == Core + "Factories.PotionFactory":
                        Row("factory", method, offset, target.FullName);
                        break;
                    case MethodReference target when ContainsType(target, ContextPowers):
                        Row("context_power", method, offset, target.FullName);
                        break;
                    case TypeReference target when ContainsType(target, ContextPowers):
                        Row("context_power", method, offset, target.FullName);
                        break;
                    case MethodReference target when ContainsType(target, names):
                        Row("type_operand", method, offset, target.FullName);
                        break;
                    case FieldReference target when ContainsType(target.DeclaringType, names) || ContainsType(target.FieldType, names):
                        Row("type_operand", method, offset, target.FullName);
                        break;
                    case TypeReference target when ContainsType(target, names):
                        Row("type_operand", method, offset, target.FullName);
                        break;
                    case string literal when literal is "BLOCK_POTION" or "ENERGY_POTION" or "FRUIT_JUICE" or "MOCK_DISCARD_AND_ADD_SHIVS_POTION"
                        or "POTION.BLOCK_POTION" or "POTION.ENERGY_POTION" or "POTION.FRUIT_JUICE" or "POTION.MOCK_DISCARD_AND_ADD_SHIVS_POTION":
                        Row("id_operand", method, offset, literal);
                        break;
                }
            }
        }

    }

    private static bool ContainsType(MethodReference method, HashSet<string> names) =>
        (method is GenericInstanceMethod generic && generic.GenericArguments.Any(type => ContainsType(type, names)))
        || ContainsType(method.DeclaringType, names) || ContainsType(method.ReturnType, names)
        || method.Parameters.Any(parameter => ContainsType(parameter.ParameterType, names));

    private static bool ContainsType(TypeReference type, HashSet<string> names) =>
        names.Contains(type.FullName)
        || type is GenericInstanceType generic && generic.GenericArguments.Any(argument => ContainsType(argument, names))
        || type is TypeSpecification specification && ContainsType(specification.ElementType, names);

    private static void Row(string kind, MethodDefinition method, string offset, string target) =>
        Console.WriteLine(string.Join('\t', kind, Short(method.FullName),
            method.MetadataToken.ToUInt32().ToString("x8"), offset, Short(target)));

    private static string Short(string name) => name.Replace(Core, "", StringComparison.Ordinal);
}
