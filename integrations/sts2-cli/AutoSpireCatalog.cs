using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

public partial class RunSimulator
{
    public Dictionary<string, object?> ObservationCatalog()
    {
        if (_runState == null) return Error("Start a run before reading the initialized model catalogue");
        var categories = new Dictionary<string, HashSet<string>>();
        void Add(string field, string value)
        {
            if (!categories.ContainsKey(field)) categories[field] = new();
            categories[field].Add(value);
        }
        var models = ModelDb.All.OrderBy(m => m.Id.ToString()).ToList();
        foreach (var model in models)
        {
            var id = model.Id.ToString();
            switch (model)
            {
                case CardModel card:
                    Add("card:kind", id); Add("choice:kind", id);
                    Add("card:card_type", card.Type.ToString()); Add("card:rarity", card.Rarity.ToString());
                    Add("card:target_type", card.TargetType.ToString());
                    foreach (var variable in card.DynamicVars.Values) Add("attribute:kind", variable.Name.ToLowerInvariant());
                    break;
                case RelicModel relic:
                    Add("relic:kind", id); Add("choice:kind", id); Add("reward:model_id", id);
                    foreach (var variable in relic.DynamicVars.Values) Add("attribute:kind", variable.Name.ToLowerInvariant());
                    break;
                case PotionModel potion:
                    Add("potion:kind", id); Add("choice:kind", id); Add("reward:model_id", id);
                    Add("potion:target_type", potion.TargetType.ToString()); Add("potion:usage", potion.Usage.ToString());
                    foreach (var variable in potion.DynamicVars.Values) Add("attribute:kind", variable.Name.ToLowerInvariant());
                    break;
                case PowerModel power:
                    Add("power:kind", id); Add("power:stack_type", power.StackType.ToString());
                    foreach (var variable in power.DynamicVars.Values) Add("attribute:kind", variable.Name.ToLowerInvariant());
                    break;
                case MonsterModel: Add("enemy:kind", id); Add("pet:kind", id); break;
                case CharacterModel: Add("player:kind", id); break;
                case OrbModel: Add("orb:kind", id); break;
                case EnchantmentModel or AfflictionModel: Add("card_effect:kind", id); break;
                case EncounterModel: Add("context:boss", id); break;
            }
        }
        Add("reward:model_id", "none");
        foreach (var kind in new[] { "gold", "potion", "relic", "card" }) Add("reward:kind", kind);
        foreach (var keyword in Enum.GetNames<MegaCrit.Sts2.Core.Entities.Cards.CardKeyword>()) Add("attribute:kind", keyword);
        return new()
        {
            ["type"] = "catalog", ["schema"] = "autospire-catalog-v1", ["game_build"] = "24724944",
            ["categories"] = categories.ToDictionary(kv => kv.Key, kv => kv.Value.OrderBy(v => v).ToArray()),
            ["model_ids"] = models.Select(m => m.Id.ToString()).ToArray(),
            ["scope"] = "registered model IDs and canonical categorical attributes; runtime event option keys must additionally come from observations",
        };
    }
}
