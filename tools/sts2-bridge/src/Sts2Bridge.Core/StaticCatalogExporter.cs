using System.Collections;
using System.Reflection;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Bridge.Core;

/// <summary>Exports canonical static game data directly from sts2.dll ModelDb.</summary>
public static class StaticCatalogExporter
{
    public static Dictionary<string, object?> Export()
    {
        var models = ModelDb.All
            .OrderBy(m => m.Id.ToString(), StringComparer.Ordinal)
            .ToArray();

        var characters = new List<string>();
        var cards = new Dictionary<string, Dictionary<string, object?>>(StringComparer.Ordinal);
        var relics = new Dictionary<string, Dictionary<string, object?>>(StringComparer.Ordinal);
        var potions = new Dictionary<string, Dictionary<string, object?>>(StringComparer.Ordinal);
        var powers = new List<string>();
        var monsters = new List<string>();
        var events = new List<string>();

        foreach (var model in models)
        {
            var id = model.Id.ToString();
            switch (model)
            {
                case CharacterModel character:
                    if (character.IsPlayable)
                        characters.Add(id);
                    break;
                case CardModel card:
                    cards[id] = new Dictionary<string, object?>
                    {
                        ["card_type"] = card.Type.ToString(),
                        ["rarity"] = card.Rarity.ToString(),
                        ["target_type"] = card.TargetType.ToString(),
                        ["energy_cost"] = card.EnergyCost.Canonical,
                        ["x_cost"] = card.EnergyCost.CostsX,
                        ["star_cost"] = card.CanonicalStarCost,
                        ["stars_x"] = card.HasStarCostX,
                        ["keywords"] = card.CanonicalKeywords.Select(k => k.ToString()).OrderBy(x => x, StringComparer.Ordinal).ToArray(),
                        ["tags"] = ReadTags(card),
                        ["stats"] = ReadDynamicVars(card),
                    };
                    break;
                case RelicModel relic:
                    relics[id] = new Dictionary<string, object?>
                    {
                        ["rarity"] = relic.Rarity.ToString(),
                    };
                    break;
                case PotionModel potion:
                    potions[id] = new Dictionary<string, object?>
                    {
                        ["rarity"] = potion.Rarity.ToString(),
                        ["target_type"] = potion.TargetType.ToString(),
                        ["usage"] = potion.Usage.ToString(),
                    };
                    break;
                case PowerModel:
                    powers.Add(id);
                    break;
                case MonsterModel:
                    monsters.Add(id);
                    break;
                case EventModel:
                    events.Add(id);
                    break;
            }
        }

        return new Dictionary<string, object?>
        {
            ["type"] = "static_catalog",
            ["model_count"] = models.Length,
            ["characters"] = characters,
            ["cards"] = cards,
            ["relics"] = relics,
            ["potions"] = potions,
            ["powers"] = powers,
            ["monsters"] = monsters,
            ["events"] = events,
        };
    }

    private static string[] ReadTags(CardModel card)
    {
        var prop = card.GetType().GetProperty("CanonicalTags", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        if (prop?.GetValue(card) is IEnumerable seq)
        {
            var list = new List<string>();
            foreach (var item in seq)
            {
                if (item != null) list.Add(item.ToString()!);
            }
            list.Sort(StringComparer.Ordinal);
            return list.ToArray();
        }
        return [];
    }

    private static Dictionary<string, object?> ReadDynamicVars(CardModel card)
    {
        var stats = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (card.DynamicVars == null) return stats;
        foreach (var kv in card.DynamicVars.OrderBy(k => k.Key, StringComparer.Ordinal))
        {
            var val = kv.Value;
            if (val == null) continue;
            var baseProp = val.GetType().GetProperty("BaseValue", BindingFlags.Instance | BindingFlags.Public);
            if (baseProp?.GetValue(val) is decimal d)
            {
                stats[kv.Key] = decimal.Truncate(d) == d ? (long)d : (double)d;
            }
        }
        return stats;
    }
}
