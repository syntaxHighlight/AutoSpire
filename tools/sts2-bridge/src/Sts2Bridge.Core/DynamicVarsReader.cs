using System.Collections.Concurrent;
using System.Reflection;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Bridge.Core;

/// <summary>
/// Extracts numeric BaseValue stats from STS2 card DynamicVars with per-type reflection caching.
/// Shared by PublicStateExporter (per-frame) and StaticCatalogExporter (one-shot catalog).
/// </summary>
internal static class DynamicVarsReader
{
    private static readonly ConcurrentDictionary<Type, PropertyInfo?> BaseValuePropertyCache = new();

    public static Dictionary<string, object?> ReadCardStats(CardModel card)
    {
        var stats = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (card.DynamicVars == null) return stats;
        foreach (var kv in card.DynamicVars.OrderBy(k => k.Key, StringComparer.Ordinal))
        {
            var val = kv.Value;
            if (val == null) continue;
            var baseProp = BaseValuePropertyCache.GetOrAdd(
                val.GetType(),
                static type => type.GetProperty("BaseValue", BindingFlags.Instance | BindingFlags.Public));
            if (baseProp?.GetValue(val) is decimal d)
            {
                stats[kv.Key] = decimal.Truncate(d) == d ? (long)d : (double)d;
            }
        }
        return stats;
    }
}
