using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Bridge.Core;

/// <summary>
/// Traverses ActMap once per export to build public map entities, relations,
/// lookahead DP/BFS summary (with optional WingedBoots charges), and legal next map points.
/// </summary>
internal static class MapGraphAnalyzer
{
    public static string MapNodeRef(MapCoord coord) =>
        $"{BridgeProtocolConstants.RefPrefix.Map}{coord.col}:{coord.row}";

    public static (List<MapPoint> Ordered, Dictionary<MapCoord, int> CoordToIndex) CollectOrderedMapPoints(ActMap map)
    {
        var ordered = new List<MapPoint>();
        var coordToIdx = new Dictionary<MapCoord, int>();

        void AddPoint(MapPoint? p)
        {
            if (p == null) return;
            if (!coordToIdx.ContainsKey(p.coord))
            {
                coordToIdx[p.coord] = ordered.Count;
                ordered.Add(p);
            }
        }

        AddPoint(map.StartingMapPoint);
        foreach (var pt in map.GetAllMapPoints())
            AddPoint(pt);
        AddPoint(map.BossMapPoint);
        AddPoint(map.SecondBossMapPoint);
        for (int i = 0; i < ordered.Count; i++)
        {
            foreach (var child in ordered[i].Children)
                AddPoint(child);
        }

        return (ordered, coordToIdx);
    }

    public static Dictionary<string, object?>? BuildMapPayload(RunState runState, Player player)
    {
        var map = runState.Map;
        if (map == null) return null;

        var mapEntities = new List<Dictionary<string, object?>>();
        var mapRelations = new List<object[]>();
        var curCoord = runState.CurrentMapCoord;
        var curPoint = curCoord.HasValue
            ? map.GetPoint(curCoord.Value)
            : map.StartingMapPoint;
        var visitedSet = runState.VisitedMapCoords != null
            ? new HashSet<MapCoord>(runState.VisitedMapCoords)
            : [];

        var (orderedPoints, coordToIdx) = CollectOrderedMapPoints(map);

        foreach (var pt in orderedPoints)
        {
            var nref = MapNodeRef(pt.coord);
            mapEntities.Add(new Dictionary<string, object?>
            {
                ["ref"] = nref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.MapNode,
                ["content_id"] = pt.PointType.ToString(),
                ["floor"] = pt.coord.row,
                ["col"] = pt.coord.col,
                ["current"] = curCoord.HasValue && curCoord.Value.Equals(pt.coord),
                ["visited"] = visitedSet.Contains(pt.coord),
            });
            foreach (var child in pt.Children)
            {
                mapRelations.Add([nref, MapNodeRef(child.coord), BridgeProtocolConstants.RelationKind.MapChild]);
            }
        }

        if (curPoint != null)
        {
            mapRelations.Add([BridgeProtocolConstants.RefPrefix.Player, MapNodeRef(curPoint.coord), BridgeProtocolConstants.RelationKind.MapOrigin]);
        }

        var bootsRemaining = 0;
        foreach (var relic in player.Relics)
        {
            if (relic is WingedBoots wb && !wb.IsUsedUp)
            {
                bootsRemaining = Math.Max(0, wb.DisplayAmount);
                break;
            }
        }

        var bossEnc = runState.Act?.BossEncounter?.Id.ToString();
        if (curPoint != null
            && map.BossMapPoint != null
            && curPoint.coord.Equals(map.BossMapPoint.coord)
            && runState.Act?.SecondBossEncounter != null)
        {
            bossEnc = runState.Act.SecondBossEncounter.Id.ToString();
        }

        var summary = BuildMapSummary(map, orderedPoints, coordToIdx, curCoord, bootsRemaining, bossEnc);
        if (summary != null)
        {
            mapEntities.Add(summary);
        }

        return new Dictionary<string, object?>
        {
            ["entities"] = mapEntities,
            ["relations"] = mapRelations,
        };
    }

    public static Dictionary<string, object?>? BuildMapSummary(
        ActMap map,
        MapCoord? curCoord,
        int bootsRemaining,
        string? bossEncounter = null)
    {
        var (ordered, coordToIdx) = CollectOrderedMapPoints(map);
        return BuildMapSummary(map, ordered, coordToIdx, curCoord, bootsRemaining, bossEncounter);
    }

    private static Dictionary<string, object?>? BuildMapSummary(
        ActMap map,
        List<MapPoint> ordered,
        Dictionary<MapCoord, int> coordToIdx,
        MapCoord? curCoord,
        int bootsRemaining,
        string? bossEncounter)
    {
        int n = ordered.Count;
        if (n == 0) return null;

        var startCoord = map.StartingMapPoint?.coord;
        var rowNodes = new Dictionary<int, List<int>>();
        var isGridLive = new bool[n];
        for (int u = 0; u < n; u++)
        {
            var pt = ordered[u];
            bool live = pt.PointType != MapPointType.Boss && (!startCoord.HasValue || !pt.coord.Equals(startCoord.Value));
            isGridLive[u] = live;
            if (live)
            {
                if (!rowNodes.TryGetValue(pt.coord.row, out var list))
                {
                    list = [];
                    rowNodes[pt.coord.row] = list;
                }
                list.Add(u);
            }
        }

        var children = new List<int>[n];
        var selfFlags = new int[n][];
        for (int u = 0; u < n; u++)
        {
            children[u] = [];
            foreach (var c in ordered[u].Children)
            {
                if (coordToIdx.TryGetValue(c.coord, out int v) && v != u && !children[u].Contains(v))
                    children[u].Add(v);
            }
            selfFlags[u] = ordered[u].PointType switch
            {
                MapPointType.Elite => [1, 0, 0, 0, 0],
                MapPointType.RestSite => [0, 1, 0, 0, 0],
                MapPointType.Shop => [0, 0, 1, 0, 0],
                MapPointType.Unknown => [0, 0, 0, 1, 0],
                MapPointType.Treasure => [0, 0, 0, 0, 1],
                _ => [0, 0, 0, 0, 0],
            };
        }

        bool CanFlyFrom(int u) => isGridLive[u] && rowNodes.ContainsKey(ordered[u].coord.row + 1);

        int boots = Math.Max(0, bootsRemaining);
        var rowDesc = Enumerable.Range(0, n)
            .OrderByDescending(u => ordered[u].coord.row)
            .ThenBy(u => u)
            .ToArray();

        var dpFloors = new int[boots + 1][];
        var dpMin = new int[boots + 1][][];
        var dpMax = new int[boots + 1][][];
        for (int b = 0; b <= boots; b++)
        {
            dpFloors[b] = new int[n];
            dpMin[b] = new int[n][];
            dpMax[b] = new int[n][];
            for (int u = 0; u < n; u++)
            {
                dpMin[b][u] = new int[5];
                dpMax[b][u] = new int[5];
            }
            foreach (int u in rowDesc)
            {
                int bestFloors = 0;
                var lo = new[] { int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue };
                var hi = new int[5];
                bool hasEdge = false;
                foreach (int v in children[u])
                {
                    hasEdge = true;
                    bestFloors = Math.Max(bestFloors, 1 + dpFloors[b][v]);
                    for (int k = 0; k < 5; k++)
                    {
                        lo[k] = Math.Min(lo[k], selfFlags[v][k] + dpMin[b][v][k]);
                        hi[k] = Math.Max(hi[k], selfFlags[v][k] + dpMax[b][v][k]);
                    }
                }
                if (b > 0 && CanFlyFrom(u) && rowNodes.TryGetValue(ordered[u].coord.row + 1, out var nextRow))
                {
                    foreach (int v in nextRow)
                    {
                        if (children[u].Contains(v)) continue;
                        hasEdge = true;
                        bestFloors = Math.Max(bestFloors, 1 + dpFloors[b - 1][v]);
                        for (int k = 0; k < 5; k++)
                        {
                            lo[k] = Math.Min(lo[k], selfFlags[v][k] + dpMin[b - 1][v][k]);
                            hi[k] = Math.Max(hi[k], selfFlags[v][k] + dpMax[b - 1][v][k]);
                        }
                    }
                }
                if (hasEdge)
                {
                    dpFloors[b][u] = bestFloors;
                    dpMin[b][u] = lo;
                    dpMax[b][u] = hi;
                }
            }
        }

        int? originIdx = null;
        if (curCoord.HasValue && coordToIdx.TryGetValue(curCoord.Value, out int ci))
            originIdx = ci;
        else if (startCoord.HasValue && coordToIdx.TryGetValue(startCoord.Value, out int si))
            originIdx = si;

        var firstHops = new List<(int Node, int RemBoots)>();
        if (originIdx.HasValue)
        {
            int o = originIdx.Value;
            foreach (int v in children[o])
                firstHops.Add((v, boots));
            if (boots > 0 && CanFlyFrom(o) && rowNodes.TryGetValue(ordered[o].coord.row + 1, out var nextRow))
            {
                foreach (int v in nextRow)
                {
                    if (!children[o].Contains(v))
                        firstHops.Add((v, boots - 1));
                }
            }
        }
        else if (rowNodes.Count > 0 && rowNodes.TryGetValue(rowNodes.Keys.Min(), out var firstRow))
        {
            foreach (int v in firstRow)
                firstHops.Add((v, boots));
        }

        int summaryFloors = 0;
        var summaryMin = new int[5];
        var summaryMax = new int[5];
        bool nextHasRest = false, nextHasElite = false, nextHasShop = false, nextHasEvent = false;
        int? floorsToNextRest = null;
        int? floorsToNextElite = null;

        var visitedState = new bool[n, boots + 1];
        var bfs = new Queue<(int Node, int RemBoots, int Dist)>();

        if (firstHops.Count > 0)
        {
            summaryMin = [int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue];
            foreach (var (v, rem) in firstHops)
            {
                switch (ordered[v].PointType)
                {
                    case MapPointType.RestSite: nextHasRest = true; break;
                    case MapPointType.Elite: nextHasElite = true; break;
                    case MapPointType.Shop: nextHasShop = true; break;
                    case MapPointType.Unknown: nextHasEvent = true; break;
                }
                summaryFloors = Math.Max(summaryFloors, 1 + dpFloors[rem][v]);
                for (int k = 0; k < 5; k++)
                {
                    summaryMin[k] = Math.Min(summaryMin[k], selfFlags[v][k] + dpMin[rem][v][k]);
                    summaryMax[k] = Math.Max(summaryMax[k], selfFlags[v][k] + dpMax[rem][v][k]);
                }
                if (!visitedState[v, rem])
                {
                    visitedState[v, rem] = true;
                    bfs.Enqueue((v, rem, 1));
                }
            }
        }
        else if (originIdx.HasValue)
        {
            int o = originIdx.Value;
            summaryFloors = dpFloors[boots][o];
            summaryMin = dpMin[boots][o];
            summaryMax = dpMax[boots][o];
        }

        while (bfs.Count > 0)
        {
            var (u, rem, dist) = bfs.Dequeue();
            if (!floorsToNextRest.HasValue && ordered[u].PointType == MapPointType.RestSite)
                floorsToNextRest = dist;
            if (!floorsToNextElite.HasValue && ordered[u].PointType == MapPointType.Elite)
                floorsToNextElite = dist;
            if (floorsToNextRest.HasValue && floorsToNextElite.HasValue)
                break;

            foreach (int v in children[u])
            {
                if (!visitedState[v, rem])
                {
                    visitedState[v, rem] = true;
                    bfs.Enqueue((v, rem, dist + 1));
                }
            }
            if (rem > 0 && CanFlyFrom(u) && rowNodes.TryGetValue(ordered[u].coord.row + 1, out var nextRow))
            {
                foreach (int v in nextRow)
                {
                    if (!visitedState[v, rem - 1])
                    {
                        visitedState[v, rem - 1] = true;
                        bfs.Enqueue((v, rem - 1, dist + 1));
                    }
                }
            }
        }

        var summary = new Dictionary<string, object?>
        {
            ["ref"] = BridgeProtocolConstants.RefPrefix.MapSummary,
            ["entity_type"] = BridgeProtocolConstants.EntityType.MapSummary,
            ["floors_to_boss"] = summaryFloors,
            ["min_elites"] = summaryMin[0],
            ["max_elites"] = summaryMax[0],
            ["min_rests"] = summaryMin[1],
            ["max_rests"] = summaryMax[1],
            ["min_shops"] = summaryMin[2],
            ["max_shops"] = summaryMax[2],
            ["min_events"] = summaryMin[3],
            ["max_events"] = summaryMax[3],
            ["min_treasures"] = summaryMin[4],
            ["max_treasures"] = summaryMax[4],
            ["next_has_rest"] = nextHasRest,
            ["next_has_elite"] = nextHasElite,
            ["next_has_shop"] = nextHasShop,
            ["next_has_event"] = nextHasEvent,
        };
        if (originIdx.HasValue)
            summary["floor"] = ordered[originIdx.Value].coord.row;
        if (floorsToNextRest.HasValue)
            summary["floors_to_next_rest"] = floorsToNextRest.Value;
        if (floorsToNextElite.HasValue)
            summary["floors_to_next_elite"] = floorsToNextElite.Value;
        if (!string.IsNullOrEmpty(bossEncounter))
            summary["encounter"] = bossEncounter;
        return summary;
    }

    public static IReadOnlyList<MapPoint> GetLegalNextMapPoints(
        ActMap map,
        MapCoord? curCoord,
        bool allowFreeTravel)
    {
        IEnumerable<MapPoint> nextPoints;
        if (curCoord.HasValue)
        {
            var pt = map.GetPoint(curCoord.Value);
            var children = pt != null ? pt.Children : [];
            if (allowFreeTravel)
            {
                var nextRow = map.GetPointsInRow(curCoord.Value.row + 1).ToList();
                if (nextRow.Count > 0)
                {
                    nextRow.Sort((a, b) => a.coord.col.CompareTo(b.coord.col));
                    return nextRow;
                }
            }
            nextPoints = children;
        }
        else if (map.StartingMapPoint is { Children.Count: > 0 } startPt)
        {
            nextPoints = startPt.Children;
        }
        else
        {
            nextPoints = map.GetPointsInRow(0);
        }

        var result = new List<MapPoint>();
        var seen = new HashSet<MapCoord>();
        foreach (var p in nextPoints)
        {
            if (seen.Add(p.coord))
                result.Add(p);
        }
        result.Sort((a, b) => a.coord.col.CompareTo(b.coord.col));
        return result;
    }
}
