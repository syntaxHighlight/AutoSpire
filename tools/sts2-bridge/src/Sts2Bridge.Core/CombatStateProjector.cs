using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;

namespace Sts2Bridge.Core;

internal readonly record struct CombatProjection(
    List<Creature> Enemies,
    List<(int Index, Creature Pet, string Ref)> AlivePets
);

/// <summary>
/// Projects live CombatState entities (enemies, intents, previous intents, powers, orbs,
/// pets/summons, and combat card piles) into public bridge entity/relation lists.
/// </summary>
internal static class CombatStateProjector
{
    public static CombatProjection EmitCombatEntities(
        CombatState combat,
        PlayerCombatState pcs,
        Creature playerCreature,
        List<Dictionary<string, object?>> entities,
        List<object[]> relations)
    {
        var enemies = (combat.HittableEnemies ?? combat.Enemies)
            .Where(e => e.IsAlive)
            .ToList();
        var alivePets = new List<(int Index, Creature Pet, string Ref)>();

        var intentTargets = combat.PlayerCreatures.Count > 0
            ? combat.PlayerCreatures
            : [playerCreature];

        for (int i = 0; i < enemies.Count; i++)
        {
            var enemy = enemies[i];
            var eref = $"{BridgeProtocolConstants.RefPrefix.Enemy}{i}";
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = eref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Enemy,
                ["content_id"] = enemy.Monster?.Id.ToString() ?? "MONSTER.UNKNOWN",
                ["hp"] = enemy.CurrentHp,
                ["max_hp"] = enemy.MaxHp,
                ["block"] = enemy.Block,
                ["position"] = i,
                ["known"] = true,
            });

            EmitPowers(entities, relations, eref, enemy.Powers);
            EmitCurrentIntents(entities, relations, eref, enemy, intentTargets);
            EmitPreviousIntents(entities, combat.RoundNumber, eref, enemy, intentTargets);
        }

        EmitPowers(entities, relations, BridgeProtocolConstants.RefPrefix.Player, playerCreature.Powers);
        EmitOrbs(entities, relations, pcs);
        EmitPets(entities, relations, pcs, alivePets);

        EmitPile(entities, pcs.Hand.Cards, "hand", "hand");
        EmitPile(entities, pcs.DrawPile.Cards, "draw", "draw_pile");
        EmitPile(entities, pcs.DiscardPile.Cards, "discard", "discard_pile");
        EmitPile(entities, pcs.ExhaustPile.Cards, "exhaust", "exhaust_pile");

        return new CombatProjection(enemies, alivePets);
    }

    public static Dictionary<string, object?> CardToDict(CardModel card, string cardRef, string zone)
    {
        var dict = new Dictionary<string, object?>
        {
            ["ref"] = cardRef,
            ["entity_type"] = BridgeProtocolConstants.EntityType.Card,
            ["content_id"] = card.Id.ToString(),
            ["zone"] = zone,
            ["card_type"] = card.Type.ToString(),
            ["target_type"] = card.TargetType.ToString(),
            ["cost"] = card.EnergyCost.GetWithModifiers(CostModifiers.All),
            ["x_cost"] = card.EnergyCost.CostsX,
            ["upgraded"] = card.IsUpgraded,
            ["upgrade_level"] = card.CurrentUpgradeLevel,
            ["playable"] = zone == "hand" && card.CanPlay(),
        };
        var stats = DynamicVarsReader.ReadCardStats(card);
        if (stats.Count > 0)
            dict["stats"] = stats;
        return dict;
    }

    private static void EmitCurrentIntents(
        List<Dictionary<string, object?>> entities,
        List<object[]> relations,
        string enemyRef,
        Creature enemy,
        IEnumerable<Creature> intentTargets)
    {
        var intents = enemy.Monster?.NextMove?.Intents;
        if (intents == null) return;

        for (int ii = 0; ii < intents.Count; ii++)
        {
            var intent = intents[ii];
            var iref = $"{BridgeProtocolConstants.RefPrefix.Intent}{enemyRef}:{ii}";
            var intentDict = new Dictionary<string, object?>
            {
                ["ref"] = iref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Intent,
                ["intent"] = intent.IntentType.ToString(),
                ["position"] = ii,
            };
            AppendAttackDamage(intentDict, intent, intentTargets, enemy);
            entities.Add(intentDict);
            relations.Add([enemyRef, iref, BridgeProtocolConstants.RelationKind.Intent]);
        }
    }

    /// <summary>
    /// Emits up to 3 recent executed enemy turns from public MoveStateMachine.StateLog
    /// (C# logs NextMove upon rolling; also caps by completed turns = RoundNumber - 1
    /// so a stunned/forced SetMoveImmediate never exposes the current unexecuted roll).
    /// </summary>
    private static void EmitPreviousIntents(
        List<Dictionary<string, object?>> entities,
        int roundNumber,
        string enemyRef,
        Creature enemy,
        IEnumerable<Creature> intentTargets)
    {
        var stateLog = enemy.Monster?.MoveStateMachine?.StateLog;
        int emittedPrev = 0;
        if (stateLog != null && stateLog.Count > 0)
        {
            var nextMove = enemy.Monster?.NextMove;
            var pastMoves = new List<MoveState>();
            for (int li = 0; li < stateLog.Count; li++)
            {
                if (stateLog[li] is MoveState ms)
                    pastMoves.Add(ms);
            }
            if (pastMoves.Count > 0 && nextMove != null && ReferenceEquals(pastMoves[^1], nextMove))
            {
                pastMoves.RemoveAt(pastMoves.Count - 1);
            }
            int maxCompletedTurns = Math.Max(0, roundNumber - 1);
            if (pastMoves.Count > maxCompletedTurns)
            {
                pastMoves.RemoveRange(maxCompletedTurns, pastMoves.Count - maxCompletedTurns);
            }
            int turnsAgo = 0;
            for (int mi = pastMoves.Count - 1; mi >= 0 && turnsAgo < 3; mi--, turnsAgo++)
            {
                var moveIntents = pastMoves[mi].Intents;
                if (moveIntents == null) continue;
                for (int ii = 0; ii < moveIntents.Count; ii++)
                {
                    var intent = moveIntents[ii];
                    var prevDict = new Dictionary<string, object?>
                    {
                        ["entity_type"] = BridgeProtocolConstants.EntityType.PreviousIntent,
                        ["owner_ref"] = enemyRef,
                        ["known"] = true,
                        ["applicable"] = true,
                        ["position"] = turnsAgo,
                        ["intent"] = intent.IntentType.ToString(),
                    };
                    AppendAttackDamage(prevDict, intent, intentTargets, enemy);
                    entities.Add(prevDict);
                    emittedPrev++;
                }
            }
        }

        if (emittedPrev == 0)
        {
            entities.Add(new Dictionary<string, object?>
            {
                ["entity_type"] = BridgeProtocolConstants.EntityType.PreviousIntent,
                ["owner_ref"] = enemyRef,
                ["known"] = true,
                ["applicable"] = false,
            });
        }
    }

    private static void AppendAttackDamage(
        Dictionary<string, object?> intentDict,
        AbstractIntent intent,
        IEnumerable<Creature> intentTargets,
        Creature enemy)
    {
        if (intent is not AttackIntent attackIntent)
            return;

        try
        {
            var single = attackIntent.GetSingleDamage(intentTargets, enemy);
            var hits = Math.Max(1, attackIntent.Repeats);
            var total = attackIntent.GetTotalDamage(intentTargets, enemy);
            intentDict["damage"] = single;
            intentDict["hits"] = hits;
            intentDict["total_damage"] = total;
        }
        catch (Exception)
        {
            // Leave numeric damage absent if dynamic calculation fails.
        }
    }

    private static void EmitOrbs(
        List<Dictionary<string, object?>> entities,
        List<object[]> relations,
        PlayerCombatState pcs)
    {
        if (pcs.OrbQueue == null || (pcs.OrbQueue.Capacity <= 0 && pcs.OrbQueue.Orbs.Count <= 0))
            return;

        entities.Add(new Dictionary<string, object?>
        {
            ["ref"] = BridgeProtocolConstants.RefPrefix.OrbSlots,
            ["entity_type"] = BridgeProtocolConstants.EntityType.OrbSlots,
            ["capacity"] = pcs.OrbQueue.Capacity,
            ["count"] = pcs.OrbQueue.Orbs.Count,
        });
        for (int oi = 0; oi < pcs.OrbQueue.Orbs.Count; oi++)
        {
            var orb = pcs.OrbQueue.Orbs[oi];
            var oref = $"{BridgeProtocolConstants.RefPrefix.Orb}{oi}";
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = oref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Orb,
                ["content_id"] = orb.Id.ToString(),
                ["position"] = oi,
                ["stats"] = new Dictionary<string, object?>
                {
                    ["passive"] = (double)orb.PassiveVal,
                    ["evoke"] = (double)orb.EvokeVal,
                },
            });
            relations.Add([BridgeProtocolConstants.RefPrefix.Player, oref, BridgeProtocolConstants.RelationKind.Orb]);
        }
    }

    private static void EmitPets(
        List<Dictionary<string, object?>> entities,
        List<object[]> relations,
        PlayerCombatState pcs,
        List<(int Index, Creature Pet, string Ref)> alivePets)
    {
        if (pcs.Pets == null) return;

        for (int pi = 0; pi < pcs.Pets.Count; pi++)
        {
            var pet = pcs.Pets[pi];
            if (!pet.IsAlive) continue;
            var petRef = $"{BridgeProtocolConstants.RefPrefix.Pet}{pi}";
            alivePets.Add((pi, pet, petRef));
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = petRef,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Summon,
                ["content_id"] = pet.Monster?.Id.ToString() ?? "MONSTER.OSTY",
                ["hp"] = pet.CurrentHp,
                ["max_hp"] = pet.MaxHp,
                ["block"] = pet.Block,
                ["position"] = pi,
                ["known"] = true,
            });
            relations.Add([BridgeProtocolConstants.RefPrefix.Player, petRef, BridgeProtocolConstants.RelationKind.Pet]);
            EmitPowers(entities, relations, petRef, pet.Powers);
        }
    }

    private static void EmitPowers(
        List<Dictionary<string, object?>> entities,
        List<object[]> relations,
        string ownerRef,
        IReadOnlyList<PowerModel> powers)
    {
        for (int idx = 0; idx < powers.Count; idx++)
        {
            var p = powers[idx];
            var pref = $"{BridgeProtocolConstants.RefPrefix.Power}{ownerRef}:{p.Id}:{idx}";
            entities.Add(new Dictionary<string, object?>
            {
                ["ref"] = pref,
                ["entity_type"] = BridgeProtocolConstants.EntityType.Power,
                ["content_id"] = p.Id.ToString(),
                ["stacks"] = p.Amount,
            });
            relations.Add([ownerRef, pref, BridgeProtocolConstants.RelationKind.Power]);
        }
    }

    private static void EmitPile(
        List<Dictionary<string, object?>> entities,
        IReadOnlyList<CardModel> cards,
        string prefix,
        string zone)
    {
        for (int i = 0; i < cards.Count; i++)
        {
            entities.Add(CardToDict(cards[i], $"{prefix}:{i}", zone));
        }
    }
}
