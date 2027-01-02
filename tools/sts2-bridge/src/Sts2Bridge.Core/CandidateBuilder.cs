using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Bridge.Core;

/// <summary>
/// Builds legal CandidateAction lists strictly matching the classified actionable phase.
/// </summary>
internal static class CandidateBuilder
{
    public static (List<CandidateAction> Candidates, bool Paused, string? PauseReason) Build(
        PhaseClassification classification,
        RunState runState,
        Player player,
        Creature playerCreature,
        CombatState? combat,
        PlayerCombatState? pcs,
        List<Creature> enemies,
        List<(int Index, Creature Pet, string Ref)> alivePets,
        EventModel? activeEvent)
    {
        var candidates = new List<CandidateAction>();
        var paused = classification.Paused;
        var pauseReason = classification.PauseReason;

        switch (classification.Kind)
        {
            case ExportPhaseKind.Combat when combat != null && pcs != null:
                EmitCombatCardCandidates(candidates, pcs, playerCreature, enemies, alivePets);
                candidates.Add(new CandidateAction(
                    Index: candidates.Count,
                    Kind: BridgeProtocolConstants.ActionKind.EndTurn,
                    Label: "End Turn"
                ));
                EmitPotionCandidates(candidates, player, playerCreature, enemies, inCombat: true);
                break;

            case ExportPhaseKind.Event when activeEvent != null:
                for (int oi = 0; oi < activeEvent.CurrentOptions.Count; oi++)
                {
                    var opt = activeEvent.CurrentOptions[oi];
                    if (opt.IsLocked) continue;
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: BridgeProtocolConstants.ActionKind.ChooseEventOption,
                        Label: $"Event option {oi}: {opt.TextKey}",
                        SourceRef: $"{BridgeProtocolConstants.RefPrefix.Option}{oi}",
                        OptionIndex: oi
                    ));
                }
                EmitPotionCandidates(candidates, player, playerCreature, enemies, inCombat: false);
                break;

            case ExportPhaseKind.Map:
                EmitMapMoveCandidates(candidates, runState);
                if (candidates.Count == 0)
                {
                    paused = true;
                    pauseReason = "no_reachable_map_nodes";
                }
                else
                {
                    EmitPotionCandidates(candidates, player, playerCreature, enemies, inCombat: false);
                }
                break;

            case ExportPhaseKind.Terminal:
            case ExportPhaseKind.Paused:
                break;
        }

        return (candidates, paused, pauseReason);
    }

    private static void EmitCombatCardCandidates(
        List<CandidateAction> candidates,
        PlayerCombatState pcs,
        Creature playerCreature,
        List<Creature> enemies,
        List<(int Index, Creature Pet, string Ref)> alivePets)
    {
        for (int i = 0; i < pcs.Hand.Cards.Count; i++)
        {
            var card = pcs.Hand.Cards[i];
            if (!card.CanPlay()) continue;
            var cref = $"{BridgeProtocolConstants.RefPrefix.Hand}{i}";
            var cardId = card.Id.ToString();
            switch (card.TargetType)
            {
                case TargetType.AnyEnemy:
                    for (int ei = 0; ei < enemies.Count; ei++)
                    {
                        var enemy = enemies[ei];
                        if (!card.CanPlayTargeting(enemy)) continue;
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: BridgeProtocolConstants.ActionKind.PlayCard,
                            Label: $"Play {cardId} -> {enemy.Monster?.Id}",
                            SourceRef: cref,
                            TargetRef: $"{BridgeProtocolConstants.RefPrefix.Enemy}{ei}",
                            CardId: cardId,
                            TargetId: enemy.Monster?.Id.ToString(),
                            OptionIndex: i
                        ));
                    }
                    break;
                case TargetType.Osty:
                    foreach (var (_, pet, petRef) in alivePets)
                    {
                        if (!card.CanPlayTargeting(pet)) continue;
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: BridgeProtocolConstants.ActionKind.PlayCard,
                            Label: $"Play {cardId} -> {pet.Monster?.Id.ToString() ?? petRef}",
                            SourceRef: cref,
                            TargetRef: petRef,
                            CardId: cardId,
                            TargetId: pet.Monster?.Id.ToString(),
                            OptionIndex: i
                        ));
                    }
                    break;
                case TargetType.AnyAlly:
                    if (card.CanPlayTargeting(playerCreature))
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: BridgeProtocolConstants.ActionKind.PlayCard,
                            Label: $"Play {cardId} -> player",
                            SourceRef: cref,
                            TargetRef: BridgeProtocolConstants.RefPrefix.Player,
                            CardId: cardId,
                            OptionIndex: i
                        ));
                    }
                    foreach (var (_, pet, petRef) in alivePets)
                    {
                        if (!card.CanPlayTargeting(pet)) continue;
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: BridgeProtocolConstants.ActionKind.PlayCard,
                            Label: $"Play {cardId} -> {pet.Monster?.Id.ToString() ?? petRef}",
                            SourceRef: cref,
                            TargetRef: petRef,
                            CardId: cardId,
                            TargetId: pet.Monster?.Id.ToString(),
                            OptionIndex: i
                        ));
                    }
                    break;
                case TargetType.AnyPlayer:
                    if (card.CanPlayTargeting(playerCreature))
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: BridgeProtocolConstants.ActionKind.PlayCard,
                            Label: $"Play {cardId} -> player",
                            SourceRef: cref,
                            TargetRef: BridgeProtocolConstants.RefPrefix.Player,
                            CardId: cardId,
                            OptionIndex: i
                        ));
                    }
                    break;
                default:
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: BridgeProtocolConstants.ActionKind.PlayCard,
                        Label: $"Play {cardId}",
                        SourceRef: cref,
                        CardId: cardId,
                        OptionIndex: i
                    ));
                    break;
            }
        }
    }

    private static void EmitPotionCandidates(
        List<CandidateAction> candidates,
        Player player,
        Creature playerCreature,
        List<Creature> enemies,
        bool inCombat)
    {
        for (int i = 0; i < player.PotionSlots.Count; i++)
        {
            var pot = player.PotionSlots[i];
            if (pot == null || pot.IsQueued) continue;
            var pref = $"{BridgeProtocolConstants.RefPrefix.Potion}{i}";
            var potId = pot.Id.ToString();

            var canUseNow = !RunManager.Instance.IsPotionUseLocked &&
                pot.PassesCustomUsabilityCheck &&
                (pot.Usage == PotionUsage.AnyTime || (inCombat && pot.Usage == PotionUsage.CombatOnly));

            if (canUseNow)
            {
                if (pot.TargetType == TargetType.AnyEnemy)
                {
                    if (inCombat)
                    {
                        for (int ei = 0; ei < enemies.Count; ei++)
                        {
                            var enemy = enemies[ei];
                            if (!pot.IsValidTarget(enemy)) continue;
                            candidates.Add(new CandidateAction(
                                Index: candidates.Count,
                                Kind: BridgeProtocolConstants.ActionKind.UsePotion,
                                Label: $"Use {potId} -> {enemy.Monster?.Id}",
                                SourceRef: pref,
                                TargetRef: $"{BridgeProtocolConstants.RefPrefix.Enemy}{ei}",
                                CardId: potId,
                                TargetId: enemy.Monster?.Id.ToString(),
                                PotionSlot: i
                            ));
                        }
                    }
                }
                else if (pot.TargetType is TargetType.AnyPlayer or TargetType.AnyAlly or TargetType.Self)
                {
                    if (pot.IsValidTarget(playerCreature))
                    {
                        candidates.Add(new CandidateAction(
                            Index: candidates.Count,
                            Kind: BridgeProtocolConstants.ActionKind.UsePotion,
                            Label: $"Use {potId}",
                            SourceRef: pref,
                            TargetRef: BridgeProtocolConstants.RefPrefix.Player,
                            CardId: potId,
                            PotionSlot: i
                        ));
                    }
                }
                else
                {
                    candidates.Add(new CandidateAction(
                        Index: candidates.Count,
                        Kind: BridgeProtocolConstants.ActionKind.UsePotion,
                        Label: $"Use {potId}",
                        SourceRef: pref,
                        CardId: potId,
                        PotionSlot: i
                    ));
                }
            }

            candidates.Add(new CandidateAction(
                Index: candidates.Count,
                Kind: BridgeProtocolConstants.ActionKind.DiscardPotion,
                Label: $"Discard {potId}",
                SourceRef: pref,
                CardId: potId,
                PotionSlot: i
            ));
        }
    }

    private static void EmitMapMoveCandidates(List<CandidateAction> candidates, RunState runState)
    {
        if (runState.Map == null) return;
        var allowFreeTravel = false;
        try
        {
            allowFreeTravel = Hook.ShouldAllowFreeTravel(runState);
        }
        catch (Exception)
        {
            allowFreeTravel = false;
        }
        var nextPoints = MapGraphAnalyzer.GetLegalNextMapPoints(runState.Map, runState.CurrentMapCoord, allowFreeTravel);

        foreach (var next in nextPoints)
        {
            var nref = MapGraphAnalyzer.MapNodeRef(next.coord);
            candidates.Add(new CandidateAction(
                Index: candidates.Count,
                Kind: BridgeProtocolConstants.ActionKind.MoveToNode,
                Label: $"Map ({next.coord.col},{next.coord.row}) {next.PointType}",
                SourceRef: nref,
                Coord: [next.coord.col, next.coord.row]
            ));
        }
    }
}
