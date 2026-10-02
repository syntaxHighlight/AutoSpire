"""Apply the checked-in observation extension to the pinned, local engine copy."""

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = args.engine / "src/Sts2Headless"
    changes = {
        "RunSimulator.cs": ("public class RunSimulator", "public partial class RunSimulator"),
        "Program.cs": (
            "                WriteLine(result);",
            "                sim.AddAutoSpireObservation(result);\n                WriteLine(result);",
        ),
    }
    # Check every anchor before writing any file; repeated application is idempotent.
    prepared = {}
    for name, (old, new) in changes.items():
        path = target / name
        content = path.read_text()
        if new in content:
            prepared[path] = content
        elif content.count(old) == 1:
            prepared[path] = content.replace(old, new)
        else:
            raise ValueError(f"Unsupported engine source: {name}")
    simulator = target / "RunSimulator.cs"
    program = target / "Program.cs"
    old_action = "                return sim.ExecuteAction(action, actionArgs);"
    new_action = "                sim.NoteObservationAction(action, actionArgs);\n                return sim.ExecuteObservationAction(action, actionArgs);"
    if new_action not in prepared[program]:
        previous_action = (
            "                sim.NoteObservationAction(action, actionArgs);\n" + old_action
        )
        if previous_action in prepared[program]:
            prepared[program] = prepared[program].replace(previous_action, old_action)
        if prepared[program].count(old_action) != 1:
            raise ValueError("Unsupported action dispatch code")
        prepared[program] = prepared[program].replace(old_action, new_action)
    debug_anchor = '            case "get_map":'
    debug_dispatch = '            case "autospire_debug_obtain_relic":\n                return sim.DebugObservationObtainRelic(cmd.GetProperty("relic").GetString()!);\n\n'
    catalog_dispatch = '            case "autospire_catalog":\n                return sim.ObservationCatalog();\n\n'
    reward_dispatch = '            case "autospire_debug_rewards":\n                return sim.DebugObservationRewards(cmd.GetProperty("gold").GetInt32(), cmd.GetProperty("potion").GetString()!, cmd.GetProperty("relic").GetString()!);\n\n'
    if prepared[program].count(debug_anchor) != 1:
        raise ValueError("Unsupported extra dispatch anchor")
    prepared[program] = (
        prepared[program]
        .replace(debug_dispatch, "")
        .replace(catalog_dispatch, "")
        .replace(reward_dispatch, "")
    )
    prepared[program] = prepared[program].replace(
        debug_anchor, debug_dispatch + catalog_dispatch + reward_dispatch + debug_anchor
    )
    corrections = [
        (
            "if (model != null) list.Add(model.ToMutable());",
            "if (model != null) { var relic = model.ToMutable(); relic.Owner = player; list.Add(relic); }",
        ),
        (
            'Log($"Bundle selection: pack {idx}");',
            'if (idx < 0 || idx >= _pendingBundles.Count) return Error("Invalid bundle index");\n        Log($"Bundle selection: pack {idx}");',
        ),
        (
            "return CardRewardState(player, _runState.CurrentRoom as CombatRoom);",
            "return AutoSpireCardRewardState(player);",
        ),
        (
            "private ManualResetEventSlim? _rewardWait;",
            "private readonly HashSet<CardRewardAlternative> _usedRewardRerolls = new();\n        public IReadOnlyList<CardRewardAlternative>? PendingRewardAlternatives { get; private set; }\n        private ManualResetEventSlim? _rewardWait;",
        ),
        (
            "PendingRewardCards = options.ToList();",
            "alternatives = alternatives.Where(a => !_usedRewardRerolls.Contains(a)).ToArray();\n            PendingRewardAlternatives = alternatives;\n            PendingRewardCards = options.ToList();",
        ),
        (
            "return default;  // Skip (card=null, alternative=null)",
            'if (choice >= options.Count && choice < options.Count + alternatives.Count)\n                {\n                var selectedAlternative = alternatives[choice - options.Count];\n                if (selectedAlternative.OptionId.Equals("REROLL", StringComparison.OrdinalIgnoreCase)) _usedRewardRerolls.Add(selectedAlternative);\n                return new MegaCrit.Sts2.Core.TestSupport.CardRewardSelection { alternative = selectedAlternative };\n            }\n            throw new InvalidOperationException("Reward selection timed out or returned an invalid choice");',
        ),
        (
            "potionTargetType == TargetType.Self || potionTargetType == TargetType.TargetedNoCreature",
            "potionTargetType == TargetType.Self || potionTargetType == TargetType.AnyPlayer || potionTargetType == TargetType.TargetedNoCreature",
        ),
        (
            'Log("Potion not consumed by action, manually discarding");\n                MegaCrit.Sts2.Core.Commands.PotionCmd.Discard(potion).GetAwaiter().GetResult();\n                _syncCtx.Pump();',
            'return Error("Potion action did not consume the potion; refusing silent discard");',
        ),
        (
            "// Try manual discard as fallback\n            try { MegaCrit.Sts2.Core.Commands.PotionCmd.Discard(potion).GetAwaiter().GetResult(); } catch { }",
            'return ErrorWithTrace("Potion action failed", ex);',
        ),
        (
            '            return new Dictionary<string, object?>\n            {\n                ["type"] = "ok",\n                ["player"] = PlayerSummary(player),\n            };',
            "            return DetectDecisionPoint(); // AutoSpire: refresh after SetPlayer",
        ),
        (
            "        // Check if there's a pending card reward\n",
            "        // AutoSpire: pending native rewards survive potion and nested selection actions.\n"
            "        if (_observationRewardTask != null) return WaitObservationRewardDecision();\n"
            "        if (_pendingRewards != null) return ObservationRewardScreen(player);\n\n"
            "        // Check if there's a pending card reward\n",
        ),
        (
            "            _loc.Lang = lang;\n            EnsureModelDbInitialized();\n\n            var player = CreatePlayer(character);",
            "            if (_observationRewardTask != null || _noncombatTask != null\n"
            "                || (_observationPickupTask != null && !_observationPickupTask.IsCompleted))\n"
            '                return Error("Cannot start a run while an operation is pending");\n'
            "            _pendingRewards = null;\n            _pendingCardReward = null;\n"
            "            _activeObservationReward = null;\n            _rewardsProcessed = false;\n"
            '            _observationTrigger = "unknown";\n            _loc.Lang = lang;\n'
            "            EnsureModelDbInitialized();\n\n            var player = CreatePlayer(character);",
        ),
    ]
    for old, new in corrections:
        content = prepared[simulator]
        if new in content:
            continue
        if content.count(old) != 1:
            raise ValueError(f"Unsupported engine source anchor: {old[:100]!r}")
        prepared[simulator] = content.replace(old, new)
    # Replace the whole eager reward collection block; none of its native choices may
    # execute before the policy observes the reward screen. Bounds remain idempotent.
    reward_start = "        // Generate rewards manually instead of using TestMode auto-accept\n"
    reward_end = "        // No more pending rewards — proceed\n"
    content = prepared[simulator]
    if content.count(reward_start) != 1 or content.count(reward_end) != 1:
        raise ValueError("Unsupported post-combat reward generation code")
    begin, end = content.index(reward_start), content.index(reward_end)
    if begin >= end:
        raise ValueError("Invalid post-combat reward generation bounds")
    replacement = (
        reward_start
        + """        if (_pendingRewards == null && !_rewardsProcessed)
        {
            _goldBeforeCombat = player.Gold;
            var rewardsSet = new RewardsSet(player).WithRewardsFromRoom(combatRoom);
            rewardsSet.GenerateWithoutOffering().GetAwaiter().GetResult();
            _syncCtx.Pump();
            _pendingRewards = rewardsSet.Rewards.ToList();
            return ObservationRewardScreen(player);
        }
        if (_pendingRewards != null) return ObservationRewardScreen(player);

"""
    )
    prepared[simulator] = content[:begin] + replacement + content[end:]
    extension = (root / "integrations/sts2-cli/AutoSpireObservation.cs").read_bytes()
    for path, content in prepared.items():
        path.write_text(content)
    (target / "AutoSpireObservation.cs").write_bytes(extension)
    (target / "AutoSpireRewards.cs").write_bytes(
        (root / "integrations/sts2-cli/AutoSpireRewards.cs").read_bytes()
    )
    (target / "AutoSpireNoncombat.cs").write_bytes(
        (root / "integrations/sts2-cli/AutoSpireNoncombat.cs").read_bytes()
    )
    (target / "AutoSpireCatalog.cs").write_bytes(
        (root / "integrations/sts2-cli/AutoSpireCatalog.cs").read_bytes()
    )
    print("extension_sha256=" + hashlib.sha256(extension).hexdigest())


if __name__ == "__main__":
    main()
