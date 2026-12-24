using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;
using Sts2Bridge.Core;
using Sts2Bridge.Headless.Runtime;

namespace Sts2Bridge.Headless;

public sealed class HeadlessSession
{
    private RunState? _runState;
    private PublicStatePayload? _lastState;

    public PublicStatePayload StartRun(string character, int ascension, string seed)
    {
        HeadlessBootstrap.EnsureInitialized();
        var model = ResolveCharacter(character)
            ?? throw new ArgumentException($"Unknown character: {character}");

        var player = Player.CreateForNewRun(model, UnlockState.all, 1uL);
        var acts = ActModel.GetRandomList(
            new Rng(StringHelper.GetDeterministicHashCode(seed), "act_selection"),
            UnlockState.all,
            false);
        var state = RunState.CreateForTest([player], acts.ToList(), ascensionLevel: ascension, seed: seed);
        _runState = state;

        var manager = RunManager.Instance;
        var netService = new NetSingleplayerGameService();
        manager.SetUpTest(state, netService);
        LocalContext.NetId = netService.NetId;
        state.ExtraFields.StartedWithNeow = true;
        manager.GenerateRooms();
        manager.Launch();
        manager.FinalizeStartingRelics().GetAwaiter().GetResult();
        manager.EnterAct(0).GetAwaiter().GetResult();
        HeadlessBootstrap.SyncContext.Drain();

        _lastState = PublicStateExporter.Export(state);
        return _lastState;
    }

    public PublicStatePayload StepAction(int actionIndex)
    {
        if (_runState == null || _lastState == null)
            throw new InvalidOperationException("No active run");
        if (actionIndex < 0 || actionIndex >= _lastState.Candidates.Count)
            throw new ArgumentOutOfRangeException(nameof(actionIndex), $"Action {actionIndex} out of range (0..{_lastState.Candidates.Count - 1})");

        var candidate = _lastState.Candidates[actionIndex];
        var (ok, err) = GameActionExecutor.Execute(_runState, candidate);
        if (!ok)
            throw new InvalidOperationException(err ?? "Action execution failed");

        HeadlessBootstrap.SyncContext.Drain();
        _lastState = PublicStateExporter.Export(_runState);
        return _lastState;
    }

    public PublicStatePayload GetState()
    {
        if (_runState == null)
            throw new InvalidOperationException("No active run");
        _lastState = PublicStateExporter.Export(_runState);
        return _lastState;
    }

    private static CharacterModel? ResolveCharacter(string name)
    {
        var key = name.Trim().ToUpperInvariant().Replace("CHARACTER.", "");
        return ModelDb.All
            .OfType<CharacterModel>()
            .FirstOrDefault(c => c.Id.ToString().Equals($"CHARACTER.{key}", StringComparison.OrdinalIgnoreCase));
    }
}
