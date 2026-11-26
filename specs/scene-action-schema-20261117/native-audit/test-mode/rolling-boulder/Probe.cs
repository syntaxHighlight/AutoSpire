using System.Diagnostics;
using System.Text.Json;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Models.Encounters;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Vfx;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Settings;
using MegaCrit.Sts2.Core.TestSupport;

[ModInitializer(nameof(Initialize))]
public static class Probe
{
    private static Creature[] enemies = [];
    private static bool observe;
    private static readonly Stopwatch clock = Stopwatch.StartNew();

    public static void Initialize()
    {
        Trace("loaded");
        Callable.From(() => { _ = Run(); }).CallDeferred();
    }

    private static void ObserveAddedNode(Node node)
    {
        if (!observe || node is not NRollingBoulderVfx boulder) return;
        Trace("vfx_node", new { x = boulder.GlobalPosition.X, y = boulder.GlobalPosition.Y });
        boulder.HitCreature += creature => Trace("hit", new { target = creature.Entity.Monster?.Id.Entry, enemies = State() });
        boulder.Finished += () => Trace("vfx_finished", State());
    }

    private static object[] State() => enemies.Select(e => (object)new
    {
        id = e.Monster?.Id.Entry, hp = e.CurrentHp, max_hp = e.MaxHp, block = e.Block,
        strength = e.GetPower<StrengthPower>()?.Amount,
        rage = e.GetPower<CrabRagePower>()?.Amount,
    }).ToArray();

    private static void Trace(string stage, object? data = null) =>
        GD.Print("BOULDER_PROBE " + JsonSerializer.Serialize(new
        {
            stage, ms = Math.Round(clock.Elapsed.TotalMilliseconds, 2), frame = Engine.GetProcessFrames(), data
        }));

    private static async Task Run()
    {
        var game = NGame.Instance!;
        var tree = game.GetTree();
        try
        {
            await game.GameStartupComplete;
            Trace("startup", new { test_mode = TestMode.IsOn, user = OS.GetUserDataDir(), display = DisplayServer.GetName() });
            if (TestMode.IsOn) throw new InvalidOperationException("Native TestMode must be off");
            var save = SaveManager.Instance;
            save.Progress.EnableFtues = false;
            save.PrefsSave.FastMode = FastModeType.Normal;
            var run = await game.StartNewSingleplayerRun(
                ModelDb.Character<Ironclad>(), shouldSave: false,
                ActModel.GetDefaultList(), Array.Empty<ModifierModel>(), "boulder-native-probe", GameMode.Standard, 0);
            var encounter = ModelDb.Encounter<KaiserCrabBoss>().ToMutable();
            var room = (CombatRoom)await RunManager.Instance.EnterRoomDebug(RoomType.Boss, MapPointType.Boss, encounter, showTransition: false);
            for (var frame = 0; frame < 1200 && (!CombatManager.Instance.IsInProgress || CombatManager.Instance.PlayerActionsDisabled); frame++)
                await game.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            if (!CombatManager.Instance.IsInProgress || CombatManager.Instance.PlayerActionsDisabled)
                throw new InvalidOperationException("Combat did not reach the live native player turn");
            enemies = room.CombatState.HittableEnemies.ToArray();
            if (enemies.Length != 2 || enemies.Any(e => e.Block != 0 || e.GetPower<CrabRagePower>() is null))
                throw new InvalidOperationException("Expected two visible Kaiser Crab claws with no block and Crab Rage");
            foreach (var enemy in enemies) enemy.SetCurrentHpInternal(1m);
            var player = run.Players.Single();
            var choice = new ThrowingPlayerChoiceContext();
            var power = await PowerCmd.Apply<RollingBoulderPower>(choice, player.Creature, 1m, player.Creature, null)
                ?? throw new InvalidOperationException("Could not arm native Rolling Boulder");
            Trace("start_wave", new
            {
                fast_mode = save.PrefsSave.FastMode.ToString(), value = power.Amount, enemies = State(),
                nodes = enemies.Select(e =>
                {
                    var v = NCombatRoom.Instance?.GetCreatureNode(e)?.Visuals
                        ?? throw new InvalidOperationException("Missing original Godot creature visual.");
                    return new { id = e.Monster?.Id.Entry, x = v.GlobalPosition.X, bounds = v.Bounds.Size.X };
                }).ToArray()
            });
            foreach (var enemy in enemies)
            {
                enemy.BlockChanged += (oldBlock, newBlock) =>
                    Trace("block", new { target = enemy.Monster?.Id.Entry, previous = oldBlock, current = newBlock, enemies = State() });
                enemy.CurrentHpChanged += (oldHp, newHp) =>
                    Trace("hp", new { target = enemy.Monster?.Id.Entry, previous = oldHp, current = newHp, enemies = State() });
            }
            tree.NodeAdded += ObserveAddedNode;
            observe = true;
            var wave = Stopwatch.StartNew();
            await power.AfterPlayerTurnStart(choice, player);
            observe = false;
            Trace("finished_wave", new { elapsed_ms = Math.Round(wave.Elapsed.TotalMilliseconds, 2), amount = power.Amount, enemies = State() });
            tree.Quit();
        }
        catch (Exception error)
        {
            Trace("error", error.ToString());
            tree.Quit(2);
        }
    }
}
