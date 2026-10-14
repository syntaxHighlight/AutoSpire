"""A native combat-ending cancellation is a completed input, not an illegal play."""

import json
import os
import subprocess
from pathlib import Path

import pytest

HARNESS = r'''
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Runs;
class Probe {
 const BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 static void Good(Dictionary<string,object?> r) {
  if(r.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(r));
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
   var path=Path.Combine(args[0],"lib",name.Name+".dll");
   return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
  };
  Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string scenario) {
  var sim=new RunSimulator();Good(sim.StartRun("Regent",seed:"native-combat-completion",replayEvidence:true));
  Good(sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>(
   "{\"deck\":[\"CATASTROPHE\",\"VOID_FORM\",\"STRIKE_REGENT\"]}")!));
  Good(sim.EnterRoom("combat","SHRINKER_BEETLE_WEAK",null));
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var player=run.Players[0];var pcs=player.PlayerCombatState!;
  var target=player.Creature.CombatState!.Enemies.First();
  var voidCard=pcs.Hand.Cards.Single(c=>c.Id.Entry=="VOID_FORM");
  voidCard.RemoveFromCurrentPile();pcs.DrawPile.AddInternal(voidCard);
  var strike=pcs.Hand.Cards.Single(c=>c.Id.Entry=="STRIKE_REGENT");
  strike.RemoveFromCurrentPile();pcs.DrawPile.AddInternal(strike);
  if(scenario=="victory")target.SetCurrentHpInternal(1);
  var catastrophe=pcs.Hand.Cards.Single(c=>c.Id.Entry=="CATASTROPHE");
  var result=sim.ExecuteAction("play_card",new(){{"card_index",pcs.Hand.Cards.ToList().IndexOf(catastrophe)}});
  var manager=RunManager.Instance;
  Console.WriteLine(JsonSerializer.Serialize(new{result,dead=target.IsDead,in_progress=CombatManager.Instance.IsInProgress,
   idle=!manager.ActionExecutor.IsRunning && manager.ActionExecutor.CurrentlyRunningAction==null && manager.ActionQueueSet.IsEmpty}));
 }
}
'''


@pytest.fixture(scope='module')
def completion_harness(tmp_path_factory):
    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires pinned native engine')
    engine = Path(configured).resolve()
    directory = tmp_path_factory.mktemp('native-combat-completion')
    refs = {'Sts2Headless': engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll',
            'GodotSharp': engine / 'src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll',
            'sts2': engine / 'lib/sts2.dll', '0Harmony': engine / 'lib/0Harmony.dll'}
    project = directory / 'completion.csproj'
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + ''.join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    (directory / 'Program.cs').write_text(HARNESS)
    build = subprocess.run(['dotnet', 'build', str(project), '--nologo', '-v:q'],
                           cwd=engine, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    return engine, directory / 'bin/Debug/net9.0/completion.dll'


@pytest.mark.integration
@pytest.mark.parametrize('scenario', ['victory', 'ongoing'])
def test_autoplay_turn_end_returns_the_native_combat_result(completion_harness, scenario):
    engine, harness = completion_harness
    result = subprocess.run([os.environ.get('AUTOSPIRE_DOTNET', 'dotnet'), str(harness), str(engine), scenario],
                            cwd=engine, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data['result'].get('type') != 'error', data
    assert data['idle'], data
    assert data['dead'] == (scenario == 'victory')
    assert data['in_progress'] == (scenario == 'ongoing')
    assert data['result']['decision'] == ('reward_screen' if scenario == 'victory' else 'combat_play')
