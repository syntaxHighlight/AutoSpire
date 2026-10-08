"""Regent account profiles preserve native RNG and fail closed for other characters."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient, EngineError


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires pinned local engine with Regent profiles")
    return Path(os.environ["AUTOSPIRE_ENGINE"])


@pytest.mark.integration
@pytest.mark.parametrize("character,profile,required", [
    ("Ironclad", "regent3_locked", "Regent"),
    ("Ironclad", "regent6_locked", "Regent"),
    ("Regent", "ironclad3_locked", "Ironclad"),
    ("Regent", "ironclad6_locked", "Ironclad"),
])
def test_account_profile_rejects_wrong_character(engine, character, profile, required):
    with EngineClient(engine) as client:
        with pytest.raises(EngineError, match=f"Unlock profile requires {required}"):
            client.request({"cmd": "start_run", "character": character,
                            "seed": "profile-character", "unlock_profile": profile})


HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Timeline.Epochs;
using MegaCrit.Sts2.Core.Unlocks;
class RegentProbe {
    const BindingFlags Hidden=BindingFlags.Instance|BindingFlags.NonPublic;
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
            var path=Path.Combine(args[0],"lib",name.Name+".dll");
            return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
        }; Probe();
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Probe() {
        var results=new List<object>();
        foreach(var profile in new[]{"all","regent3_locked","regent6_locked","all"}) {
            var sim=new RunSimulator();
            var started=sim.StartRun("Regent",ascension:2,seed:"B4XCTXFDTPHL",firstAct:"UNDERDOCKS",unlockProfile:profile);
            if(started.GetValueOrDefault("type")?.ToString()=="error")
                throw new Exception(JsonSerializer.Serialize(started));
            var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
            var player=run.Players[0];
            var bag=(Dictionary<RelicRarity,List<RelicModel>>)typeof(RelicGrabBag).GetField("_deques",Hidden)!.GetValue(player.RelicGrabBag)!;
            var rooms=typeof(ActModel).GetField("_rooms",Hidden)!.GetValue(run.Acts[0])!;
            var normals=(List<EncounterModel>)rooms.GetType().GetField("normalEncounters",Hidden|BindingFlags.Public)!.GetValue(rooms)!;
            results.Add(new {profile,regent3=player.UnlockState.IsEpochRevealed<Regent3Epoch>(),
                regent6=player.UnlockState.IsEpochRevealed<Regent6Epoch>(),
                all_regent3=UnlockState.all.IsEpochRevealed<Regent3Epoch>(),all_regent6=UnlockState.all.IsEpochRevealed<Regent6Epoch>(),
                up_front=(int)typeof(Rng).GetField("_counter",Hidden)!.GetValue(run.Rng.UpFront)!,
                weak=normals.Take(3).Select(e=>e.Id.Entry).ToArray(),
                common=bag[RelicRarity.Common].Take(3).Select(r=>r.Id.Entry).ToArray()});
            sim.ReleaseOwnedLifetime();
            RunManager.Instance.CleanUp(graceful:false);
        }
        Console.WriteLine(JsonSerializer.Serialize(results));
    }
}
"""


@pytest.mark.integration
def test_native_regent_profiles_share_encounters_but_preserve_distinct_relic_offers(engine, tmp_path):
    refs = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll",
    }
    project = tmp_path / "regent-probe.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    (tmp_path / "Program.cs").write_text(HARNESS)
    build = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                           cwd=engine, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                             str(tmp_path / "bin/Debug/net9.0/regent-probe.dll"), str(engine)],
                            cwd=engine, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("[")))
    before, locked3, locked6, after = rows
    assert before == after
    assert all(row["all_regent3"] and row["all_regent6"] for row in rows)
    assert (locked3["regent3"], locked3["regent6"]) == (False, True)
    assert (locked6["regent3"], locked6["regent6"]) == (True, False)
    assert locked3["up_front"] == locked6["up_front"] == 412
    assert locked3["weak"] == locked6["weak"] == [
        "CORPSE_SLUGS_WEAK", "SEAPUNK_WEAK", "SLUDGE_SPINNER_WEAK",
    ]
    assert before["weak"] != locked6["weak"]
    assert locked3["common"][0] == "CENTENNIAL_PUZZLE"
    assert locked6["common"] == ["LANTERN", "FESTIVE_POPPER", "VAJRA"]
