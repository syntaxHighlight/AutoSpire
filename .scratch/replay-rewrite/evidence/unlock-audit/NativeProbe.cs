using System.Reflection;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.CardPools;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Timeline;
using MegaCrit.Sts2.Core.Unlocks;
class Audit {
 static void Main() {
  new Harmony("diagnostic.unlock.evidence.audit").Patch(typeof(RunSimulator).GetMethod("ProbeReplayInitialization")!,prefix:new HarmonyMethod(typeof(Audit).GetMethod("Probe",BindingFlags.Static|BindingFlags.NonPublic)!));
  typeof(RunSimulator).Assembly.GetType("Sts2Headless.Program")!.GetMethod("Main",BindingFlags.NonPublic|BindingFlags.Static)!.Invoke(null,new object[]{Array.Empty<string>()});
 }
 static bool Probe(JsonElement command, ref Dictionary<string,object?> __result) {
  var rows=new List<object>();
  foreach(var candidate in command.GetProperty("candidates").EnumerateArray()) {
   var locked=candidate.EnumerateArray().Select(x=>x.GetString()!).ToArray();
   var sim=new RunSimulator();
   var frame=sim.StartRun(command.GetProperty("character").GetString()!,command.GetProperty("ascension").GetInt32(),command.GetProperty("seed").GetString(),firstAct:command.GetProperty("first_act").GetString(),replayEvidence:true,replayLockedEpochs:locked,replayEvidenceProfile:"core_v1");
   if(frame.GetValueOrDefault("type") as string=="error")throw new Exception(JsonSerializer.Serialize(frame));
   sim.AddAutoSpireObservation(frame);
   var json=JsonSerializer.SerializeToElement(frame);
   rows.Add(new {locked_epochs=locked,options=json.GetProperty("autospire").GetProperty("choices").EnumerateArray().Select(c=>c.GetProperty("kind").GetString()).ToArray()});
   sim.ReleaseOwnedLifetime();RunManager.Instance.CleanUp(graceful:true);
  }
  var pools=Enumerable.Range(0,32).Select(mask=>{
   var locked=Enumerable.Range(1,5).Where(i=>(mask&(1<<(i-1)))!=0).Select(i=>$"COLORLESS{i}_EPOCH").ToArray();
   var unlock=new UnlockState(EpochModel.AllEpochIds.Except(locked),ModelDb.AllEncounters.Select(e=>e.Id),UnlockState.all.NumberOfRuns);
   return new {locked_epochs=locked,ids=ModelDb.CardPool<ColorlessCardPool>().GetUnlockedCards(unlock,CardMultiplayerConstraint.SingleplayerOnly).Select(c=>c.Id.Entry).Order().ToArray()};
  }).ToArray();
  __result=new(){["type"]="unlock_audit",["rows"]=rows,["colorless_pools"]=pools,["epochs"]=EpochModel.AllEpochIds};return false;
 }
}
