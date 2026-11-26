import fs from 'node:fs';
const [originalPath, referencePath] = process.argv.slice(2);
const original = JSON.parse(fs.readFileSync(originalPath, 'utf8'));
const reference = JSON.parse(fs.readFileSync(referencePath, 'utf8'));

function equalMembers(originalMembers, referenceMembers) {
  const originalSet = new Set(originalMembers);
  const referenceSet = new Set(referenceMembers);
  return {
    original: originalSet.size,
    reference: referenceSet.size,
    originalOnly: [...originalSet].filter(member => !referenceSet.has(member)).sort(),
    referenceOnly: [...referenceSet].filter(member => !originalSet.has(member)).sort(),
  };
}

const rootExpected = new Map(Object.entries(reference.encounter_reachability.roots)
  .map(([key, members]) => [key.split('/').at(-1).replace(/\.cs$/, ''), members]));
const originalAct = new Set(original.acts.map(act => act.act));
const originalEncounters = new Set(original.encounterCandidates);
const eventRootOutsideScope = new Set(original.nonCandidateEventRoots.map(event => event.owner));
const nonPoolActRows = original.allSites.filter(site =>
  site.Name === 'Encounter' && originalAct.has(site.Owner.split('.').at(-1)) && site.Method !== 'GenerateAllEncounters');
const registeredWithWitness = original.eventCombat.filter(row => !eventRootOutsideScope.has(row.owner));
const excludedSites = original.directEncounterNonRootSites.map(site => {
  const owner = site.Owner.split('.').at(-1);
  const classification = {
    'SaveUtil::EncounterOrDeprecated': 'save_deserialization_fallback',
    'EventModel::EnterCombatWithoutExitingEvent': 'generic_forwarder_and_non_generic_overload',
    'SwipePower::BeforeDeath': 'reward_description_source_existing_encounter',
    'NBestiary::AddAct': 'compendium_presentation_existing_encounter',
  }[owner + '::' + site.Method] ?? 'unresolved';
  return { ...site, classification };
});

const layers = {
  acts: equalMembers(originalAct, Object.keys(reference.event_reachability.acts)),
  encounters: equalMembers(original.encounterCandidates, reference.encounter_reachability.reachable_encounters),
  events: equalMembers(original.eventCandidates, reference.event_reachability.all_normal_or_finale_events),
  ancients: equalMembers(original.ancientCandidates, reference.event_reachability.all_ancients),
  sharedEvents: equalMembers(original.sharedEvents, reference.event_reachability.shared_events),
  sharedAncients: equalMembers(original.sharedAncients, reference.event_reachability.shared_ancients),
};
const perAct = Object.fromEntries(original.acts.map(act => {
  const prior = reference.event_reachability.acts[act.act] ?? {};
  return [act.act, {
    events: equalMembers(act.events, prior.events ?? []),
    ancients: equalMembers(act.ancients, prior.ancients ?? []),
    encounters: equalMembers(act.encounter, rootExpected.get(act.act) ?? []),
  }];
}));
const eventCombatRoots = equalMembers(registeredWithWitness.map(row => row.owner), [...rootExpected.keys()].filter(owner => !originalAct.has(owner)));
const perEvent = Object.fromEntries(registeredWithWitness.map(row =>
  [row.owner, equalMembers(row.encounters, rootExpected.get(row.owner) ?? [])]));

console.log(JSON.stringify({
  layers, perAct, eventCombatRoots, perEvent, excludedSites,
  eventRootsOutsideScope: original.nonCandidateEventRoots,
  actAdditionalEncounterCalls: nonPoolActRows.length,
  actAdditionalEncountersOutsideCandidates: nonPoolActRows.filter(site => site.Generic != null && !originalEncounters.has(site.Generic.split('.').at(-1))),
  unresolvedOtherRoots: excludedSites.filter(site => site.classification === 'unresolved'),
}, null, 2));
