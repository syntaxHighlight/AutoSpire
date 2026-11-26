import fs from 'node:fs';
import path from 'node:path';
import { registeredScriptTypes, rootScriptScenes, savedScriptScenes, verifyScriptPaths } from './scene-closure/script-paths.mjs';
const [audit, ref, catalogPath] = process.argv.slice(2);
const read = file => JSON.parse(fs.readFileSync(file,'utf8'));
const fromAudit = name => read(path.join(audit,name+'.json'));
const fromPack = name => read(path.join(ref,name+'.json'));
const set = source => new Set(source);
const difference = (a,b) => [...a].filter(x=>!b.has(x)).sort();
const both = (native, reference) => ({native:native.size,reference:reference.size,nativeOnly:difference(native,reference),referenceOnly:difference(reference,native)});
const a = fromAudit('native');
const patched = fromAudit('patched');
const pck = fromAudit('pck');
const expected = fromPack('content_index').categories;
const kinds = {card:'CardModel',relic:'RelicModel',potion:'PotionModel',power:'PowerModel',enchantment:'EnchantmentModel',affliction:'AfflictionModel',orb:'OrbModel',creature_model:'MonsterModel',event:'EventModel',encounter:'EncounterModel',character:'CharacterModel',modifier:'ModifierModel',act:'ActModel'};
const model = {};
for(const [category,kind] of Object.entries(kinds)){
 const refs = expected[category];
 const native = set(a.registered.filter(row=>row.kind===kind).map(row=>row.type));
 const active = set(refs.entries.map(row=>row.source_class));
 const excluded = set(refs.excluded_source_entries.map(row=>row.source_class));
 const abstract = set(refs.abstract_entries.map(row=>row.source_class));
 model[category] = { ...both(native,active), excluded:difference(excluded, new Set(difference(excluded,native))), unexplained:difference(native,set([...active,...excluded,...abstract])),
 removed:difference(active,native)};
}
const catalog = both(set(a.registered.map(row=>row.id)),set(read(catalogPath).model_ids));
const hooks = both(set(a.hooks.map(row=>row.symbol)),set(fromPack('continuation_registers_core').hook_symbols));
const selectFamilies = { cards:'CardModel',powers:'PowerModel',relics:'RelicModel',potions:'PotionModel'};
const calls = fromPack('combat_selection_index').items;
const owners = {};
for(const [category,kind] of Object.entries(selectFamilies)) {
 const native = a.direct.filter(row=>row.kind===kind && row.target==='CardSelectCmd' && row.callee.startsWith('From'));
 const reference = calls.filter(row=>row.owner_kind===category);
 const key = (owner,method)=>owner+'::'+method;
 owners[category] = {callSites:native.length,owners:both(set(native.map(row=>row.type)),set(reference.map(row=>row.owner_model))),
 methods:both(set(native.map(row=>key(row.type,row.callee))),set(reference.flatMap(row=>row.selectors.map(selector=>key(row.owner_model,selector)))))};
}
const refScenes=fromPack('scene_coverage').scene_families;
const nativeUiTypeNames = set(a.uiTypes.map(row=>row.type));
const refSceneClasses = set(refScenes.flatMap(row=>row.concrete_class));
const roots = rootScriptScenes(pck);
const registeredScripts = registeredScriptTypes(a);
const scriptPathCoverage = verifyScriptPaths(registeredScripts, savedScriptScenes(roots));
const rootCSharpPaths = set(roots.flatMap(row=>row.scripts).filter(uri=>uri.endsWith('.cs')));
// Compare the external reference's short class names only after resolving the native resource URIs.
const sceneScripts = set([...rootCSharpPaths].map(uri=>registeredScripts.get(uri)));

const scene = {...both(sceneScripts,refSceneClasses),nativeMissing: difference(rootCSharpPaths,registeredScripts),scriptPathCoverage,
 noSceneSrc:refScenes.filter(row=>!(row.exact_source?.length)).map(row=>row.scene_family),
 pckBindingCount:pck.scenes.length,pckFileEventConnectionCount:pck.scenes.reduce((n,row)=>n+row.connections.length,0)};
console.log(JSON.stringify({model,catalog,hooks,owners,scene,referenceUiSymbolMissing:difference(refSceneClasses,nativeUiTypeNames),
 patchedMatchesMetadata:JSON.stringify(a)===JSON.stringify(patched),
 relicCaller:a.direct.filter(row=>row.target==='RelicSelectCmd'&&row.callee==='FromChooseARelicScreen')},null,2));
