import { readFileSync } from 'node:fs';

const [originsPath, mode = '--paths'] = process.argv.slice(2);
if (!originsPath || !['--paths', '--calls', '--remaining-calls', '--totals'].includes(mode)) {
  throw Error('Usage: node resolve.mjs origins.tsv [--paths|--calls|--remaining-calls|--totals]');
}
const [identity, header, ...raw] = readFileSync(originsPath, 'utf8').trimEnd().split('\n');
if (identity !== '# sha256=9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4 mvid=57785517-0b16-42b9-8b36-bad6fb28384b'
    || header !== 'kind\towner\toffset\tmember\torigin\tvalue_json') throw Error('Unverified IL inventory');
const rows = raw.map(line => {
  const [kind, owner, offset, member, origin, encoded] = line.split('\t');
  return { kind, owner, offset, member, origin, value: JSON.parse(encoded) };
});
const readLocal = relative => readFileSync(new URL(relative, import.meta.url), 'utf8').trimEnd().split('\n');
const remaining = readLocal('../catalog.tsv').slice(1).map(line => line.split('\t')).filter(row => row[2] === '0');
if (remaining.length !== 674) throw Error('Unexpected nonliteral scene inventory');
const core = 'MegaCrit.Sts2.Core.';
const registry = readLocal('../../../rule-ledger/members.tsv').filter(line => line.startsWith('registered-model\t'))
  .map(line => {
    const [, id, , , text] = line.split('\t');
    const [type, kind] = text.split(' ');
    return { id, kind, type: core + type, slug: id.split('.')[1].toLowerCase() };
  });
if (registry.length !== 1660) throw Error('Unexpected registered model inventory');
const getters = new Map(rows.filter(row => row.kind === 'model_getter')
  .map(row => [row.owner + ':' + row.member.split('::')[1].split('(')[0], row]));
const layoutNames = new Map(rows.filter(row => row.kind === 'layout_enum').map(row => [row.value, row.owner]));
const models = kind => registry.filter(model => model.kind === kind);
const modelGetter = (model, name) => {
  const getter = getters.get(model.type + ':' + name);
  if (!getter) throw Error('Missing getter for ' + model.type + ' ' + name);
  return getter;
};
const pathSources = new Map();
const remember = (path, family, source) => {
  const references = pathSources.get(path) ?? [];
  references.push({ family, source });
  pathSources.set(path, references);
};
const resource = (path, family, source) => remember('scenes/' + path + '.tscn', family, source);

const titles = new Map();
for (const model of models('ActModel')) {
  if (model.slug === 'deprecated_act') continue;
  titles.set(model.slug, model.id);
  resource('rest_site/' + model.slug + '_rest_site', 'act_rest_site', model.id);
}
for (const model of models('EncounterModel')) {
  const scene = modelGetter(model, 'get_HasScene');
  const background = modelGetter(model, 'get_HasCustomBackground');
  if (scene.origin === 'integer' && scene.value === '1') resource('encounters/' + model.slug, 'encounter_layout', model.id);
  if (background.origin === 'integer' && background.value === '1') titles.set(model.slug, model.id);
}
for (const [slug, id] of titles) resource('backgrounds/' + slug + '/' + slug + '_background', 'combat_background_root', id);

for (const model of models('MonsterModel')) {
  const getter = modelGetter(model, 'get_VisualsPath');
  if (getter.member.includes('Models.MonsterModel::')) resource('creature_visuals/' + model.slug, 'creature_visuals', model.id);
  else if (getter.origin === 'literal') remember(getter.value, 'creature_visuals_override', model.id);
}
for (const model of models('CharacterModel')) {
  resource('creature_visuals/' + model.slug, 'character_visuals', model.id);
  const icon = modelGetter(model, 'get_IconPath');
  if (icon.member.includes('Models.CharacterModel::')) resource('ui/character_icons/' + model.slug + '_icon', 'character_hud', model.id);
  else if (icon.origin === 'literal') remember(icon.value, 'character_hud', model.id);
  resource('combat/energy_counters/' + model.slug + '_energy_counter', 'character_hud', model.id);
  resource('merchant/characters/' + model.slug + '_merchant', 'character_ambient', model.id);
  resource('rest_site/characters/' + model.slug + '_rest_site', 'character_ambient', model.id);
  resource('screens/char_select/char_select_bg_' + model.slug, 'character_select_visual', model.id);
  resource('vfx/card_trail_' + model.slug, 'character_card_trail', model.id);
}
for (const model of models('EventModel')) {
  const layout = modelGetter(model, 'get_LayoutType');
  switch (layout.origin === 'integer' ? layoutNames.get(layout.value) : null) {
    case 'Ancient': resource('events/background_scenes/' + model.slug, 'ancient_background', model.id); break;
    case 'Custom': resource('events/custom/' + model.slug, 'event_custom_layout', model.id); break;
    case 'Default': resource('vfx/events/' + model.slug + '_vfx', 'event_portrait_vfx', model.id); break;
  }
}
for (const model of models('AfflictionModel')) resource('cards/overlays/afflictions/' + model.slug, 'affliction_card_overlay', model.id);
for (const model of models('OrbModel')) resource('orbs/orb_visuals/' + model.slug, 'orb_visual', model.id);
for (const model of models('CardModel')) {
  const getter = modelGetter(model, 'get_HasBuiltInOverlay');
  if (getter.origin === 'integer' && getter.value === '1') resource('cards/overlays/' + model.slug, 'card_overlay', model.id);
}

for (const [path] of remaining) {
  const layer = /^scenes\/backgrounds\/([^/]+)\/layers\/[^/]+_(bg|fg)_[^/]+\.tscn$/.exec(path);
  if (layer && titles.has(layer[1])) remember(path, 'combat_background_layer', titles.get(layer[1]));
}

const fieldStores = Map.groupBy(rows.filter(row => row.kind === 'field_store'), row => row.member);
const getterReturns = Map.groupBy(rows.filter(row => row.kind === 'getter_return'), row => row.member);

function followExact(row, depth = 2) {
  if (row.origin === 'literal') return [row.value];
  if (!depth) return [];
  const sources = row.origin === 'field' ? fieldStores.get(row.value) : row.origin === 'call' ? getterReturns.get(row.value) : undefined;
  if (sources?.length !== 1) return [];
  return followExact(sources[0], depth - 1);
}
const calls = rows.filter(row => row.kind === 'loader');
function classifyCall(row) {
  const { owner } = row;
  if (/\.Debug\.NBgLayerDebug::/.test(owner)) return 'editor_scene_file';
  if (/\.(NCombatBackground|BackgroundAssets)::/.test(owner)) return 'fixed_PCK_directory';
  if (/\.Models\.(ActModel|AfflictionModel|CardModel|CharacterModel|EncounterModel|EventModel|MonsterModel|OrbModel)::/.test(owner)
      || /\.(NCardTrailVfx|NEnergyCounter|NRestSiteCharacter|NMerchantRoom|NCharacterSelectScreen|NMultiplayerLoadGameScreen)::/.test(owner)) {
    return 'registered_model_getter';
  }
  if (/\.(NPowerUpVfx|Trial)::/.test(owner) || /\.NodePool`1|\.NVfxProjectileHandler[/:]/.test(owner))
    return 'finite_native_callers';
  if (/\.SceneHelper::/.test(owner)) return 'generic_wrapper_no_new_source';
  if (/\.VfxCmd::/.test(owner)) return 'forwarded_vfx_needs_caller_and_body';
  return 'manual_open';
}
const callRows = calls.map(row => {
  const exact = followExact(row)[0];
  return { ...row, exact: exact ?? null, family: exact !== undefined ? 'literal_or_single_definition' : classifyCall(row) };
});
for (const row of callRows) {
  if (row.exact == null) continue;
  const path = row.exact.replace(/^res:\/\//, '');
  if (path.startsWith('scenes/') && path.endsWith('.tscn')) remember(path, 'single_definition_literal', row.owner + '@' + row.offset);
}
const forwarders = rows.filter(row => row.kind === 'forwarder' && !row.owner.includes('.Debug.') &&
  !row.owner.includes('::InvokeGodotClass'));
for (const row of forwarders) {
  const exact = followExact(row)[0];
  if (exact != null && exact.startsWith('vfx/') && !exact.endsWith('.tscn'))
    resource(exact, 'forwarded_native_vfx_path', row.owner + '@' + row.offset);
}
for (const line of readLocal('projectile-resources.tsv').slice(1)) {
  const [path, , , impact] = line.split('\t');
  if (!pathSources.get(path)?.some(source => source.family === 'forwarded_native_vfx_path'))
    throw Error('Projectile impact does not have a fixed native handler caller');
  resource(impact, 'projectile_scene_export', path + ':_impactParticlesScenePath');
}

const paths = remaining.map(([path, category]) => {
  const proofs = pathSources.get(path) ?? [];
  const sources = [...new Set(proofs.map(proof => proof.family + ':' + proof.source))].sort();
  return { path, category, sources };
});
if (mode === '--paths') {
  console.log('path\tdirectory_class\tparameter_source');
  for (const row of paths) console.log([row.path, row.category, row.sources.join(' | ') || 'unresolved'].join('\t'));
} else if (mode === '--calls' || mode === '--remaining-calls') {
  console.log('owner\toffset\tcallee\targument_kind\targument_json\tsingle_definition_literal_json\tsource_family');
  for (const call of callRows) {
    if (mode === '--remaining-calls' && call.exact !== null) continue;
    console.log([call.owner, call.offset, call.member, call.origin, JSON.stringify(call.value), JSON.stringify(call.exact), call.family].join('\t'));
  }
} else {
  const counts = new Map();
  for (const row of paths) {
    const families = new Set(row.sources.map(source => source.split(':')[0]));
    if (!families.size) families.add('unresolved:' + row.category);
    for (const family of families) counts.set(family, (counts.get(family) ?? 0) + 1);
  }
  for (const [family, count] of [...counts].sort()) console.log('path\t' + family + '\t' + count);
  console.log('path\twith_parameter_source\t' + paths.filter(row => row.sources.length).length);
  console.log('path\tunresolved\t' + paths.filter(row => !row.sources.length).length);
  console.log('call\tforwarded_vfx_argument_sites\t' + forwarders.length);
  for (const [kind, leaves] of Object.entries(Object.groupBy(forwarders, row => row.origin)).sort())
    console.log('call\tforwarded_vfx_argument_' + kind + '\t' + leaves.length);
  for (const [name, scope] of [
    ['all', callRows],
    ['cache_GetScene', callRows.filter(row => row.member.includes('AssetCache::GetScene'))],
  ]) {
    console.log('call\t' + name + '\t' + scope.length);
    console.log('call\t' + name + '_literal_or_single_definition\t' + scope.filter(row => row.exact !== null).length);
    for (const [kind, filtered] of Object.entries(Object.groupBy(scope.filter(row => row.exact === null), row => row.origin)).sort())
      console.log('call\t' + name + '_remaining_' + kind + '\t' + filtered.length);
    for (const [family, classified] of Object.entries(Object.groupBy(scope.filter(row => row.exact === null), row => row.family)).sort())
      console.log('call_family\t' + name + '_' + family + '\t' + classified.length);
  }
}
