import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { readCliStaticCatalog } from './cli-observation.mjs';
import { canonicalJson } from './shared-assets.mjs';

const gameBuild = '24724944';
// native-audit/assembly-diff/changes.tsv pins the only IL difference to a
// combat queue wait. The parameter sources were extracted from the patched DLL.
const reviewedManifest = '8c2d678471e043b0fb4a412ccda00623fcc71b8dea62d1010541835be217a60f';
const originalGame = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const patchedGame = '6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711';
const contentId = /^[0-9a-f]{64}$/;
const known = value => ({ state: 'known', value });
const unknown = Object.freeze({ state: 'unknown' });
const absent = Object.freeze({ state: 'not_provided' });
const inapplicable = Object.freeze({ state: 'not_applicable' });
const sha256 = text => createHash('sha256').update(text, 'utf8').digest('hex');
const isText = value => typeof value === 'string' && value.length > 0;
const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const order = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const scopes = new Set(['canonical', 'instance_base', 'instance', 'untargeted_preview', 'targeted_preview']);
const statusCodes = ['known', 'unknown', 'not_applicable'];
const cardKeywords = new Set(['Exhaust', 'Ethereal', 'Innate', 'Unplayable', 'Retain', 'Sly', 'Eternal']);
const cardTags = new Set(['Strike', 'Defend', 'Minion', 'OstyAttack', 'Shiv']);
const potionRarity = new Set(['None', 'Common', 'Uncommon', 'Rare', 'Event', 'Token']);
const relicRarity = new Set(['None', 'Starter', 'Common', 'Uncommon', 'Rare', 'Shop', 'Event', 'Ancient']);

function invalid(detail) {
  throw new TypeError('Invalid CLI definition catalog: ' + detail);
}

/** Read the loaded assemblies' hashes from an engine identity response or static catalog. */
export function cliRuntimeHashes(runtimeIdentity) {
  const engine = runtimeIdentity?.headless?.sha256;
  const game = runtimeIdentity?.game?.sha256;
  if (typeof engine !== 'string' || !contentId.test(engine) || typeof game !== 'string' || !contentId.test(game))
    invalid('missing runtime assembly hashes');
  return { engine, game };
}

/** Optional startup provenance. Old producers did not publish a source. */
export function cliProgressProfile(runtimeIdentity) {
  const raw = runtimeIdentity?.progress_profile;
  if (raw === undefined) return null;
  if (!isObject(raw)) invalid('invalid starting progress profile');
  const keys = Object.keys(raw);
  if (raw.source === 'isolated_default' && keys.length === 1)
    return Object.freeze({ source: raw.source });
  if (raw.source === 'native_progress_copy' && keys.length === 2 &&
      typeof raw.sha256 === 'string' && contentId.test(raw.sha256))
    return Object.freeze({ source: raw.source, sha256: raw.sha256 });
  invalid('invalid starting progress profile');
}

function uniqueStrings(values, subject) {
  if (!Array.isArray(values) || !values.every(isText)) invalid('invalid ' + subject);
  const result = new Set(values);
  if (result.size !== values.length) invalid('duplicate ' + subject);
  return result;
}

function indexBy(values, key, subject) {
  if (!Array.isArray(values)) invalid('invalid ' + subject);
  const result = new Map();
  for (const item of values) {
    if (!isText(item?.[key]) || result.has(item[key])) invalid('missing or duplicate ' + subject + ' identity');
    result.set(item[key], item);
  }
  return result;
}

function checkIdentitySet(expected, present, subject) {
  for (const id of expected) {
    if (!present.has(id)) invalid(subject + ' missing ' + id);
  }
  for (const id of present.keys()) {
    if (!expected.has(id)) invalid(subject + ' has unexpected ' + id);
  }
}

function parseSource(text, subject) {
  if (typeof text !== 'string') invalid(subject + ' must be supplied as original JSON text');
  return JSON.parse(text);
}

function inventoryDefinition(id, row, ids) {
  if (!Array.isArray(row.fields)) invalid('missing inventory fields for ' + id);
  const declared = row.fields.find(field => field.key === 'native/canonical_variables');
  const canonicalState = statusCodes[declared?.status];
  if (!canonicalState) invalid('unknown inventory availability for ' + id);
  const canonicalFields = indexBy(row.fields.filter(field => field.key?.startsWith('native/variable/')),
    'key', 'inventory canonical field');
  const references = [...uniqueStrings(row.direct_references, 'direct reference for ' + id)].sort();
  for (const target of references) if (!ids.has(target)) invalid('unregistered direct reference ' + target);
  return { kind: row.kind, canonicalState, canonicalFields, references };
}

function parameterRules(text) {
  const data = parseSource(text, 'parameter source manifest');
  if (data?.schema !== 'autospire-native-parameter-sources-v1' ||
      data.game_build !== gameBuild || !Array.isArray(data.unresolved) || data.unresolved.length !== 0)
    invalid('parameter source manifest build or coverage');
  const emitters = uniqueStrings(data.emitter_paths, 'parameter emitter paths');
  if (!isText(data.coverage_kind) || !emitters.size) invalid('missing parameter source coverage');
  const types = uniqueStrings(data.native_dynamic_types, 'native dynamic types');
  const sources = indexBy(data.sources, 'path', 'parameter source');
  const wholeGame = 'vendor/sts2-cli/lib/sts2.dll';
  const wholeInventory = data.type_inventory?.canonical_source;
  const decompiled = data.type_inventory?.native_source;
  if (!sources.has(wholeGame) || !sources.has(wholeInventory) || !sources.has(decompiled)
      || !isText(data.type_inventory.rule)) invalid('missing parameter type inventory sources');
  for (const emitter of emitters) if (!sources.has(emitter)) invalid('parameter emitter is missing its source');
  for (const item of sources.values()) {
    const symbols = uniqueStrings(item.symbols, 'source symbols');
    if (!contentId.test(item.sha256) || !symbols.size && item.path !== wholeGame && item.path !== wholeInventory)
      invalid('invalid parameter source digest or symbols');
  }
  const producers = indexBy(data.producers, 'id', 'parameter producer');
  for (const rule of producers.values()) {
    const scope = uniqueStrings(rule.scopes, 'parameter scope');
    if (!scope.size || [...scope].some(value => !scopes.has(value)) || rule.binding_rule !== 'producer_type_name'
        || !(rule.key_rule === 'dynamic_var_name' && rule.type_rule === 'dynamic_var'
          || rule.key_rule === 'current_visible_locstring_key' && rule.type_rule === 'localization_value')) {
      invalid('unsupported parameter producer rule ' + rule.id);
    }
  }
  const canonical = producers.get('sts2.dynamic_vars');
  if (!canonical?.scopes.includes('canonical') || canonical.type_rule !== 'dynamic_var' || !types.size || !sources.size)
    invalid('missing canonical DynamicVar source rule');
  const generic = indexBy(data.generic_dynamic_types, 'definition', 'generic dynamic type');
  if ([...generic.values()].some(type => !isText(type.argument_base))) invalid('invalid generic dynamic type rule');
  const keySources = indexBy(data.name_sources, 'rule', 'parameter name source');
  for (const entry of keySources.values()) {
    if (!isText(entry.description) || !uniqueStrings(entry.symbols, 'parameter name source symbols').size)
      invalid('invalid parameter name source');
  }
  const cases = indexBy(data.boundary_cases, 'case', 'parameter boundary case');
  if ([...cases.values()].some(entry => !isText(entry.status) || !isText(entry.reason)))
    invalid('invalid parameter boundary case');
  if (!['number', 'boolean', 'audit_text', 'calculated_base'].every(key => isText(data.value_rules?.[key])))
    invalid('missing parameter value rules');
  return { id: sha256(text), types, gameSha256: sources.get(wholeGame).sha256,
    inventoryHash: sources.get(wholeInventory).sha256, decompiledHash: sources.get(decompiled).sha256 };
}

function reviewedLabels(data, ids, categoryHash, parameterSources) {
  if (data?.schema !== 'autospire-reviewed-mechanism-tags-v1' || data.game_build !== gameBuild
      || data.provenance?.catalog_sha256 !== categoryHash
      || data.provenance?.native_source_sha256 !== parameterSources.decompiledHash
      || !contentId.test(data.provenance?.source_bundle_sha256)) invalid('mechanism label provenance or build mismatch');
  const vocabularyByCode = indexBy(data.vocabulary?.labels, 'code', 'mechanism vocabulary');
  if (sha256(canonicalJson(data.vocabulary.labels)) !== data.provenance.vocabulary_sha256)
    invalid('mechanism vocabulary digest mismatch');
  const vocabulary = [...vocabularyByCode.values()].sort((a, b) => a.id - b.id);
  if (!vocabulary.length || vocabulary.some((entry, index) => entry.id !== index))
    invalid('invalid mechanism vocabulary positions');
  const reviewed = uniqueStrings(data.reviewed_model_ids, 'reviewed model');
  for (const id of reviewed) if (!ids.has(id)) invalid('reviewed label model is outside the catalog: ' + id);
  if (!isObject(data.evidence_sources) || !Array.isArray(data.accepted_labels)) invalid('invalid mechanism evidence');
  const byModel = new Map();
  for (const entry of data.accepted_labels) {
    if (!reviewed.has(entry.model_id) || !vocabularyByCode.has(entry.code) || !contentId.test(entry.result_id))
      invalid('accepted label is outside the reviewed models or vocabulary');
    let model = byModel.get(entry.model_id);
    if (!model) {
      model = { tags: new Set(), evidence: new Set() };
      byModel.set(entry.model_id, model);
    }
    if (model.tags.has(entry.code)) invalid('duplicate accepted label ' + entry.model_id + '/' + entry.code);
    model.tags.add(entry.code);
    const locators = uniqueStrings(entry.evidence, 'label evidence locator');
    if (!locators.size) invalid('accepted label is missing evidence');
    for (const name of locators) {
      const evidence = Object.hasOwn(data.evidence_sources, name) ? data.evidence_sources[name] : null;
      if (!isText(evidence?.origin) || !isText(evidence.role) || !contentId.test(evidence.sha256))
        invalid('invalid label evidence ' + name);
      model.evidence.add(evidence.sha256);
    }
  }
  return { vocabulary: vocabulary.map(entry => entry.code), byModel };
}

const bundledPaths = {
  categories: '../../data/catalog-24724944.json',
  inventory: '../../data/static/definition-inventory.json',
  parameterSources: '../../data/static/native-parameter-sources.json',
  mechanismTags: '../../data/static/reviewed-mechanism-tags-24724944.json',
};
let bundledMetadata;

function readMetadata(sources) {
  const categorySource = parseSource(sources.categories, 'category catalog');
  const inventory = parseSource(sources.inventory, 'definition inventory');
  const tags = parseSource(sources.mechanismTags, 'mechanism labels');
  if (categorySource?.schema !== 'autospire-catalog-v1' || categorySource.type !== 'catalog'
      || categorySource.game_build !== gameBuild || !isObject(categorySource.categories))
    invalid('category catalog build or schema');
  if (inventory?.schema !== 'wide-entity-design-source-inventory-v1' || !contentId.test(inventory.source_sha256)
      || !statusCodes.every((status, index) => inventory.status_codes?.[index] === status))
    invalid('definition inventory schema or availability codes');
  const ids = uniqueStrings(categorySource.model_ids, 'registered model');
  if (!ids.size) invalid('empty model registry');
  const definitions = indexBy(inventory.definitions, 'model_id', 'inventory definition');
  checkIdentitySet(ids, definitions, 'definition inventory');
  for (const [id, row] of definitions) definitions.set(id, inventoryDefinition(id, row, ids));
  const categories = new Map(Object.entries(categorySource.categories)
    .map(([field, values]) => [field, uniqueStrings(values, 'category member ' + field)]));
  const parameters = parameterRules(sources.parameterSources);
  if (parameters.inventoryHash !== sha256(sources.inventory)) invalid('definition inventory digest does not match the manifest');
  return {
    ids, definitions, categories, parameters,
    labels: reviewedLabels(tags, ids, sha256(sources.categories), parameters),
  };
}

function metadata(sources) {
  if (sources !== undefined) return readMetadata(sources);
  bundledMetadata ??= readMetadata(Object.fromEntries(Object.entries(bundledPaths)
    .map(([name, path]) => [name, readFileSync(new URL(path, import.meta.url), 'utf8')])));
  return bundledMetadata;
}

function nativeValue(field, decode) {
  if (field === undefined) return absent;
  if (field?.state === 'unknown') return unknown;
  if (field?.state === 'not_applicable') return inapplicable;
  if (field?.state !== 'known') invalid('invalid native field availability');
  return known(decode(field.value));
}

function enumValue(value, values, field) {
  if (!values.has(value)) invalid('unsupported ' + field + ' value ' + value);
  return value;
}

function readCost(value) {
  if (value?.mode === 'fixed' && Number.isInteger(value.amount) && value.amount >= 0 && value.amount <= 2147483647)
    return { kind: 'fixed', amount: value.amount };
  if ((value?.mode === 'x' || value?.mode === 'none') && value.amount === null) return { kind: value.mode };
  invalid('invalid native static cost');
}

function readNativeFields(profile, source) {
  const fields = profile.native;
  if (!isObject(fields)) invalid('invalid native fields for ' + profile.model_id);
  const category = (field, key) => nativeValue(fields[field], value => {
    const values = source.categories.get(key);
    if (!values) invalid('missing category ' + key);
    return enumValue(value, values, key);
  });
  const simple = (field, values) => nativeValue(fields[field], value => enumValue(value, values, field));
  const collection = (field, values) => nativeValue(fields[field], value => {
    const members = uniqueStrings(value, field);
    for (const member of members) enumValue(member, values, field);
    return [...members].sort();
  });
  const poolIds = () => nativeValue(fields.pool_ids, value => {
    const members = uniqueStrings(value, 'pool member');
    for (const id of members) {
      if (!source.ids.has(id) || !id.startsWith(profile.kind + '_POOL.')) invalid('unknown native pool ' + id);
    }
    return [...members].sort();
  });
  switch (profile.kind) {
    case 'CARD': return {
      card_type: category('card_type', 'card:card_type'),
      rarity: category('rarity', 'card:rarity'),
      target_type: category('target_type', 'card:target_type'),
      energy_cost: nativeValue(fields.energy_cost, readCost), star_cost: nativeValue(fields.star_cost, readCost),
      keywords: collection('keywords', cardKeywords), native_tags: collection('tags', cardTags), pool_ids: poolIds(),
    };
    case 'POTION': return {
      rarity: simple('rarity', potionRarity),
      target_type: category('target_type', 'potion:target_type'),
      usage: category('usage', 'potion:usage'),
      pool_ids: poolIds(),
    };
    case 'RELIC': return { rarity: simple('rarity', relicRarity), pool_ids: poolIds() };
    case 'POWER': return { stack_type: category('stack_type', 'power:stack_type') };
  }
}

function exactInventoryNumber(text) {
  const match = typeof text === 'string' && /^(-?)(\d+)(?:\.(\d+))?$/.exec(text);
  if (!match) invalid('invalid inventory numeric parameter');
  const whole = match[2].replace(/^0+(?=\d)/, '');
  const fraction = (match[3] ?? '').replace(/0+$/, '');
  return (whole === '0' && !fraction ? '' : match[1]) + whole + (fraction ? '.' + fraction : '');
}

function checkCanonicalInventory(id, values, inventory, types) {
  const { canonicalState: state, canonicalFields: byName } = inventory;
  if ((state === 'not_applicable') !== (values.state === 'not_applicable'))
    invalid('canonical inventory applicability mismatch for ' + id);
  if (values.state !== 'known') return;
  if (state === 'known' && byName.size !== values.value.length) invalid('canonical field set mismatch for ' + id);
  for (const parameter of values.value) {
    const name = parameter.native_name;
    if (!types.has(parameter.native_type)) invalid('unreviewed native parameter type ' + parameter.native_type);
    const previous = byName.get('native/variable/' + name);
    if (state === 'known' && (!previous || previous.native_type !== parameter.native_type || previous.scope !== 'canonical'))
      invalid('canonical parameter identity mismatch for ' + id + '/' + name);
    if (previous?.status === 0 && parameter.value.state === 'known'
        && exactInventoryNumber(previous.value) !== String(parameter.value.value.value))
      invalid('canonical parameter value mismatch for ' + id + '/' + name);
  }
}

function resolution(states) {
  if (states.every(field => field.state === 'known' || field.state === 'not_applicable')) return 'resolved';
  return states.some(field => field.state === 'known') ? 'partial' : 'unresolved';
}

function freezeTree(value) {
  if (value !== null && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) freezeTree(child);
    Object.freeze(value);
  }
  return value;
}

/**
 * Assemble the complete build-bound DefinitionCatalog once at startup.
 * sources can override the four bundled JSON texts for a verified archive.
 * Persist catalog under catalog.id and use that ID in DecisionSnapshot.
 * The parameter index keeps its own semantic ID and the original native
 * response hash for provenance. This index is separate from run compendium
 * and unlock state.
 */
export function buildCliDefinitionCatalog(text, { gameSha256, sources } = {}) {
  const source = metadata(sources);
  const allowed = [source.parameters.gameSha256];
  if (source.parameters.id === reviewedManifest && source.parameters.gameSha256 === patchedGame) allowed.push(originalGame);
  if (gameSha256 !== undefined && !allowed.includes(gameSha256)) invalid('game SHA does not match the parameter manifest');
  const native = readCliStaticCatalog(text, { gameSha256: gameSha256 ?? allowed });
  const profiles = indexBy(native.catalog.profiles, 'model_id', 'native static definition');
  checkIdentitySet(source.ids, profiles, 'native static catalog');
  const definitions = [...source.ids].sort().map(id => {
    const profile = profiles.get(id);
    const inventory = source.definitions.get(id);
    if (profile.kind !== inventory.kind) invalid('definition kind mismatch for ' + id);
    const canonical_parameters = native.canonicalParameters(id);
    checkCanonicalInventory(id, canonical_parameters, inventory, source.parameters.types);
    const refs = inventory.references;
    const labels = source.labels.byModel.get(id);
    // Both sources record positive evidence. Empty lists do not conclude
    // that there are no mechanics or direct references.
    const accepted_tags = labels ? known([...labels.tags].sort()) : unknown;
    const references = refs.length ? known([...refs]) : unknown;
    const evidence = new Set(labels?.evidence);
    if (refs.length) evidence.add(source.parameters.inventoryHash);
    const parsed = readNativeFields(profile, source);
    const states = [canonical_parameters, accepted_tags, references, ...Object.values(parsed ?? {})];
    if (canonical_parameters.state === 'known') states.push(...canonical_parameters.value.map(row => row.value));
    return {
      id, native_kind: profile.kind, resolution: resolution(states), canonical_parameters,
      accepted_tags, references, evidence: [...evidence].sort(), kind: parsed ? profile.kind.toLowerCase() : 'other',
      ...(parsed ? { native: parsed } : {}),
    };
  });
  const categories = [...source.categories].sort(([a], [b]) => order(a, b))
    .map(([field, values]) => ({ field, values: [...values].sort() }));
  const value = {
    game_build: gameBuild, definitions, categories, parameter_sources_id: source.parameters.id,
    accepted_tag_vocabulary: [...source.labels.vocabulary],
  };
  const id = sha256(canonicalJson({ kind: 'definition_catalog', value }));
  return Object.freeze({
    catalog: freezeTree({ id, ...value }),
    runtimeIdentity: freezeTree(native.catalog.runtime_identity),
    canonicalCardParameters: Object.freeze({ ...native.canonicalCardParameters, catalog_id: id }),
  });
}
