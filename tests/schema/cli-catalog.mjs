import assert from 'node:assert/strict';
import { parseObservationFixture } from './observation-fixture.mjs';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { buildCliDefinitionCatalog, cliProgressProfile, cliRuntimeHashes } from '../../src/schema/cli-catalog.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { canonicalJson } from '../../src/schema/shared-assets.mjs';

const hash = text => createHash('sha256').update(text, 'utf8').digest('hex');
const gameSha256 = 'a'.repeat(64);
const canonicalDecimal = '1.1234567890123456789012345678';
const dynamicType = 'MegaCrit.Sts2.Core.Localization.DynamicVars.DynamicVar';
const known = value => ({ state: 'known', value });
const unknown = { state: 'unknown' };
const absent = { state: 'not_provided' };
const inapplicable = { state: 'not_applicable' };

function fixture(edit = () => {}) {
  const category = {
    type: 'catalog', schema: 'autospire-catalog-v1', game_build: '24724944',
    model_ids: ['MONSTER.TEST', 'CARD.TEST', 'CARD.EMPTY', 'POWER.TEST', 'CARD_POOL.TEST'],
    categories: {
      'card:card_type': ['Skill', 'Power'], 'card:rarity': ['Rare', 'Common'],
      'card:target_type': ['Self', 'None'], 'power:stack_type': ['Single', 'Counter'],
    },
  };
  const inventory = {
    schema: 'wide-entity-design-source-inventory-v1', source_sha256: 'b'.repeat(64),
    status_codes: { 0: 'known', 1: 'unknown', 2: 'not_applicable' },
    definitions: category.model_ids.map(model_id => {
      const kind = model_id.split('.')[0];
      const fields = [{ key: 'native/canonical_variables', status: kind === 'CARD' ? 0 : kind === 'POWER' ? 1 : 2 }];
      if (model_id === 'CARD.TEST') fields.push({
        key: 'native/variable/Exact', native_type: dynamicType, scope: 'canonical', value: canonicalDecimal, status: 0,
      });
      return { model_id, kind, fields, direct_references: model_id === 'CARD.TEST' ? ['POWER.TEST'] : [] };
    }),
  };
  const parameterSources = {
    schema: 'autospire-native-parameter-sources-v1', game_build: '24724944', unresolved: [],
    coverage_kind: 'test data', emitter_paths: ['src/fixture.cs'],
    native_dynamic_types: [dynamicType], generic_dynamic_types: [],
    type_inventory: { native_source: 'case/native', canonical_source: 'case/inventory', rule: 'test source' },
    sources: [
      { path: 'case/inventory', sha256: null, symbols: [] },
      { path: 'case/native', sha256: 'c'.repeat(64), symbols: ['DynamicVar'] },
      { path: 'vendor/sts2-cli/lib/sts2.dll', sha256: gameSha256, symbols: [] },
      { path: 'src/fixture.cs', sha256: 'c'.repeat(64), symbols: ['CanonicalFixture'] },
    ],
    producers: [{ id: 'sts2.dynamic_vars', key_rule: 'dynamic_var_name', type_rule: 'dynamic_var',
      scopes: ['canonical'], binding_rule: 'producer_type_name' }],
    value_rules: { number: 'exact', boolean: 'typed', audit_text: 'separate', calculated_base: 'unknown' },
    name_sources: [{ rule: 'dynamic_var_name', symbols: ['DynamicVar'], description: 'test source' }],
    boundary_cases: [],
  };
  const mechanismTags = {
    schema: 'autospire-reviewed-mechanism-tags-v1', game_build: '24724944',
    provenance: { catalog_sha256: null, native_source_sha256: 'c'.repeat(64), source_bundle_sha256: 'd'.repeat(64) },
    vocabulary: { labels: [{ id: 1, code: 'trigger.test' }, { id: 0, code: 'operation.test' }] },
    reviewed_model_ids: ['CARD.TEST', 'CARD.EMPTY'],
    accepted_labels: [{ model_id: 'CARD.TEST', code: 'operation.test', result_id: 'e'.repeat(64), evidence: ['ledger'] }],
    evidence_sources: { ledger: { origin: 'case/native#L20', role: 'native', sha256: 'f'.repeat(64) } },
  };
  const staticFrame = {
    type: 'static_catalog', schema: 'autospire-native-static-catalog-v1', game_build: '24724944',
    runtime_identity: { game: { sha256: gameSha256, path: '/usr/test/sts2.dll' },
      headless: { sha256: 'f'.repeat(64), module_version_id: 'a' } },
    profiles: category.model_ids.map(model_id => {
      const kind = model_id.split('.')[0];
      let native = {};
      let canonical_variables = inapplicable;
      if (kind === 'CARD') {
        const live = model_id === 'CARD.TEST';
        native = { card_type: known(live ? 'Power' : 'Skill'), rarity: known(live ? 'Rare' : 'Common'),
          target_type: known(live ? 'Self' : 'None'), energy_cost: live ? known({ mode: 'fixed', amount: 3 }) : unknown,
          star_cost: known({ mode: 'none', amount: null }), tags: known([]),
          keywords: known(live ? ['Ethereal'] : []), pool_ids: known(live ? ['CARD_POOL.TEST'] : []) };
        canonical_variables = known(live ? [{ name: 'Exact', native_type: dynamicType, base_value: known('DECIMAL_TOKEN') }] : []);
      }
      if (kind === 'POWER') canonical_variables = unknown;
      return { model_id, kind, native, canonical_variables };
    }),
  };
  edit({ category, inventory, parameterSources, mechanismTags, staticFrame });
  const categories = JSON.stringify(category);
  const inventoryText = JSON.stringify(inventory);
  mechanismTags.provenance.catalog_sha256 = hash(categories);
  mechanismTags.provenance.vocabulary_sha256 = hash(canonicalJson(mechanismTags.vocabulary.labels));
  parameterSources.sources[0].sha256 = hash(inventoryText);
  return {
    text: JSON.stringify(staticFrame).replace('"DECIMAL_TOKEN"', canonicalDecimal),
    options: { gameSha256, sources: {
      categories, inventory: inventoryText, mechanismTags: JSON.stringify(mechanismTags),
      parameterSources: JSON.stringify(parameterSources),
    } },
  };
}

const compile = ({ text, options } = fixture()) => buildCliDefinitionCatalog(text, options);

test('catalog packs exact canonical facts with stable full, subset, and raw identities', () => {
  const input = fixture();
  const { catalog, canonicalCardParameters } = compile(input);
  const { id, ...value } = catalog;
  assert.equal(id, hash(canonicalJson({ kind: 'definition_catalog', value })));
  assert.equal(canonicalCardParameters.catalog_id, id);
  const fromPublication = buildCliDefinitionCatalog(input.text, { sources: input.options.sources });
  assert.equal(fromPublication.catalog.id, id);
  assert.deepEqual(cliRuntimeHashes(fromPublication.runtimeIdentity), { engine: 'f'.repeat(64), game: gameSha256 });
  assert.equal(cliProgressProfile(fromPublication.runtimeIdentity), null);
  const copy = { source: 'native_progress_copy', sha256: '9'.repeat(64) };
  assert.deepEqual(cliProgressProfile({ progress_profile: copy }), copy);
  assert.deepEqual(cliProgressProfile({ progress_profile: { source: 'isolated_default' } }), { source: 'isolated_default' });
  assert.throws(() => cliProgressProfile({ progress_profile: { ...copy, path: '/private/save' } }), /progress profile/);
  assert.throws(() => cliProgressProfile({ progress_profile: { source: 'native_progress_copy' } }), /progress profile/);
  assert.throws(() => cliRuntimeHashes({ game: { sha256: gameSha256 } }), /runtime assembly hashes/);
  assert.equal(canonicalCardParameters.source_id, hash(input.text));
  assert.notEqual(canonicalCardParameters.id, id);
  assert.equal(catalog.parameter_sources_id, hash(input.options.sources.parameterSources));
  assert.deepEqual(JSON.parse(JSON.stringify(catalog)), catalog);
  const relocated = compile(fixture(({ staticFrame }) => {
    staticFrame.runtime_identity.game.path = '/another/sts2.dll';
    staticFrame.runtime_identity.headless.module_version_id = 'machine-specific';
    staticFrame.profiles.reverse();
  }));
  assert.deepEqual(relocated.catalog, catalog);
  assert.equal(relocated.canonicalCardParameters.id, canonicalCardParameters.id);
  assert.notEqual(relocated.canonicalCardParameters.source_id, canonicalCardParameters.source_id);
  assert.ok(Object.isFrozen(catalog.definitions[0]));
  assert.deepEqual(catalog.accepted_tag_vocabulary, ['operation.test', 'trigger.test']);

  const model = new Map(catalog.definitions.map(definition => [definition.id, definition]));
  const card = model.get('CARD.TEST');
  assert.deepEqual(card.native.energy_cost, known({ kind: 'fixed', amount: 3 }));
  assert.deepEqual(card.native.star_cost, known({ kind: 'none' }));
  assert.deepEqual(card.native.pool_ids, known(['CARD_POOL.TEST']));
  assert.deepEqual(card.references, known(['POWER.TEST']));
  assert.deepEqual(card.accepted_tags, known(['operation.test']));
  assert.deepEqual(card.evidence, [hash(input.options.sources.inventory), 'f'.repeat(64)].sort());
  assert.deepEqual(card.canonical_parameters, canonicalCardParameters.get(card.id));
  assert.deepEqual(card.canonical_parameters.value[0].value, known({ kind: 'decimal', value: canonicalDecimal }));
  const empty = model.get('CARD.EMPTY');
  assert.deepEqual(empty.canonical_parameters, known([]));
  assert.deepEqual(empty.native.pool_ids, known([]));
  assert.deepEqual(empty.accepted_tags, unknown);
  assert.deepEqual(empty.references, unknown);
  assert.deepEqual(empty.native.energy_cost, unknown);
  assert.equal(empty.resolution, 'partial');
  assert.deepEqual(model.get('POWER.TEST').native.stack_type, absent);
  assert.deepEqual(model.get('POWER.TEST').canonical_parameters, unknown);
  assert.deepEqual(model.get('MONSTER.TEST').canonical_parameters, inapplicable);
  assert.equal(model.get('MONSTER.TEST').native_kind, 'MONSTER');
  assert.equal(model.get('MONSTER.TEST').kind, 'other');
  assert.equal(model.get('MONSTER.TEST').resolution, 'unresolved');
});

test('catalog rejects a missing, extra, or duplicate model in any complete definition source', () => {
  assert.throws(() => compile(fixture(({ category }) => category.model_ids.shift())), /unexpected MONSTER.TEST/);
  assert.throws(() => compile(fixture(({ category }) => category.model_ids.push('MONSTER.EXTRA'))), /missing MONSTER.EXTRA/);
  assert.throws(() => compile(fixture(({ category }) => category.model_ids.push('MONSTER.TEST'))), /duplicate registered model/);
  for (const [name, field] of [['inventory', 'definitions'], ['staticFrame', 'profiles']]) {
    assert.throws(() => compile(fixture(data => data[name][field].shift())), /missing MONSTER.TEST/);
    assert.throws(() => compile(fixture(data => data[name][field].push({
      ...data[name][field][0], model_id: 'MONSTER.EXTRA',
    }))), /unexpected MONSTER.EXTRA/);
    assert.throws(() => compile(fixture(data => data[name][field].push(data[name][field][0]))), /duplicate|repeated/);
  }
});

test('catalog refuses inconsistent source identity, unresolved rules, and unaudited labels or references', () => {
  const input = fixture();
  assert.throws(() => compile({ ...input, options: { ...input.options, gameSha256: 'b'.repeat(64) } }), /game SHA/);
  const original = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
  const unreviewed = fixture(({ parameterSources, staticFrame }) => {
    parameterSources.sources.find(source => source.path === 'vendor/sts2-cli/lib/sts2.dll').sha256 =
      '6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711';
    staticFrame.runtime_identity.game.sha256 = original;
  });
  assert.throws(() => buildCliDefinitionCatalog(unreviewed.text, { sources: unreviewed.options.sources }), /different game build or identity/);
  assert.throws(() => compile(fixture(({ staticFrame }) => {
    staticFrame.runtime_identity.game.sha256 = 'b'.repeat(64);
  })), /different game build or identity/);
  assert.throws(() => compile({ ...input, options: { ...input.options, sources: {
    ...input.options.sources, inventory: input.options.sources.inventory + ' ',
  } } }), /inventory digest/);
  assert.throws(() => compile(fixture(({ parameterSources }) => {
    parameterSources.unresolved.push('native type not reviewed');
  })), /manifest build or coverage/);
  assert.throws(() => compile(fixture(({ inventory }) => {
    inventory.definitions.find(row => row.model_id === 'CARD.TEST').fields[1].value = '9';
  })), /canonical parameter value mismatch/);
  assert.throws(() => compile(fixture(({ inventory }) => {
    inventory.definitions[0].direct_references.push('CARD.UNREGISTERED');
  })), /unregistered direct reference/);
  assert.throws(() => compile(fixture(({ mechanismTags }) => {
    mechanismTags.accepted_labels[0].model_id = 'MONSTER.TEST';
  })), /outside the reviewed models or vocabulary/);
  assert.throws(() => compile(fixture(({ mechanismTags }) => {
    delete mechanismTags.evidence_sources.ledger;
  })), /invalid label evidence/);
  const alteredLabels = JSON.parse(input.options.sources.mechanismTags);
  alteredLabels.vocabulary.labels[0].code = 'trigger.unbound';
  assert.throws(() => compile({ ...input, options: { ...input.options, sources: {
    ...input.options.sources, mechanismTags: JSON.stringify(alteredLabels),
  } } }), /vocabulary digest mismatch/);
});

const nativeFixture = process.env.AUTOSPIRE_CARD_PUBLICATION_FIXTURE;
test('the complete bundled sources agree with the native registry and support genuine observations', {
  skip: !nativeFixture && 'Set AUTOSPIRE_CARD_PUBLICATION_FIXTURE to the captured native card-presentation sample',
}, t => {
  const data = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
  const { catalog, canonicalCardParameters } = buildCliDefinitionCatalog(data.catalog, { gameSha256: data.game_sha256 });
  const reviewedGames = [
    '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4',
    '6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711',
  ];
  assert.ok(reviewedGames.includes(data.game_sha256));
  const other = reviewedGames.find(hash => hash !== data.game_sha256);
  // Substitute only the capture's declared identity, preserving every numeric
  // token. A caller that pins the original capture must still reject the change.
  const counterpart = data.catalog.replace(data.game_sha256, other);
  const paired = buildCliDefinitionCatalog(counterpart);
  assert.equal(paired.catalog.id, catalog.id);
  assert.equal(paired.canonicalCardParameters.game_sha256, other);
  assert.notEqual(paired.canonicalCardParameters.source_id, canonicalCardParameters.source_id);
  assert.throws(() => buildCliDefinitionCatalog(counterpart, { gameSha256: data.game_sha256 }), /different game build or identity/);
  const unreviewed = data.catalog.replace(data.game_sha256, '0'.repeat(64));
  assert.throws(() => buildCliDefinitionCatalog(unreviewed), /different game build or identity/);
  assert.equal(catalog.definitions.length, 1660);
  assert.equal(catalog.accepted_tag_vocabulary.length, 58);
  assert.equal(catalog.definitions.flatMap(model => model.accepted_tags.value ?? []).length, 3842);
  assert.equal(catalog.definitions.filter(model => model.references.state === 'known').length, 653);
  const allCanonical = catalog.definitions.flatMap(model => model.canonical_parameters.value ?? []);
  assert.equal(allCanonical.filter(field => field.value.state === 'known').length, 1194);
  assert.equal(allCanonical.filter(field => field.value.state === 'unknown').length, 79);
  for (const wire of ['ordinary', 'policy']) {
    const source = readCliDecision(data[wire]);
    const result = projectCliObservation(source, bindCliActions(source), { canonicalCardParameters });
    assert.equal(Object.hasOwn(result, 'compendium'), false);
    assert.ok(result.player.deck.value.value.groups.every(group => group.description.canonical_parameters === undefined));
  }
  t.diagnostic(JSON.stringify({
    catalog_id: catalog.id, catalog_bytes: Buffer.byteLength(JSON.stringify(catalog)),
    canonical_card_parameters_id: canonicalCardParameters.id, source_id: canonicalCardParameters.source_id,
  }));
});
