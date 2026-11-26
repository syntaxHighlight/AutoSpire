import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation, readCliCanonicalCardParameters } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const gameSha256 = 'a'.repeat(64);
const known = value => ({ state: 'known', value });
const unknown = { state: 'unknown' };
const absent = { state: 'not_provided' };
const upgraded = '1.1234567890123456789012345678';
const effect = (kind, amount) => ({ kind, amount });
const stat = (scope, value) => ({
  field_key: 'Damage', namespace: 'sts2.dynamic_vars', source_ref: 'test-card', native_type: 'DamageVar',
  scope, availability: 'known', target_ref: null, value,
});

function staticResponse(variables, path = '/captured/save/sts2.dll') {
  return JSON.stringify({
    type: 'static_catalog', schema: 'autospire-native-static-catalog-v1', game_build: '24724944',
    runtime_identity: { game: { sha256: gameSha256, path } },
    profiles: [{ kind: 'CARD', model_id: 'CARD.BASH', canonical_variables: variables }],
  }).replace('"RAW_DECIMAL"', upgraded);
}

function makeFrame({ upgrade, canonical, keywords = ['Exhaust'], names = {} } = {}) {
  const row = {
    ref: 'test-card', kind: 'CARD.BASH', zone: 'deck', index: null, upgrade: 0,
    cost: 1, cost_kind: 'fixed', star_cost: null, star_cost_kind: 'not_applicable',
    card_type: 'Attack', target_type: 'AnyEnemy', rarity: 'Basic', keywords,
    stats: [stat('instance_base', '6'), ...(canonical === undefined ? [] : [stat('canonical', canonical)])],
    enchantment: effect('ENCHANTMENT.VIGOROUS', 1),
    affliction: effect('AFFLICTION.HEXED', 0),
    ...(upgrade && { after_upgrade: upgrade }),
  };
  const state = {
    type: 'decision', decision: 'combat_play', context: { room_type: 'Monster', act: 1, floor: 1, ascension: 0 },
    player: { hp: 70, max_hp: 80, block: 0, gold: 0, max_potion_count: 3,
      deck: [{ id: 'CARD.BASH', ...names }] },
    round: 1, energy: 3, max_energy: 3,
  };
  return {
    ...state, autospire: {
      schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2', revision: 'test',
      cards: [row], enemies: [], effects: [], relics: [], potions: [], map: [],
      character: 'CHARACTER.IRONCLAD',
      legal_actions: [{ parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} } }],
    },
  };
}

function project(frame, canonicalCardParameters) {
  const decision = readCliDecision(frame);
  return projectCliObservation(decision, bindCliActions(decision), { canonicalCardParameters });
}

function deckGroups(observation) {
  return observation.player.deck.value.value.groups;
}

test('canonical parameter lookup preserves numeric tokens and retains current evidence where the catalog is unknown', () => {
  const field = base_value => ({ name: 'Damage', native_type: 'DamageVar', base_value });
  const index = raw => readCliCanonicalCardParameters(raw, { gameSha256 });
  const exactParameters = known([field(known('RAW_DECIMAL'))]);
  const catalog = index(staticResponse(exactParameters));
  const otherPath = index(staticResponse(exactParameters, '/elsewhere/sts2.dll'));
  assert.notEqual(catalog.source_id, otherPath.source_id);
  assert.equal(catalog.id, otherPath.id);
  const expected = known({ kind: 'decimal', value: upgraded });
  assert.deepEqual(catalog.get('CARD.BASH').value[0].value, expected);
  assert.throws(() => readCliCanonicalCardParameters(staticResponse(exactParameters),
    { gameSha256: 'b'.repeat(64) }), /different game build or identity/);

  const frame = makeFrame({ canonical: upgraded });
  for (const missing of [undefined, index(staticResponse(unknown)), index(staticResponse(known([field(unknown)])))]) {
    const description = deckGroups(project(frame, missing))[0].description;
    assert.deepEqual(description.canonical_parameters.value[0].value, expected);
    assert.deepEqual(description.parameters.instance_base.value[0].value, known({ kind: 'decimal', value: '6' }));
  }
  assert.equal(deckGroups(project(frame, catalog))[0].description.canonical_parameters, undefined);
  assert.throws(() => project(makeFrame({ canonical: '3' }), catalog), /disagrees with the bound definition/);

  const empty = index(staticResponse(known([])));
  assert.deepEqual(empty.get('CARD.BASH'), known([]));
  assert.equal(deckGroups(project(makeFrame(), empty))[0].description.canonical_parameters, undefined);
  assert.equal(deckGroups(project(makeFrame()))[0].description.canonical_parameters, undefined);
});

test('an exact upgrade preserves Decimal overrides, common numeric fractions, and the complete keyword list', () => {
  const newStats = { stats: { damage: Number(upgraded) }, stats_encoding: 'decimal_number_with_overrides_v1',
    exact_stats: { damage: upgraded }, keywords: ['Innate'] };
  const preview = changes => deckGroups(project(makeFrame({ upgrade: { ...newStats, ...changes } })))[0].views.value[0].card;
  assert.deepEqual(preview().parameters.instance_base.value[0].value, known({ kind: 'decimal', value: upgraded }));
  assert.deepEqual(preview().keywords, known(['Innate']));
  const common = preview({ stats: { damage: 1.5 }, exact_stats: undefined,
    keywords: [], removed_keywords: ['Exhaust'] });
  assert.deepEqual(common.parameters.instance_base.value[0].value, known({ kind: 'decimal', value: '1.5' }));
  assert.deepEqual(common.keywords, known([]));
  assert.throws(() => preview({ removed_keywords: ['Exhaust'] }), /keyword.*disagree/);
  assert.throws(() => preview({ exact_stats: { damage: '2' } }), /compatibility number/);
  assert.throws(() => preview({ exact_stats: undefined }), /missing exact upgrade/);
});

test('historical Decimal numbers without precision evidence remain unknown', () => {
  const rounded = JSON.parse('1.0000000000000000000000000001');
  assert.equal(rounded, 1);
  const value = upgrade => deckGroups(project(makeFrame({ upgrade })))[0].views.value[0].card.parameters.instance_base.value[0].value;
  assert.deepEqual(value({ stats: { damage: rounded }, keywords: ['Exhaust'] }), unknown);
  assert.deepEqual(value({ stats: { damage: 1.5 } }), unknown);
  assert.deepEqual(value({ stats: { damage: 9 } }), unknown);
});

test('effect titles come from the same card display and stay absent when the display supplies no titles', () => {
  const names = { enchantment: 'Vigorous', affliction: '[gold]Hexed[/gold]' };
  const ordinary = deckGroups(project(makeFrame({ names })))[0].description;
  assert.deepEqual(ordinary.enchantment.value.title, known([{ kind: 'text', text: 'Vigorous', emphasis: 'plain' }]));
  assert.deepEqual(ordinary.affliction.value.title, known([{ kind: 'text', text: 'Hexed', emphasis: 'highlight' }]));
  const policy = deckGroups(project(makeFrame()))[0].description;
  assert.deepEqual(policy.enchantment.value.title, absent);
  assert.deepEqual(policy.affliction.value.title, absent);
  assert.deepEqual(policy.enchantment.value.definition, ordinary.enchantment.value.definition);
  assert.deepEqual(policy.affliction.value.amount, ordinary.affliction.value.amount);
});

const nativeFixture = process.env.AUTOSPIRE_CARD_PUBLICATION_FIXTURE;
test('native ordinary and policy card displays preserve exact previews and respect canonical unknowns', {
  skip: !nativeFixture && 'Set AUTOSPIRE_CARD_PUBLICATION_FIXTURE to the captured native card-presentation sample',
}, t => {
  const fixture = parseObservationFixture(readFileSync(nativeFixture, 'utf8'));
  const index = readCliCanonicalCardParameters(fixture.catalog, { gameSha256: fixture.game_sha256 });
  const tankCanonical = index.get('CARD.TANK').value;
  assert.deepEqual(tankCanonical.map(row => [row.native_name, row.value.value.value]),
    [['DamageDecrease', '0.5'], ['DamageIncrease', '1.5']]);
  for (const wire of ['ordinary', 'policy']) {
    const frame = fixture[wire];
    const groups = deckGroups(project(frame, index));
    const rows = frame.autospire.cards;
    const uncertain = rows.filter(row => fixture.uncertain.includes(row.kind.slice('CARD.'.length)));
    assert.equal(uncertain.length, 45);
    let unknownSets = 0, unknownFields = 0;
    for (const row of uncertain) {
      const fieldSet = index.get(row.kind);
      const published = row.stats.filter(field => field.scope === 'canonical');
      if (fieldSet.state === 'unknown') {
        unknownSets++;
        assert.deepEqual(published, []);
      } else {
        for (const field of fieldSet.value.filter(stat => stat.value.state === 'unknown')) {
          unknownFields++;
          assert.equal(published.find(stat => stat.field_key === field.native_name)?.availability, 'unknown');
        }
      }
    }
    assert.deepEqual([unknownSets, unknownFields], [2, 43]);
    assert.ok(groups.every(group => group.description.canonical_parameters === undefined));

    const rawTank = rows.filter(row => row.kind === 'CARD.TANK');
    assert.deepEqual(rawTank.map(row => row.after_upgrade.stats.damagedecrease), [0.5, 500000000]);
    const displayTank = frame.player.deck.filter(row => row.id === 'CARD.TANK');
    assert.deepEqual(displayTank.map(row => row.after_upgrade.stats), rawTank.map(row => row.after_upgrade.stats));
    assert.deepEqual(rawTank.map(row => row.after_upgrade.exact_stats), [
      { damageincrease: '1.6234567890123456789012345678' },
      { damagedecrease: '500000000.00000000000000000001' },
    ]);
    const tanks = groups.filter(group => group.description.definition.value === 'CARD.TANK');
    assert.deepEqual(new Set(tanks.flatMap(group => group.views.value[0].card.parameters.instance_base.value
      .map(row => row.value.value.value))),
    new Set(['0.5', '1.5', '1.6234567890123456789012345678', '500000000.00000000000000000001']));
    const discovery = groups.find(group => group.description.definition.value === 'CARD.DISCOVERY');
    assert.deepEqual(discovery.description.keywords, known(['Exhaust']));
    assert.deepEqual(discovery.views.value[0].card.keywords, known([]));

    const bash = groups.find(group => group.description.definition.value === 'CARD.BASH').description;
    const title = text => known([{ kind: 'text', text, emphasis: 'plain' }]);
    assert.deepEqual(bash.enchantment.value.title, wire === 'ordinary' ? title('Vigorous') : absent);
    assert.deepEqual(bash.affliction.value.title, wire === 'ordinary' ? title('Hexed') : absent);
  }
  t.diagnostic(JSON.stringify({ producer_id: fixture.headless_sha256, game_sha256: index.game_sha256,
    source_id: index.source_id, canonical_card_parameters_id: index.id }));
});
