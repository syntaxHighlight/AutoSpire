import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { canonicalJson, createCardGroupKey } from './shared-assets.mjs';

const unknown = Object.freeze({ state: 'unknown' });
const absent = Object.freeze({ state: 'not_provided' });
const inapplicable = Object.freeze({ state: 'not_applicable' });
const known = value => ({ state: 'known', value });
const inline = value => ({ kind: 'inline', value });
const combatPileZones = new Set(['draw', 'discard', 'exhaust']);
const cardZones = new Set(['deck', 'hand', 'play', 'offer', ...combatPileZones]);
const ancientMapIcons = new Set([
  'EVENT.NEOW', 'EVENT.DARV', 'EVENT.NONUPEIPE', 'EVENT.OROBAS',
  'EVENT.PAEL', 'EVENT.TANX', 'EVENT.TEZCATARA', 'EVENT.VAKUU',
]);
const gloryBossIcons = new Set(['ENCOUNTER.AEONGLASS_BOSS', 'ENCOUNTER.QUEEN_BOSS', 'ENCOUNTER.TEST_SUBJECT_BOSS']);
const topBarBossIcons = new Set([
  ...gloryBossIcons,
  'ENCOUNTER.CEREMONIAL_BEAST_BOSS', 'ENCOUNTER.THE_KIN_BOSS', 'ENCOUNTER.VANTOM_BOSS',
  'ENCOUNTER.LAGAVULIN_MATRIARCH_BOSS', 'ENCOUNTER.SOUL_FYSH_BOSS', 'ENCOUNTER.WATERFALL_GIANT_BOSS',
  'ENCOUNTER.KAISER_CRAB_BOSS', 'ENCOUNTER.KNOWLEDGE_DEMON_BOSS', 'ENCOUNTER.THE_INSATIABLE_BOSS',
]);
// Native CardRarity numeric order, used by NCardPileScreen.OnPileContentsChanged.
const drawRarityOrder = new Map(['None', 'Basic', 'Common', 'Uncommon', 'Rare', 'Ancient',
  'Event', 'Token', 'Status', 'Curse', 'Quest'].map((rarity, index) => [rarity, index]));
const healthModes = new Set(['dead', 'hidden', 'numbers', 'normal', 'infinite_with_numbers', 'infinite_without_numbers']);
const parameterStates = new Map([['known', null], ['unknown', unknown],
  ['not_applicable', inapplicable], ['not_provided', absent]]);
const textEmphasis = new Map([['gold', 'highlight'], ['blue', 'highlight'], ['purple', 'highlight'],
  ['red', 'negative'], ['green', 'positive'], ['gray', 'disabled'], ['grey', 'disabled']]);
const unresolvedTemplate = /\{[^}]+\}/;
const disclosureEnums = {
  card_type: new Set(['Attack', 'Curse', 'None', 'Power', 'Quest', 'Skill', 'Status']),
  rarity: new Set(['None', 'Basic', 'Common', 'Uncommon', 'Rare', 'Ancient', 'Event', 'Token', 'Status', 'Curse', 'Quest']),
  target_type: new Set(['AllAllies', 'AllEnemies', 'AnyAlly', 'AnyEnemy', 'AnyPlayer', 'None', 'Osty', 'RandomEnemy', 'Self', 'TargetedNoCreature']),
  cost_kind: new Set(['fixed', 'x', 'unplayable']),
  star_cost_kind: new Set(['fixed', 'x', 'not_applicable']),
};
const disclosureKeywords = new Set(['Exhaust', 'Ethereal', 'Innate', 'Unplayable', 'Retain', 'Sly', 'Eternal']);
const exactUpgradeEncoding = 'decimal_number_with_overrides_v1';

function publicationError(message) {
  throw new TypeError('Invalid CLI observation: ' + message);
}

function stringField(value) {
  if (value === undefined) return absent;
  if (value === null) return unknown;
  if (typeof value !== 'string' || value.length === 0) publicationError('expected a nonempty string');
  return known(value);
}

function intField(value, missing = unknown) {
  if (value === undefined) return absent;
  if (value === null) return missing;
  if (!Number.isInteger(value) || value < -2147483648 || value > 2147483647) {
    publicationError('expected an Int32');
  }
  return known(value === 0 ? 0 : value);
}

function boolField(value) {
  if (value === undefined) return absent;
  if (value === null) return unknown;
  if (typeof value !== 'boolean') publicationError('expected a boolean');
  return known(value);
}

function publicText(value) {
  if (typeof value !== 'string' || unresolvedTemplate.test(value)) return absent;
  if (!value.includes('[')) return known(value ? [{ kind: 'text', text: value, emphasis: 'plain' }] : []);
  const runs = [];
  const tags = [];
  function append(text) {
    if (!text) return;
    const emphasis = tags.findLast(tag => textEmphasis.has(tag));
    const style = textEmphasis.get(emphasis) ?? 'plain';
    const previous = runs.at(-1);
    if (previous?.kind === 'text' && previous.emphasis === style) previous.text += text;
    else runs.push({ kind: 'text', text, emphasis: style });
  }
  const markup = /\[(\/?)([a-z][a-z0-9_-]*)(?:=[^\]]*)?\]/gi;
  let position = 0;
  for (let match; (match = markup.exec(value));) {
    append(value.slice(position, match.index));
    const [, closing, rawName] = match;
    const tag = rawName.toLowerCase();
    const end = value.indexOf('[/' + rawName + ']', markup.lastIndex);
    if (closing && tags.includes(tag)) tags.splice(tags.lastIndexOf(tag), 1);
    else if (!closing && (tag === 'img' || tag === 'icon') && end !== -1) {
      const icon = value.slice(markup.lastIndex, end);
      if (icon) runs.push({ kind: 'icon', icon, label: absent });
      markup.lastIndex = end + tag.length + 3;
    } else if (!closing && end !== -1) tags.push(tag);
    else append(match[0]);
    position = markup.lastIndex;
  }
  append(value.slice(position));
  return known(runs);
}

function face(title, description, notes = absent) {
  const titleValue = publicText(title);
  const descriptionValue = publicText(description);
  if (titleValue === absent && descriptionValue === absent && notes === absent) return absent;
  return known(inline({ title: titleValue, description: descriptionValue, notes }));
}

export { face as projectCliPublicFace };

function exactDecimal(text) {
  const match = typeof text === 'string' && /^(-?)(\d+)(?:\.(\d+))?$/.exec(text);
  if (!match) publicationError('invalid exact numeric parameter');
  const [, sign, whole, fraction = ''] = match;
  const leading = whole.replace(/^0+(?=\d)/, '');
  const trailing = fraction.replace(/0+$/, '');
  const coefficient = (leading + trailing).replace(/^0+/, '');
  if (trailing.length > 28 || coefficient.length > 29 ||
      coefficient.length === 29 && coefficient > '79228162514264337593543950335') {
    publicationError('numeric parameter is outside CLR Decimal');
  }
  return (coefficient ? sign : '') + leading + (trailing ? '.' + trailing : '');
}

function parameter(row) {
  const base = {
    producer: row.namespace, native_name: row.field_key, native_type: row.native_type,
    binding_kind: 'none', scope: row.scope,
  };
  if (![base.producer, base.native_name, base.native_type].every(value => typeof value === 'string' && value)) {
    publicationError('incomplete public parameter identity');
  }
  const state = parameterStates.get(row.availability);
  if (state === undefined) publicationError('invalid public parameter availability');
  if (row.metadata?.value_kind === 'text') {
    const value = row.metadata.text_value;
    if (typeof value !== 'string') publicationError('invalid public audit text');
    return { ...base, value_kind: 'audit_text', value: known(value) };
  }
  if (row.metadata?.value_kind === 'boolean') {
    if (state) return { ...base, value_kind: 'boolean', value: state };
    if (row.value !== '0' && row.value !== '1') publicationError('invalid public boolean parameter');
    return { ...base, value_kind: 'boolean', value: known(row.value === '1') };
  }
  if (state) return { ...base, value_kind: 'number', value: state };
  const decimal = exactDecimal(row.value);
  if (row.native_type === 'System.Int32' && decimal.includes('.')) publicationError('nonintegral Int32 parameter');
  const value = row.native_type === 'System.Int32'
    ? { kind: 'integer', value: intField(Number(decimal)).value }
    : { kind: 'decimal', value: decimal };
  return { ...base, value_kind: 'number', value: known(value) };
}

function parameterKey(row) {
  return JSON.stringify([row.producer, row.native_name, row.native_type, row.binding_kind]);
}

function parameterSet(stats, scope, target = null, kind) {
  if (stats == null) return absent;
  let first;
  let indexed;
  for (const row of stats) {
    if (row.scope !== scope || (row.target_ref ?? null) !== target ||
        kind !== undefined && row.preview_kind !== kind) continue;
    const value = parameter(row);
    if (first === undefined) {
      first = value;
      continue;
    }
    indexed ??= new Map([[parameterKey(first), first]]);
    const key = parameterKey(value);
    if (indexed.has(key)) publicationError('duplicate public parameter');
    indexed.set(key, value);
  }
  // A mixed list does not establish completeness for each scope.
  if (indexed) return known([...indexed.keys()].sort(compare).map(key => indexed.get(key)));
  return first === undefined ? absent : known([first]);
}

function parameters(stats, owner, completeBase = false) {
  if (stats != null && owner != null && stats.some(row => row.source_ref !== owner)) {
    publicationError('public parameter references a different owner');
  }
  const base = parameterSet(stats, 'instance_base');
  return {
    instance_base: completeBase && Array.isArray(stats) && base === absent ? known([]) : base,
    instance: parameterSet(stats, 'instance'),
  };
}

function canonicalCardFallback(card, fields) {
  let retain = false;
  let names;
  for (const row of card.stats ?? []) {
    if (row.scope !== 'canonical') continue;
    names ??= new Set();
    if (names.has(row.field_key) || row.source_ref !== card.ref || row.target_ref != null
        || row.namespace !== 'sts2.dynamic_vars' || !parameterStates.has(row.availability))
      publicationError('invalid canonical card parameter binding');
    names.add(row.field_key);
    const expected = fields?.get(row.field_key);
    if (expected?.record.value.state === 'known' && row.availability === 'known') {
      if (row.native_type !== expected.record.native_type || ((row.value !== expected.wire
          || row.metadata?.value_kind !== undefined)
          && !isDeepStrictEqual(parameter(row).value, expected.record.value))) {
        publicationError('canonical card parameter disagrees with the bound definition ' + card.kind + '/' + row.field_key);
      }
    } else if (!expected || row.native_type !== expected.record.native_type
        || row.availability !== expected.record.value.state) retain = true;
  }
  return retain ? parameterSet(card.stats, 'canonical') : undefined;
}

/**
 * Read the static response once against the caller's verified game SHA or
 * set of SHAs. The per-definition index preserves the original Decimal tokens.
 */
export function readCliStaticCatalog(text, { gameSha256 } = {}) {
  const allowed = Array.isArray(gameSha256) ? gameSha256 : [gameSha256];
  if (typeof text !== 'string' || !allowed.length ||
      !allowed.every(hash => typeof hash === 'string' && /^[0-9a-f]{64}$/.test(hash))) {
    publicationError('canonical card parameters require the static response and verified game SHA');
  }
  const catalog = JSON.parse(text, (key, value, context) =>
    key === 'value' && typeof value === 'number' ? context.source : value);
  const loadedGameSha256 = catalog?.runtime_identity?.game?.sha256;
  if (catalog?.type !== 'static_catalog' || catalog.schema !== 'autospire-native-static-catalog-v1'
      || catalog.game_build !== '24724944' || typeof loadedGameSha256 !== 'string' || !allowed.includes(loadedGameSha256)
      || !Array.isArray(catalog.profiles)) publicationError('canonical card catalog has a different game build or identity');
  const applicable = new Set(['CARD', 'ENCHANTMENT', 'EVENT', 'POTION', 'POWER', 'RELIC']);
  const definitions = new Map();
  const cards = new Map();
  for (const model of catalog.profiles) {
    const definition = model.model_id;
    if (typeof model.kind !== 'string' || !model.kind || typeof definition !== 'string'
        || !definition.startsWith(model.kind + '.') || definition.length <= model.kind.length + 1
        || definitions.has(definition)) publicationError('invalid or repeated canonical definition');
    const variables = model.canonical_variables;
    if (!applicable.has(model.kind)) {
      if (variables?.state !== 'not_applicable') publicationError('unexpected canonical definition parameters');
      definitions.set(definition, inapplicable);
      continue;
    }
    let fields;
    let values = unknown;
    if (variables?.state === 'known' && Array.isArray(variables.value)) {
      fields = new Map();
      for (const field of variables.value) {
        const { name, native_type, base_value } = field;
        if (fields.has(name) || !['known', 'unknown'].includes(base_value?.state))
          publicationError('invalid canonical card parameter declaration');
        const result = parameter({
          namespace: 'sts2.dynamic_vars', scope: 'canonical', field_key: name, native_type,
          availability: base_value.state, value: base_value.value,
        });
        if (result.value.state === 'known') Object.freeze(result.value.value);
        Object.freeze(result.value);
        fields.set(name, { record: Object.freeze(result), wire: base_value.value });
      }
      const rows = [...fields.values()].map(field => field.record).sort((a, b) => compare(a.native_name, b.native_name));
      values = Object.freeze(known(Object.freeze(rows)));
    } else if (variables?.state !== 'unknown') publicationError('invalid canonical parameter availability');
    definitions.set(definition, values);
    if (model.kind === 'CARD') cards.set(definition, { fields, values });
  }
  if (!cards.size) publicationError('canonical card catalog is empty');
  const hash = value => createHash('sha256').update(value, 'utf8').digest('hex');
  const ordered = [...cards.keys()].sort().map(key => [key, cards.get(key).values]);
  const canonicalCardParameters = Object.freeze({
    source_id: hash(text),
    id: hash(canonicalJson({ kind: 'canonical_card_parameters',
      value: { game_build: catalog.game_build, game_sha256: loadedGameSha256, definitions: ordered } })),
    game_sha256: loadedGameSha256,
    get(modelId) { return cards.get(modelId)?.values; },
    verify(card) { return canonicalCardFallback(card, cards.get(card.kind)?.fields); },
  });
  return { catalog, canonicalCardParameters, canonicalParameters: modelId => definitions.get(modelId) };
}

/** The canonical card subset alone, for callers without the full definition catalog. */
export function readCliCanonicalCardParameters(text, options) {
  return readCliStaticCatalog(text, options).canonicalCardParameters;
}

function compare(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function cardEffect(row, displayTitle, enchantment = false) {
  if (row === undefined) return absent;
  if (row === null) return known(null);
  const effect = {
    definition: stringField(row.kind), amount: intField(row.amount, inapplicable), title: publicText(displayTitle),
  };
  if (enchantment) {
    let displayed = absent;
    if (row.stats_availability === 'unknown') {
      if (row.stats?.length) publicationError('unknown enchantment description includes parameters');
      displayed = unknown;
    } else if (row.stats_availability === 'known') {
      if (!Array.isArray(row.stats) || row.stats.some(stat => stat.scope !== 'instance' || stat.source_ref !== row.ref)) {
        publicationError('enchantment parameters disagree with their public description');
      }
      displayed = parameterSet(row.stats, 'instance');
      if (!row.stats.length) displayed = known([]);
    } else if (row.stats_availability !== undefined) publicationError('invalid enchantment description availability');
    Object.assign(effect, { status: stringField(row.status), description_key: stringField(row.description_key),
      description_parameters: displayed });
  }
  return known(effect);
}

function cardFacts(row, display, canonicalFallback, replayCount) {
  const costKind = row.cost_kind;
  const starKind = row.star_cost_kind;
  const deferredX = costKind === 'x' && row.zone !== 'hand';
  const liveParameters = parameters(row.stats, row.ref, true);
  if (replayCount !== undefined) {
    const amount = intField(replayCount, inapplicable);
    if (amount.state === 'known' && amount.value <= 0) publicationError('invalid public Replay count');
    const replay = {
      producer: 'sts2.card_replay', native_name: 'GetEnchantedReplayCount', native_type: 'System.Int32',
      binding_kind: 'none', scope: 'instance', value_kind: 'number',
      value: amount.state === 'known' ? known({ kind: 'integer', value: amount.value }) : amount,
    };
    const instance = [...(liveParameters.instance.value ?? []), replay];
    liveParameters.instance = known(instance.sort((left, right) => compare(parameterKey(left), parameterKey(right))));
  }
  return {
    definition: stringField(row.kind),
    card_type: stringField(row.card_type),
    rarity: stringField(row.rarity),
    target_type: stringField(row.target_type),
    cost: { kind: stringField(costKind), amount: deferredX ? unknown
      : intField(row.cost, costKind === 'unplayable' ? inapplicable : unknown) },
    star_cost: starKind === 'not_applicable' ? { kind: inapplicable, amount: inapplicable }
      : { kind: stringField(starKind), amount: starKind === 'x' && row.zone !== 'hand'
        ? unknown : intField(row.star_cost) },
    upgrade: intField(row.upgrade),
    exhaust_on_next_play: boolField(row.exhaust_on_next_play),
    retain_this_turn: boolField(row.retain_this_turn),
    sly_this_turn: boolField(row.sly_this_turn),
    keywords: Array.isArray(row.keywords) ? known([...row.keywords].sort()) : absent,
    enchantment: cardEffect(row.enchantment, display?.enchantment, true),
    affliction: cardEffect(row.affliction, display?.affliction),
    parameters: liveParameters,
    ...(canonicalFallback ? { canonical_parameters: canonicalFallback } : {}),
    face: face(display?.name, display?.description),
  };
}

function detachedCardFace(card, enchantment) {
  if (typeof card?.kind !== 'string' || !/^CARD\..+/.test(card.kind) ||
      Object.entries(disclosureEnums).some(([key, supported]) => !supported.has(card[key])) ||
      !Array.isArray(card.keywords) || card.keywords.some(keyword => !disclosureKeywords.has(keyword)) ||
      new Set(card.keywords).size !== card.keywords.length ||
      [card.name, card.description].some(text => text !== null && typeof text !== 'string')) {
    publicationError('invalid public card result');
  }
  const upgradeLevel = intField(card.upgrade);
  const replayCount = intField(card.replay_count);
  if ([upgradeLevel, replayCount].some(amount => amount.state !== 'known' || amount.value < 0)) {
    publicationError('invalid public card result amount');
  }
  for (const prefix of ['', 'star_']) {
    const kind = card[prefix + 'cost_kind'];
    const cost = card[prefix + 'cost'];
    if (kind === 'fixed' ? intField(cost).state !== 'known' || cost < 0 : cost !== null) {
      publicationError('invalid public card result cost');
    }
  }
  const { kind, card_type, rarity, target_type, upgrade, cost_kind, cost, star_cost_kind, star_cost, keywords } = card;
  return cardFacts({ kind, card_type, rarity, target_type, upgrade, cost_kind, cost, star_cost_kind, star_cost, keywords, enchantment },
    { name: card.name, description: card.description, enchantment: enchantment?.name },
    undefined, replayCount.value === 0 ? null : replayCount.value);
}

export { detachedCardFace as projectCliDetachedCardFace };

/** Preserve the exact public after-face of a native card command preview. */
export function projectCliCardResult(card) {
  return { kind: 'card_result', before: absent, after: known(detachedCardFace(card)), content: absent };
}

export function projectCliCardTransform(originalRef, original, replacement) {
  return { kind: 'card_result', original_ref: originalRef, before: known(detachedCardFace(original)),
    after: known(detachedCardFace(replacement)), content: absent };
}

function cardViews(raw, facts, display) {
  const upgrade = raw.after_upgrade ?? display?.after_upgrade;
  if (!upgrade) return display?.after_upgrade === null ? known([]) : absent;
  const added = upgrade.added_keywords ?? [];
  const removed = upgrade.removed_keywords ?? [];
  function checkedKeywords(values) {
    if (!Array.isArray(values) || values.some(value => !disclosureKeywords.has(value))
        || new Set(values).size !== values.length) publicationError('invalid upgrade preview keywords');
    return values;
  }
  checkedKeywords(added);
  checkedKeywords(removed);
  const delta = facts.keywords.state === 'known'
    ? [...new Set([...facts.keywords.value.filter(value => !removed.includes(value)), ...added])].sort() : null;
  const fullKeywords = upgrade.keywords === undefined ? null : [...checkedKeywords(upgrade.keywords)].sort();
  if (fullKeywords && delta && (Object.hasOwn(upgrade, 'added_keywords') || Object.hasOwn(upgrade, 'removed_keywords'))
      && !isDeepStrictEqual(fullKeywords, delta)) publicationError('upgrade keyword list and changes disagree');
  const keywords = fullKeywords || delta ? known(fullKeywords ?? delta) : absent;
  const previewFields = upgrade.stats ?? {};
  const exact = upgrade.stats_encoding === exactUpgradeEncoding;
  const overrides = upgrade.exact_stats ?? {};
  if ((upgrade.stats_encoding !== undefined && !exact) || (upgrade.exact_stats !== undefined && !exact)
      || Array.isArray(previewFields) || typeof previewFields !== 'object'
      || Array.isArray(overrides) || typeof overrides !== 'object') publicationError('invalid upgrade preview encoding');
  if (exact) {
    for (const [field, value] of Object.entries(overrides)) {
      if (!Object.hasOwn(previewFields, field) || Number(exactDecimal(value)) !== previewFields[field])
        publicationError('upgrade exact parameter disagrees with its compatibility number');
    }
  }
  const previewParameters = (raw.stats ?? []).flatMap(row => {
    if (row.scope !== 'instance_base' || row.metadata?.value_kind !== undefined) return [];
    const key = row.field_key.toLowerCase();
    if (!Object.hasOwn(previewFields, key)) return [];
    const value = previewFields[key];
    if (typeof value !== 'number' || !Number.isFinite(value)) publicationError('invalid upgrade preview parameter');
    if (!exact) return [{ ...row, availability: 'unknown', value: null }];
    if (Object.hasOwn(overrides, key)) return [{ ...row, availability: 'known', value: overrides[key] }];
    if (!Number.isSafeInteger(value) && !(Math.abs(value) <= 1_000_000_000 && Number.isInteger(value * 16)))
      publicationError('missing exact upgrade parameter override');
    return [{ ...row, availability: 'known', value: String(value) }];
  });
  const card = {
    ...facts, cost: { kind: stringField(upgrade.cost_kind), amount: intField(upgrade.cost,
      upgrade.cost_kind === 'unplayable' ? inapplicable : unknown) },
    star_cost: upgrade.star_cost_kind === 'not_applicable'
      ? { kind: inapplicable, amount: inapplicable }
      : { kind: stringField(upgrade.star_cost_kind), amount: intField(upgrade.star_cost) },
    upgrade: facts.upgrade.state === 'known' ? known(facts.upgrade.value + 1) : absent,
    keywords, parameters: parameters(previewParameters, raw.ref), enchantment: absent, affliction: absent,
    face: face(display?.name, upgrade.description),
  };
  return known([{ variant: 'upgrade', certainty: raw.after_upgrade ? 'exact_preview' : 'canonical_preview',
    card, tips: absent }]);
}

function cardPreviews(row, display, enemies, publicCreatures) {
  if (row.zone !== 'hand') return inapplicable;
  const summaries = new Map();
  for (const summary of row.damage_by_target ?? display?.damage_by_target ?? []) {
    const target = enemies.get(summary.target_index);
    if (!target || (summary.target_ref != null && summary.target_ref !== target) || summaries.has(target)) {
      publicationError('attack summary target does not match a public enemy');
    }
    summaries.set(target, known({ per_hit: intField(summary.damage), hits: intField(summary.repeat ?? summary.hits),
      total_damage: intField(summary.total_damage) }));
  }
  const previews = [];
  const seen = new Set();
  for (const stat of row.stats ?? []) {
    if (stat.scope !== 'untargeted_preview' && stat.scope !== 'targeted_preview') continue;
    const key = JSON.stringify([stat.scope, stat.target_ref, stat.preview_kind]);
    if (seen.has(key)) continue;
    seen.add(key);
    const kind = stat.preview_kind;
    if (kind !== 'normal' && kind !== 'multi_creature_targeting') publicationError('invalid public preview kind');
    const target = stat.target_ref ?? null;
    if (stat.scope === 'untargeted_preview') {
      if (target !== null) publicationError('untargeted preview has a target');
      previews.push({ kind, scope: stat.scope, face: absent,
        parameters: parameterSet(row.stats, stat.scope, target, kind) });
    } else {
      const subject = target === 'player' ? { kind: 'player' }
        : publicCreatures.has(target) ? { kind: 'creature', key: target } : null;
      if (!subject) continue;
      const summary = kind === 'multi_creature_targeting' ? summaries.get(target) : undefined;
      previews.push({ kind, scope: stat.scope, target: subject, face: absent,
        parameters: parameterSet(row.stats, stat.scope, target, kind),
        attack_summary: summary ?? absent });
      if (summary) summaries.delete(target);
    }
  }
  for (const [target, attack_summary] of summaries) previews.push({ kind: 'multi_creature_targeting',
    scope: 'targeted_preview', target: { kind: 'creature', key: target }, face: absent, parameters: absent, attack_summary });
  return previews.length ? known(previews) : absent;
}

function mapProjection(publication, context) {
  if (!Array.isArray(publication.map) || publication.map.length === 0) return absent;
  if (!Number.isInteger(context.act) || context.act < 1 || context.act > 3) publicationError('invalid map act');
  const coordinatesByKey = new Map();
  const coordinateKeys = new Set();
  for (const row of publication.map) {
    if (!Number.isInteger(row.row) || row.row < 0 || row.row >= 18 ||
        !Number.isInteger(row.col) || row.col < 0 || row.col >= 7 || typeof row.ref !== 'string' || !row.ref ||
        !Array.isArray(row.children) || typeof row.visited !== 'boolean' || typeof row.current !== 'boolean') {
      publicationError('invalid map node, visibility or edge list');
    }
    const coordKey = row.row * 7 + row.col;
    if (coordinatesByKey.has(row.ref) || coordinateKeys.has(coordKey)) publicationError('duplicate map node');
    coordinatesByKey.set(row.ref, { row: row.row, col: row.col });
    coordinateKeys.add(coordKey);
  }
  const visited = [];
  const questMarkers = [];
  let markerRows = 0;
  let hasAncientIcon = false;
  let current = null;
  const nodes = publication.map.map(row => {
    const position = coordinatesByKey.get(row.ref);
    if (row.visited === true) visited.push(position);
    if (row.current === true) {
      if (current !== null) publicationError('multiple current map coordinates');
      current = position;
    }
    if (row.quest_marker_visible !== undefined) {
      if (typeof row.quest_marker_visible !== 'boolean') publicationError('invalid map quest marker visibility');
      markerRows++;
      if (row.quest_marker_visible) questMarkers.push(position);
    }
    const children = row.children.map(ref => {
      const child = coordinatesByKey.get(ref);
      if (!child) publicationError('unknown map edge endpoint');
      return child;
    });
    const encounter = row.encounter_id == null && row.kind !== 'Boss' ? inapplicable : stringField(row.encounter_id);
    const node = { position, kind: stringField(row.kind), children, encounter };
    if (row.ancient_icon_id !== undefined) {
      if (hasAncientIcon || row.kind !== 'Ancient' || row.row !== 0 || !ancientMapIcons.has(row.ancient_icon_id)) {
        publicationError('invalid Ancient starting map icon');
      }
      node.ancient_icon_id = known(row.ancient_icon_id);
      hasAncientIcon = true;
    } else if (row.kind === 'Ancient') {
      node.ancient_icon_id = absent;
    }
    return node;
  });
  if (markerRows !== 0 && markerRows !== nodes.length) publicationError('incomplete map quest marker publication');
  return known({ layout: inline({ act: context.act, nodes }), current: known(current), visited: known(visited),
    quest_markers: markerRows === 0 ? absent : known(questMarkers) });
}

function healthBarLethalCues(row, { publication, frame }, hp, maxHp) {
  const cues = row.lethal_cues;
  if (cues === undefined) return absent;
  if (publication.health_bar_cues_source !== 'native_health_bar_v1' || row.hp_visibility !== 'numbers' ||
      row.alive === false ||
      !Number.isInteger(hp) || hp <= 0 || !Number.isInteger(maxHp) ||
      !Array.isArray(cues) || cues.length > 1 ||
      cues.length === 1 && cues[0] !== 'poison' && cues[0] !== 'doom') {
    publicationError('invalid native health bar warning');
  }
  return frame.recovered_from === undefined ? known([...cues]) : absent;
}

function creatureHealth(row, display, decision) {
  const lethalCues = healthBarLethalCues(row, decision, row.hp, row.max_hp);
  const visibility = row.hp_visibility ?? display?.hp_visibility;
  if (visibility === undefined) {
    // Older v4 did not attest which creature health was publicly rendered.
    return { hp: absent, max_hp: absent, hp_display: absent, lethal_cues: absent };
  }
  if (!healthModes.has(visibility)) publicationError('unknown creature health visibility');
  if (visibility === 'dead' || visibility === 'hidden' || visibility === 'infinite_without_numbers') {
    if ((row.hp ?? display?.hp) != null || (row.max_hp ?? display?.max_hp) != null) {
      publicationError('numbers supplied on a hidden creature health bar');
    }
    if (visibility === 'dead') {
      return { hp: inapplicable, max_hp: inapplicable, hp_display: inapplicable, lethal_cues: inapplicable };
    }
    return { hp: unknown, max_hp: unknown, hp_display: known(visibility), lethal_cues: absent };
  }
  return {
    hp: intField(row.hp ?? display?.hp), max_hp: intField(row.max_hp ?? display?.max_hp),
    hp_display: known(visibility === 'numbers' ? 'normal' : visibility), lethal_cues: lethalCues,
  };
}

function playerHealth(raw, decision) {
  const hp = intField(raw.hp);
  const max_hp = intField(raw.max_hp);
  const bar = decision.publication.player_health;
  if (bar === undefined) return { hp, max_hp, hp_display: absent, lethal_cues: absent };
  if (!bar || typeof bar !== 'object' || Array.isArray(bar) || Object.keys(bar).length !== 2 ||
      !Object.hasOwn(bar, 'hp_visibility') || bar.lethal_cues === undefined) {
    publicationError('invalid native player health bar');
  }
  const lethal_cues = healthBarLethalCues(bar, decision, raw.hp, raw.max_hp);
  return { hp, max_hp, hp_display: lethal_cues.state === 'known' ? known('normal') : absent, lethal_cues };
}

const missingInstanceParameters = Object.freeze({ instance_base: absent, instance: absent });

function powerParameters(row) {
  const stats = row.stats;
  if (!Array.isArray(stats) || typeof row.ref !== 'string' || !row.ref) {
    publicationError('missing native power parameters or reference');
  }
  for (const stat of stats) {
    if (stat?.namespace === 'sts2.power_tooltip') {
      if (stat.field_key !== 'Amount' || stat.native_type !== 'System.Int32' || stat.scope !== 'instance' ||
          stat.availability !== 'known' || stat.source_ref !== row.ref || stat.target_ref != null ||
          stat.metadata?.value_kind !== undefined) {
        publicationError('invalid native power tooltip Amount');
      }
    } else if (stat?.namespace !== 'sts2.dynamic_vars' || stat.scope !== 'instance_base' ||
        stat.source_ref !== row.ref || stat.target_ref != null) {
      publicationError('invalid native power tooltip parameter');
    } else if (row.kind === 'POWER.THIEVERY_POWER' && stat.field_key === 'Gold') {
      publicationError('private cumulative gold in native power parameters');
    }
  }
  return parameters(stats, undefined, true);
}

function powerFacts(row, source) {
  return {
    definition: stringField(row.kind), stack_type: stringField(row.stack_type),
    power_type: stringField(row.power_type),
    amount: row.stack_type === 'Counter' ? intField(row.amount) : inapplicable,
    parameters: source ? powerParameters(row) : missingInstanceParameters,
  };
}

function intentFacts(intent) {
  const kind = intent.type === 'DebuffStrong' ? 'Debuff' : intent.type;
  const attacks = kind === 'Attack' || kind === 'DeathBlow';
  const damage = attacks ? intField(intent.damage) : inapplicable;
  return {
    kind: stringField(kind),
    damage,
    hits: !attacks ? inapplicable
      : intent.hits === undefined && damage.state === 'known' ? known(1) : intField(intent.hits),
    total_damage: attacks ? intField(intent.total_damage) : inapplicable,
    status_card_count: intent.card_count === undefined && intent.status_card_count === undefined
      && kind !== 'StatusCard' ? inapplicable : intField(intent.card_count ?? intent.status_card_count),
  };
}

const visibleIntentKinds = new Set(['Attack', 'Buff', 'Debuff', 'Defend', 'Escape', 'Heal', 'Summon', 'Sleep',
  'Stun', 'StatusCard', 'CardDebuff', 'DeathBlow', 'Unknown']);

function addIntentInspections(details, decision, enemy, position) {
  const intents = enemy.intents;
  if (!Array.isArray(intents)) return;
  for (let index = 0; index < intents.length; index++) {
    const intent = intents[index];
    const tip = intent?.hover_tip;
    if (tip === undefined) continue;
    if (decision.phase !== 'combat_play' || decision.frame.recovered_from !== undefined || enemy.index !== position ||
        typeof enemy.ref !== 'string' || !enemy.ref || !tip || typeof tip !== 'object' || Array.isArray(tip)) {
      publicationError('unbound native intent hover');
    }
    const tips = [];
    if (tip.state === 'none') {
      if (intent.type !== 'Hidden' || Object.keys(tip).length !== 1) publicationError('invalid empty native intent hover');
    } else {
      if (tip.state !== 'visible' || !visibleIntentKinds.has(intent.type) || Object.keys(tip).length !== 3 ||
          [tip.title, tip.description].some(text => typeof text !== 'string' || !text.trim() || unresolvedTemplate.test(text))) {
        publicationError('invalid visible native intent hover');
      }
      tips.push({ kind: 'text', content: face(tip.title, tip.description).value });
    }
    details.push({ kind: 'tooltip', subject: { kind: 'intent', enemy: enemy.ref, index }, source: 'intent_hover', tips });
  }
}

function keyedRows(rows, field = 'ref') {
  const indexed = new Map();
  for (const row of rows ?? []) {
    const key = row[field];
    const valid = field === 'index' ? Number.isSafeInteger(key) && key >= 0 : typeof key === 'string' && key.length > 0;
    if (!valid || indexed.has(key)) publicationError('missing or duplicate ' + field);
    indexed.set(key, row);
  }
  return indexed;
}

function retainedEnemyBodies(decision) {
  const { frame, phase, publication } = decision;
  const { retained_enemy_bodies: raw, enemies, visible_queue: queue } = publication;
  if (Object.hasOwn(frame, 'retained_enemy_bodies')) {
    publicationError('retained enemy bodies belong to the authoritative combat publication');
  }
  if (raw === undefined) return absent;
  if (phase !== 'combat_play' || frame.recovered_from !== undefined || !Array.isArray(queue) || queue.length !== 0 ||
      !raw || raw.source !== 'native_visible_body_v1' || Object.keys(raw).length !== 2 ||
      !Array.isArray(enemies) || !Array.isArray(raw.bodies)) {
    publicationError('invalid native retained enemy body scope');
  }
  if (!raw.bodies.length) return known([]);
  const seen = new Set(enemies.map(enemy => enemy.ref));
  return known(raw.bodies.map(row => {
    if (!row || Object.keys(row).length !== 3 || typeof row.ref !== 'string' || !row.ref ||
        seen.has(row.ref) || typeof row.kind !== 'string' ||
        !/^MONSTER\.[A-Z][A-Z0-9_]*$/.test(row.kind) ||
        !(row.slot === null || typeof row.slot === 'string' && row.slot.length > 0)) {
      publicationError('invalid native retained enemy body');
    }
    seen.add(row.ref);
    return { key: row.ref, definition: known(row.kind), slot: known(row.slot) };
  }));
}

function buildBattle(decision, availablePowers) {
  const { publication, state, phase } = decision;
  const retained_enemy_bodies = retainedEnemyBodies(decision);
  if (!Array.isArray(publication.enemies)) {
    if (phase === 'combat_play') publicationError('combat has no enemy publication');
    return inapplicable;
  }
  const visibleEnemies = keyedRows(state.enemies, 'index');
  return known({
    round: intField(state.round), retained_enemy_bodies,
    phase: phase === 'combat_play' ? known('player') : absent,
    enemies: known(publication.enemies.map(row => {
      const display = visibleEnemies.get(row.index);
      const intents = row.intents ?? display?.intents;
      return {
        ...creatureHealth(row, display, decision), key: row.ref, definition: stringField(row.kind),
        block: intField(row.block ?? display?.block), position: intField(row.index),
        slot: row.slot === null ? known(null) : stringField(row.slot),
        powers: availablePowers(row.ref),
        intents: Array.isArray(intents) ? known(intents.map(intentFacts)) : absent,
        intends_attack: boolField(row.intends_attack ?? display?.intends_attack),
        ...(Object.hasOwn(row, 'held_card_faces') ? { held_card_faces: heldEnemyCardFaces(decision, row) } : {}),
      };
    })),
  });
}

function heldEnemyCardFaces(decision, enemy) {
  const raw = enemy.held_card_faces;
  const { visible_queue: queue, effects } = decision.publication;
  if (decision.phase !== 'combat_play' || decision.frame.recovered_from !== undefined || !Array.isArray(queue) || queue.length !== 0 ||
      enemy.kind !== 'MONSTER.THIEVING_HOPPER' || !raw || raw.source !== 'native_local_swipe_v1' ||
      Object.keys(raw).length !== 2 || !Array.isArray(raw.cards)) {
    publicationError('invalid native Hopper held card scope');
  }
  if (raw.cards.length &&
      (!Array.isArray(effects) || raw.cards.length > effects.filter(power =>
        power.kind === 'POWER.SWIPE_POWER' && power.owner === enemy.ref).length)) {
    publicationError('native Hopper held cards lack their current Swipe instance');
  }
  return known(raw.cards.map(card => {
    if (!card || Object.keys(card).length !== disclosureCardFields.size ||
        Object.keys(card).some(key => !disclosureCardFields.has(key)) ||
        [card.name, card.description].some(text => typeof text === 'string' && unresolvedTemplate.test(text))) {
      publicationError('invalid native Hopper held card face');
    }
    return detachedCardFace(card);
  }));
}

function drawPanelOrder(groups) {
  const rows = [];
  for (const [index, group] of groups.entries()) {
    const rarity = drawRarityOrder.get(group.description.rarity.value);
    const definition = group.description.definition.value;
    if (rarity === undefined || typeof definition !== 'string' || !definition.startsWith('CARD.')) return absent;
    rows.push({ rarity, definition, index, count: group.count });
  }
  rows.sort((a, b) => a.rarity - b.rarity || compare(a.definition, b.definition));
  const positions = [];
  let previous;
  for (const row of rows) {
    // The native comparator does not break ties between distinct public faces
    // with the same definition. Opaque CLI row order cannot break them either.
    if (previous?.rarity === row.rarity && previous.definition === row.definition) return absent;
    for (let i = 0; i < row.count; i++) positions.push(row.index);
    previous = row;
  }
  return known(positions);
}

function combatPileInspection(publication, activeCombat) {
  const permission = publication.combat_pile_inspection;
  if (permission === undefined) return absent;
  if (activeCombat && (permission === 'available' || permission === 'blocked')) return known(permission);
  if (activeCombat && permission === 'unknown') return unknown;
  publicationError('invalid combat pile inspection availability');
}

function combatPileCount(rawCount, completeRows) {
  const count = intField(rawCount);
  if (count.state === 'known' && (count.value < 0 ||
      (completeRows !== undefined && count.value !== completeRows))) {
    publicationError('invalid or inconsistent combat pile count');
  }
  return completeRows === undefined ? count : known(completeRows);
}

function visibleCombatQueue({ frame, publication, phase }) {
  if (Object.hasOwn(frame, 'visible_queue')) {
    publicationError('visible queue belongs to the authoritative combat publication');
  }
  if (!Object.hasOwn(publication, 'visible_queue')) return absent;
  const { visible_queue: queue } = publication;
  // The native publication certifies an empty queue at a settled play decision.
  if (phase !== 'combat_play' || !Array.isArray(publication.enemies) || !Array.isArray(queue) || queue.length !== 0) {
    publicationError('invalid native visible combat queue');
  }
  return frame.recovered_from === undefined ? known([]) : absent;
}

function buildCards({ publication, state, frame, phase }, reuse, canonicalCardParameters) {
  const byKey = keyedRows(publication.cards);
  if (!Array.isArray(publication.cards)) publicationError('missing card publication');
  const activeCombat = Array.isArray(publication.enemies);
  const pileInspection = combatPileInspection(publication, activeCombat);
  const canInspectPiles = pileInspection.value === 'available';
  const handDisplay = keyedRows(state.hand, 'index');
  const visibleEnemies = new Map((publication.enemies ?? []).map(enemy => [enemy.index, enemy.ref]));
  const petKeys = new Set((publication.pets ?? []).filter(pet => pet.alive === true).map(pet => pet.ref));
  const previewCreatures = new Set([...visibleEnemies.values(), ...petKeys]);
  const byZone = new Map();
  const canonicalFallbacks = new Map();
  function retainCanonicalFallback(row) {
    const fallback = canonicalCardParameters ? canonicalCardParameters.verify(row) : canonicalCardFallback(row);
    if (fallback) canonicalFallbacks.set(row.ref, fallback);
  }
  for (const row of publication.cards) {
    if (!cardZones.has(row.zone)) publicationError('unknown card zone');
    if (combatPileZones.has(row.zone)) {
      if (!activeCombat) publicationError('combat cards outside a published combat');
      if (!canInspectPiles) continue;
    }
    if (row.zone === 'draw' && (row.index != null || row.can_play != null)) {
      publicationError('draw pile exposes private placement or playability');
    }
    retainCanonicalFallback(row);
    if (!byZone.has(row.zone)) byZone.set(row.zone, []);
    byZone.get(row.zone).push(row);
  }

  const cardRefs = new Map();
  const collectionMembers = new Map();
  const inlineCards = new Map();
  const upgradePreviews = new Map();
  const canonicalGroup = createCardGroupKey();
  const groupKeys = reuse?.keys ?? new Map();
  function highlights(row) {
    if (row.zone !== 'hand') return inapplicable;
    if (row.target_highlights === undefined) return absent;
    if (!Array.isArray(row.target_highlights) || new Set(row.target_highlights).size !== row.target_highlights.length) {
      publicationError('invalid card target highlights');
    }
    return known(row.target_highlights.map(key => {
      if (key === 'player') return { kind: 'player' };
      if (!petKeys.has(key)) publicationError('card highlight references a nonpublic creature');
      return { kind: 'creature', key };
    }));
  }
  function visibleDescription(row, display) {
    const showsReplay = row.zone === 'hand' ? phase === 'combat_play'
      : canInspectPiles && combatPileZones.has(row.zone);
    const description = cardFacts(row, display, canonicalFallbacks.get(row.ref),
      showsReplay ? row.replay_count : undefined);
    return { description, views: cardViews(row, description, display) };
  }
  function makeCard(row, display) {
    const { description, views } = visibleDescription(row, display);
    return { key: row.ref, zone: row.zone, description: {
      ...description,
      can_play: row.zone === 'hand' ? boolField(row.can_play) : inapplicable,
      position: row.zone === 'hand' ? intField(row.index) : inapplicable,
      previews: cardPreviews(row, display, visibleEnemies, previewCreatures),
      target_highlights: highlights(row),
      views,
    } };
  }
  function makeCollection(zone, displayRows) {
    const rows = byZone.get(zone) ?? [];
    const grouped = new Map();
    const members = [];
    for (const [index, row] of rows.entries()) {
      const display = displayRows?.[index];
      if (display?.id != null && display.id !== row.kind) publicationError('card display identity does not match its row');
      const facts = visibleDescription(row, display);
      const exact = JSON.stringify(facts);
      let key = groupKeys.get(exact);
      if (key === undefined) {
        key = reuse?.previous?.keys.get(exact) ?? canonicalGroup(facts);
        groupKeys.set(exact, key);
      }
      let group = grouped.get(key);
      if (!group) {
        group = { key, value: { ...facts, count: 0 } };
        grouped.set(key, group);
      }
      group.value.count++;
      members.push(group);
      if (phase === 'rest_site' && zone === 'deck') {
        const preview = facts.views.value?.find(view => view.variant === 'upgrade' && view.certainty === 'exact_preview');
        if (preview) upgradePreviews.set(row.ref, { card: row.ref, description: preview.card });
      }
    }
    const order = [...grouped.values()];
    if (order.length > 1) {
      // Well-formed keys without supplementary characters have identical
      // UTF-16 and UTF-8 lexicographic order. Preserve byte order otherwise.
      if (order.some(group => /[\uD800-\uDBFF]/.test(group.key))) {
        for (const group of order) group.bytes = Buffer.from(group.key);
        order.sort((a, b) => a.bytes.compare(b.bytes));
      } else order.sort((a, b) => compare(a.key, b.key));
    }
    for (let index = 0; index < order.length; ++index) order[index].index = index;
    // Only an accessible panel is assembled. Discard and Exhaust rows follow
    // their panel order, while Draw rows carry no mechanical positions.
    const realDisplay = zone === 'deck' ? Array.isArray(displayRows) && rows.length === displayRows.length
      : zone === 'discard' || zone === 'exhaust';
    const sequence = zone === 'deck' ? inapplicable : zone === 'draw' ? unknown : absent;
    const display = members.map(group => group.index);
    for (const [index, row] of rows.entries()) {
      collectionMembers.set(row.ref, {
        key: row.ref, zone, group: display[index],
        display_position: realDisplay ? known(index) : absent,
        sequence_position: sequence,
      });
    }
    const groups = order.map(group => group.value);
    const displayOrder = zone === 'draw' ? drawPanelOrder(groups)
      : realDisplay ? known(display) : absent;
    return { groups, display_order: displayOrder, sequence };
  }

  const deckCount = (byZone.get('deck') ?? []).length;
  if (state.player?.deck_size != null && deckCount !== state.player.deck_size) {
    publicationError('published deck size disagrees with its instances');
  }
  const deck = known(inline(makeCollection('deck', state.player?.deck)));
  const hand = (byZone.get('hand') ?? []).map(row => {
    const display = handDisplay.get(row.index);
    if (display?.id != null && display.id !== row.kind) publicationError('hand row and display identity mismatch');
    const card = makeCard(row, display);
    inlineCards.set(row.ref, card);
    return card;
  });
  const play = (byZone.get('play') ?? []).map(row => {
    const card = makeCard(row);
    inlineCards.set(row.ref, card);
    return card;
  });

  function cardUse(key, display) {
    if (collectionMembers.has(key)) {
      cardRefs.set(key, collectionMembers.get(key));
      return { kind: 'reference', key };
    }
    if (inlineCards.has(key)) return { kind: 'reference', key };
    const row = byKey.get(key);
    if (row?.zone === 'offer') return { kind: 'inline', card: makeCard(row, display) };
    publicationError('unpublished card candidate');
  }

  const pileContents = zone => canInspectPiles ? known(makeCollection(zone))
    : pileInspection.value === 'blocked' ? unknown : absent;
  const pileSize = zone => canInspectPiles ? byZone.get(zone)?.length ?? 0 : undefined;
  const combat = activeCombat ? {
    hand: known(hand), play: known(play),
    pile_inspection: pileInspection,
    pile_counts: {
      draw: combatPileCount(frame.draw_pile_count, pileSize('draw')),
      discard: combatPileCount(frame.discard_pile_count, pileSize('discard')),
      exhaust: combatPileCount(undefined, pileSize('exhaust')),
    },
    draw: pileContents('draw'), discard: pileContents('discard'), exhaust: pileContents('exhaust'),
  } : null;
  const displayCandidates = ['card_select', 'card_reward'].includes(phase) ? keyedRows(frame.cards, 'index') : new Map();
  if (!activeCombat && (hand.length || play.length)) publicationError('combat cards outside a published combat');
  function promptCard(candidate) {
    const raw = byKey.get(candidate.ref);
    const display = displayCandidates.get(candidate.index);
    if (display?.id != null && display.id !== raw?.kind) publicationError('selection display identity does not match its row');
    return cardUse(candidate.ref, display);
  }
  function deckArguments(keys, showPreviews) {
    const previews = [];
    for (const key of keys) {
      const cardRef = collectionMembers.get(key);
      if (cardRef?.zone !== 'deck') publicationError('card argument candidate is outside the permanent deck');
      cardRefs.set(key, cardRef);
      if (showPreviews && upgradePreviews.has(key)) previews.push(upgradePreviews.get(key));
    }
    return showPreviews ? previews.length ? known(previews) : absent : inapplicable;
  }
  return { deck, combat, cardRefs, cardUse, promptCard, deckArguments, cardRows: byKey };
}

function reward(row, cards, showDisplayText = false) {
  const base = { key: row.ref, enabled: boolField(row.enabled), kind: row.kind };
  if (Object.hasOwn(row, 'potion_hover_tips') && (!showDisplayText || row.kind !== 'potion'))
    publicationError('potion reward tips belong to the displayed potion offer');
  if (Object.hasOwn(row, 'icon_variant') && (!showDisplayText || row.kind !== 'card' ||
      !['standard', 'uncommon', 'rare'].includes(row.icon_variant))) {
    publicationError('invalid native card reward icon');
  }
  if (showDisplayText) {
    const displayText = row.display_text;
    if (displayText !== undefined && (typeof displayText !== 'string' || !displayText.trim())) {
      publicationError('invalid native reward display text');
    }
    base.display_text = publicText(displayText);
  }
  switch (row.kind) {
    case 'gold': return { ...base, amount: intField(row.amount) };
    case 'potion':
    case 'relic': return { ...base, definition: stringField(row.model_id) };
    case 'special_card': return { ...base, card: cards.cardUse(row.card) };
    case 'card': return { ...base, icon_variant: stringField(row.icon_variant) };
    case 'card_removal': return base;
    default: publicationError('unknown reward kind');
  }
}

function priced(row, stats = row.stats) {
  return { key: row.ref, enabled: boolField(row.enabled),
    price: intField(row.price, inapplicable), parameters: parameters(stats, row.ref) };
}

function entries(rows, project) {
  return Array.isArray(rows) ? known(rows.map(project)) : absent;
}

const emptyInventoryParameters = Object.freeze({
  instance_base: Object.freeze(known(Object.freeze([]))), instance: absent,
});

function inventoryParameters(row, source) {
  if (!source) return missingInstanceParameters;
  const stats = row.stats;
  if (!Array.isArray(stats) || typeof row.ref !== 'string' || !row.ref ||
      stats.some(stat => !stat || stat.source_ref !== row.ref || stat.scope !== 'instance_base' ||
        stat.namespace !== 'sts2.dynamic_vars' || stat.target_ref != null)) {
    publicationError('invalid native held inventory parameters');
  }
  return stats.length ? { instance_base: parameterSet(stats, 'instance_base'), instance: absent } : emptyInventoryParameters;
}

function relicFacts(row, source) {
  const hasWax = Object.hasOwn(row, 'wax');
  const hasMelted = Object.hasOwn(row, 'melted');
  if (hasWax !== hasMelted || hasWax && (typeof row.wax !== 'boolean' || typeof row.melted !== 'boolean')) {
    publicationError('invalid native relic appearance');
  }
  return {
    definition: stringField(row.kind), status: stringField(row.status),
    counter: intField(row.counter, inapplicable), stack_count: absent,
    wax: boolField(row.wax), melted: boolField(row.melted),
    parameters: inventoryParameters(row, source),
  };
}

function deckArgument(row, bound, cards) {
  const raw = row.card_argument;
  if (row.enabled !== false && (!raw || !bound?.card_argument)) {
    publicationError('enabled entry has no bound CLI card argument');
  }
  const source = bound?.card_argument ?? raw;
  if (source === undefined) return {};
  const { candidates, minimum, maximum, allow_repeated, order } = source;
  if (!Array.isArray(candidates) || new Set(candidates).size !== candidates.length ||
      !Number.isSafeInteger(minimum) || minimum < 1 || !Number.isSafeInteger(maximum) || maximum < minimum ||
      allow_repeated !== false || !(order === 'unordered' || (row.kind === 'COOK' && order === 'ordered'))) {
    publicationError('invalid public deck card argument');
  }
  return { card_argument: { candidates: [...candidates], minimum, maximum, allow_repeated, order,
    ...(source.submission === 'open_selection' && { submission: 'open_selection' }),
    previews: cards.deckArguments(candidates, row.kind === 'SMITH') } };
}

function shopShelves({ frame, publication, state, phase }) {
  const slots = {};
  const display = {};
  const room = state.context?.room_type;
  const fakeInventory = frame.shop_relic_inspection_source === 'fake_merchant_inventory_v1';
  if (Object.hasOwn(frame, 'shop_relic_inspection_source') &&
      !(fakeInventory && room === 'Event' && phase === 'shop' && frame.recovered_from === undefined))
    publicationError('invalid native shop relic inspection source');
  const rows = publication.choices ?? [];
  const removal = rows.find(row => row.action === 'remove_card');
  if (removal?.used !== undefined && frame.card_removal_cost !== undefined &&
      (removal.used ? frame.card_removal_cost !== null : frame.card_removal_cost !== removal.price)) {
    publicationError('shop removal price disagrees with the authoritative service status');
  }
  for (const kind of ['card', 'relic', 'potion']) {
    const field = kind + 's';
    const offers = keyedRows(rows.filter(row => row.offer_kind === kind), 'index');
    for (const offer of offers.values()) {
      if (offer.action !== 'buy_' + kind || offer.argument !== kind + '_index'
          || typeof offer.definition_id !== 'string' || !offer.definition_id.startsWith(kind.toUpperCase() + '.')
          || offer.kind !== offer.definition_id) publicationError('shop offer has a mismatched identity');
    }
    if (frame[field] === undefined) {
      slots[field] = absent;
      continue;
    }
    if (!Array.isArray(frame[field])) publicationError('invalid shop ' + kind + ' shelf');
    const shelf = keyedRows(frame[field], 'index');
    display[kind] = shelf;
    const projected = [];
    for (const [ordinal, row] of shelf) {
      if (Object.hasOwn(row, 'potion_hover_tips'))
        publicationError('potion shop hover belongs to the authoritative shop choice');
      const offer = offers.get(ordinal);
      if (typeof row.is_stocked !== 'boolean' || row.is_stocked !== Boolean(offer))
        publicationError('shop ' + kind + ' slot stock disagrees with its offer');
      if (offer && row.cost !== undefined && row.cost !== offer.price)
        publicationError('shop ' + kind + ' slot price disagrees with its offer');
      if (Object.hasOwn(row, 'relic_inspection') &&
          (kind !== 'relic' || !offer || (room !== 'Shop' && !fakeInventory))) {
        publicationError('relic inspection outside an occupied native merchant slot');
      }
      projected.push(offer ? { ordinal, stocked: true, entry: offer.ref } : { ordinal, stocked: false });
    }
    for (const ordinal of offers.keys()) {
      if (!shelf.has(ordinal)) publicationError('shop ' + kind + ' offer has no published slot');
    }
    slots[field] = known(projected.sort((a, b) => a.ordinal - b.ordinal));
  }
  return { slots, display };
}

function shopEntry(row, cards, shelves, bound) {
  if (row.action === 'leave_room') return { key: row.ref, enabled: boolField(row.enabled), kind: 'exit' };
  const base = priced(row);
  switch (row.offer_kind) {
    case 'card': {
      const display = shelves.display.card?.get(row.index);
      const card = cards.cardUse(row.card, display);
      if (card.kind !== 'inline' || card.card.description.definition.value !== row.definition_id)
        publicationError('shop card does not match its offer definition');
      return { ...base, kind: 'card', card, on_sale: boolField(display?.on_sale) };
    }
    case 'potion':
    case 'relic': return { ...base, kind: row.offer_kind, definition: stringField(row.definition_id) };
    case 'service': {
      const entry = { ...base, kind: 'removal_service' };
      if (row.used === true) return { ...entry, used: known(true), price: inapplicable };
      if (row.used === undefined && row.enabled === false) return { ...entry, price: absent };
      return { ...entry, ...(row.used === false && { used: known(false) }), ...deckArgument(row, bound, cards) };
    }
    default: publicationError('unknown shop entry');
  }
}

function observedShopEntries(observation) {
  const scene = observation?.scene;
  return scene?.type === 'shop' && scene.entries?.state === 'known' && Array.isArray(scene.entries.value)
    ? scene.entries.value : undefined;
}

export function hasUnverifiedShopRemovalDomain(observation) {
  const entries = observedShopEntries(observation);
  if (!entries) return false;
  const room = observation?.scene?.room_type;
  const relics = observation?.player?.relics;
  return room?.state === 'known' && room.value === 'Shop' && relics?.state === 'known' && Array.isArray(relics.value) &&
    relics.value.some(relic => relic.definition?.state === 'known' && relic.definition.value === 'RELIC.LORDS_PARASOL') &&
    entries.some(entry => entry.kind === 'removal_service' &&
      entry.enabled?.state === 'known' && entry.enabled.value === true &&
      !(entry.used?.state === 'known' && entry.used.value === false));
}

const relicInspectionFields = new Set(['offer_ref', 'model_id', 'visibility', 'title',
  'description', 'rarity', 'tips']);
const relicInspectionVisibility = new Set(['visible', 'locked', 'undiscovered']);
const relicInspectionRarity = new Set(['None', 'Starter', 'Common', 'Uncommon', 'Rare', 'Shop', 'Event', 'Ancient']);

function shopRelicInspection(offer, raw, subject) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw) ||
      Object.keys(raw).some(key => !relicInspectionFields.has(key)) ||
      raw.offer_ref !== offer.ref || raw.model_id !== offer.definition_id ||
      !relicInspectionVisibility.has(raw.visibility) ||
      (raw.visibility === 'visible' ? !relicInspectionRarity.has(raw.rarity)
        : Object.hasOwn(raw, 'rarity')) ||
      (raw.visibility === 'undiscovered' && Object.hasOwn(raw, 'tips'))) {
    publicationError('invalid native shop relic inspection');
  }
  for (const key of ['title', 'description']) {
    if (Object.hasOwn(raw, key) && typeof raw[key] !== 'string')
      publicationError('invalid native shop relic inspection text');
  }
  const shop_relic = raw.visibility === 'visible' ? {
    visibility: raw.visibility, rarity: raw.rarity,
  } : { visibility: raw.visibility };
  const content = face(raw.title, raw.description).value ??
    inline({ title: absent, description: absent, notes: absent });
  const facts = [{ kind: 'detail', subject, content, shop_relic }];
  if (Object.hasOwn(raw, 'tips')) {
    if (!Array.isArray(raw.tips)) publicationError('invalid native shop relic tips');
    const tips = raw.tips.map(row => {
      if (!row || typeof row !== 'object' || Array.isArray(row) ||
          Object.keys(row).length !== 2 || !Object.hasOwn(row, 'title') || !Object.hasOwn(row, 'description') ||
          typeof row.title !== 'string' || typeof row.description !== 'string' ||
          unresolvedTemplate.test(row.title) || unresolvedTemplate.test(row.description)) {
        publicationError('invalid native shop relic tip');
      }
      return { kind: 'text', content: face(row.title, row.description).value };
    });
    facts.push({ kind: 'tooltip', subject, source: 'shop_relic_preview', tips });
  }
  return facts;
}

function restEntry(row, cards, bound) {
  if (row.action === 'leave_room') return { key: row.ref, enabled: boolField(row.enabled), kind: 'exit' };
  const argument = row.kind === 'SMITH' || row.kind === 'COOK' ? deckArgument(row, bound, cards) : {};
  return { ...priced(row), kind: 'rest_option', option_kind: row.kind, ...argument };
}

const eventOptionTextSources = new Map([
  ['OROBAS.pages.INITIAL.options.ARCHAIC_TOOTH', { event: 'EVENT.OROBAS', controls: ['StarterCard', 'AncientCard'] }],
  ['OROBAS.pages.INITIAL.options.TOUCH_OF_OROBAS', { event: 'EVENT.OROBAS', controls: ['StarterRelic', 'UpgradedRelic'] }],
  ['DARV.pages.INITIAL.options.DUSTY_TOME', { event: 'EVENT.DARV', controls: ['AncientCard'] }],
  ['PAEL.pages.INITIAL.options.PAELS_TOOTH', { event: 'EVENT.PAEL', controls: ['CardTitles'] }],
  ['WELCOME_TO_WONGOS.pages.INITIAL.options.FEATURED_ITEM', { event: 'EVENT.WELCOME_TO_WONGOS',
    description: /\b[A-Z][A-Z0-9_]*\.title\b/, echoFields: ['RandomRelic'] }],
  ['THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION', { event: 'EVENT.THE_FUTURE_OF_POTIONS',
    title: /\bPOTION_RARITY\.[A-Z_]+\b/, description: /\b(?:[A-Z][A-Z0-9_]*\.title|(?:CARD_RARITY|CARD_TYPE)\.[A-Z_]+)\b/,
    echoFields: ['Potion', 'Rarity', 'Type'] }],
]);

function eventOptionTextSource(event, option) {
  const source = eventOptionTextSources.get(option);
  return source && source.event === event ? source : undefined;
}

function unpublishedEventParameter(source, producer, name, text) {
  if (producer === 'sts2.localization.option' && source.controls?.includes(name)) return true;
  if (!source.echoFields?.includes(name) || typeof text !== 'string') return false;
  const echo = producer === 'sts2.localization.option' ? source.description
    : producer === 'sts2.localization.option_title' ? source.title : undefined;
  return echo?.test(text) === true;
}

function eventOptionContent(content, source) {
  if (!source?.description) return content;
  const value = content.value;
  let result = value;
  for (const field of ['title', 'description']) {
    const echo = source[field];
    if (echo && value[field]?.value?.some(part => part.kind === 'text' && echo.test(part.text))) {
      if (result === value) result = { ...value };
      result[field] = absent;
    }
  }
  return result === value ? content : inline(result);
}

function eventFields(publication) {
  const rows = publication.choices ?? [];
  const current = publication.event_page ?? rows[0] ?? {};
  const language = publication.event_page?.language;
  if (rows.some(row => row.event_id !== current.event_id || row.page_key !== current.page_key)) {
    publicationError('event option disagrees with current page');
  }
  const scene = {
    event: stringField(current.event_id), page: stringField(current.page_key),
    language: language === '' ? known('') : stringField(language),
    options: entries(publication.choices, row => {
      if (Object.hasOwn(row, 'lethal_warning') && (typeof row.lethal_warning !== 'boolean' ||
          row.action !== 'choose_option' || row.argument !== 'option_index' ||
          row.page_key === 'ABANDON_RUN_CONFIRMATION.header' || row.lethal_warning && row.enabled !== true)) {
        publicationError('invalid native event button warning');
      }
      const source = eventOptionTextSource(row.event_id, row.option_key);
      let stats = row.stats;
      if (source && stats?.length) {
        const hidden = field => unpublishedEventParameter(source, field.namespace, field.field_key, field.metadata?.text_value);
        if (stats.some(hidden)) stats = stats.filter(field => !hidden(field));
      }
      return { ...priced(row, stats), option_identity: stringField(row.option_key),
        lethal_warning: boolField(row.lethal_warning), subjects: absent };
    }),
  };
  return scene;
}

function crystalFields(state) {
  const context = state.crystal_context;
  if (context?.grid_width !== 11 || context.grid_height !== 11 || state.crystal_cells?.length !== 121) {
    publicationError('crystal board must have 121 cells');
  }
  const source = context.cell_visibility_source;
  const mask = source === 'native_mask_border_clipped';
  if (!mask && source !== 'fully_revealed_items') publicationError('invalid crystal cell visibility source');
  const coordinates = new Set();
  const cells = state.crystal_cells.map(row => {
    const { x, y } = row;
    if (!Number.isInteger(x) || x < 0 || x > 10 || !Number.isInteger(y) || y < 0 || y > 10 ||
        coordinates.has(y * 11 + x) || typeof row.hidden !== 'boolean') {
      publicationError('invalid or duplicate crystal coordinate');
    }
    coordinates.add(y * 11 + x);
    if (row.hidden) {
      if ([row.visible_item_kind, row.visible_rarity, row.visible_big_gold].some(value => value != null)) {
        publicationError('hidden crystal cell contains item attributes');
      }
      return { x, y, visibility: 'hidden' };
    }
    const kind = row.visible_item_kind;
    if (kind == null || (!mask && kind === 'empty')) {
      return { x, y, visibility: 'revealed', item: unknown };
    }
    const item = { kind };
    if (kind === 'gold') item.big_gold = boolField(row.visible_big_gold);
    else if (kind === 'potion' || kind === 'card') item.rarity = stringField(row.visible_rarity);
    else if (!['empty', 'relic', 'curse'].includes(kind)) publicationError('unknown crystal item kind');
    return { x, y, visibility: 'revealed', item: known(item) };
  });
  return { grid_width: 11, grid_height: 11, divinations_remaining: intField(context.divinations_remaining),
    cells };
}

/** Does the observation give the policy an address for an instance inside combat? */
export function needsDecisionScopedCardRefs(observation) {
  const { player, scene, card_refs = [] } = observation ?? {};
  const combat = player?.combat?.value;
  if (combat?.hand?.value?.length || combat?.play?.value?.length ||
      card_refs.some(row => combatPileZones.has(row.zone))) return true;
  const liveBattle = player?.combat?.state === 'known' || scene?.battle?.state === 'known' ||
    scene?.type === 'combat' || scene?.type === 'card_select' && scene.selection?.ui === 'hand';
  if (!liveBattle) return false;
  // An inline card in a live native picker is scoped even if the cards of
  // its original pile are not inspectable. A permanent deck ref keeps its
  // identity even if a live overlay happens to offer it.
  const isCombatUse = (card, deck) => card.kind === 'inline' ||
    card.kind === 'reference' && !deck.has(card.key);
  if (scene?.type === 'card_select' || scene?.type === 'card_reward' || scene?.type === 'bundle_select') {
    const deck = new Set(card_refs.filter(row => row.zone === 'deck').map(row => row.key));
    if (scene.type === 'bundle_select')
      return scene.bundles?.some(bundle => bundle.cards.some(card => isCombatUse(card, deck))) ?? false;
    const candidates = scene.type === 'card_select' ? scene.selection?.candidates : scene.cards;
    return candidates?.some(card => isCombatUse(card, deck)) ?? false;
  }
  return false;
}

/** Public inputs required for full-information eligibility but absent from the CLI. */
export function cliObservationGaps(decision, observation) {
  const gaps = [];
  const { publication } = decision;
  if (decision.card_ref_scope !== 'combat_decision_v1' && needsDecisionScopedCardRefs(observation)) {
    gaps.push({ code: 'combat_card_ref_scope_not_provided', source: 'autospire.card_ref_scope' });
  }
  if ([...(publication.enemies ?? []), ...(publication.pets ?? [])]
    .some(row => row.hp_visibility === undefined)) {
    gaps.push({ code: 'creature_health_visibility_not_provided', source: 'autospire.enemies/pets.hp_visibility' });
  }
  const combat = observation.player.combat.value;
  const hand = combat?.hand.value;
  if (combat && combat.pile_inspection.state !== 'known') {
    gaps.push({ code: 'combat_pile_inspection_availability_not_provided', source: 'autospire.combat_pile_inspection' });
  }
  if (combat?.draw.value?.display_order.state === 'not_provided') {
    gaps.push({ code: 'draw_panel_order_not_provided', source: 'autospire.cards' });
  }
  if (observation.scene.selection?.candidate_display_order === 'unverified') {
    gaps.push({ code: 'draw_selection_display_order_not_provided', source: 'autospire.prompt.candidate_display_order_known' });
  }
  if (hand?.some(({ description: { cost, star_cost } }) =>
    cost.kind.value === 'x' && cost.amount.state !== 'known' ||
    star_cost.kind.value === 'x' && star_cost.amount.state !== 'known')) {
    gaps.push({ code: 'current_x_payment_not_provided', source: 'autospire.cards' });
  }
  const textSources = [publication.event_page, ...(publication.choices ?? [])];
  if (textSources.some(row => typeof row?.title === 'string' && unresolvedTemplate.test(row.title)
      || typeof row?.description === 'string' && unresolvedTemplate.test(row.description))) {
    gaps.push({ code: 'public_text_template_unresolved', source: 'autospire.event_page/choices' });
  }
  return gaps;
}

function clawsTransformPreviews(previews, candidates, cardRefs) {
  if (previews?.source !== 'claws_confirm_preview_v1') return {};
  if (!Array.isArray(previews.candidates) || previews.candidates.length !== candidates.length) {
    publicationError('Claws previews do not cover the current candidates');
  }
  const changePreviews = previews.candidates.map((row, index) => {
    if (row?.ref !== candidates[index].ref || cardRefs.get(row.ref)?.zone !== 'deck') {
      publicationError('Claws preview does not match a permanent deck candidate');
    }
    if (row.card?.kind !== 'CARD.MAUL') publicationError('unexpected Claws preview card');
    const enchantment = detachedPreviewEnchantment(row.card.enchantment, 'Claws');
    return { card: row.ref, description: detachedCardFace(row.card, enchantment) };
  });
  return { transform_previews: known(changePreviews) };
}

function detachedPreviewEnchantment(raw, source) {
  if (raw === null) return null;
  if (typeof raw?.kind !== 'string' || !raw.kind.startsWith('ENCHANTMENT.') ||
      typeof raw.status !== 'string' || typeof raw.description_key !== 'string' ||
      (raw.name !== null && typeof raw.name !== 'string') ||
      (raw.amount !== null && !Number.isInteger(raw.amount))) {
    publicationError('invalid ' + source + ' preview enchantment');
  }
  const { kind, amount, status, name, description_key } = raw;
  return { kind, amount, status, name, description_key };
}

const deckEnchantmentFields = new Set(['source', 'kind', 'title', 'description', 'instruction', 'confirmation', 'previews']);
const previewEnchantmentFields = new Set(['kind', 'amount', 'status', 'name', 'description_key']);

function deckEnchantmentPreviews(raw, candidates, { cardRefs, deck }) {
  const { previews, confirmation, kind } = raw;
  if (previews === undefined) return confirmation === 'enchanted_card' ? absent : inapplicable;
  if (confirmation !== 'enchanted_card' || !Array.isArray(previews) || !previews.length) {
    publicationError('invalid native deck enchantment previews');
  }
  const candidateRefs = new Set(candidates.map(candidate => candidate.ref));
  const byRef = new Map();
  for (const row of previews) {
    if (!candidateRefs.has(row?.ref) || byRef.has(row.ref) ||
        Object.keys(row).some(key => key !== 'ref' && key !== 'card' && key !== 'before')) {
      publicationError('native deck enchantment preview does not match a distinct current candidate');
    }
    const { card, before } = row;
    const current = deck.value.value.groups[cardRefs.get(row.ref).group].description;
    if (!card || card.kind !== current.definition.value || card.upgrade !== current.upgrade.value ||
        Object.keys(card).some(key => key !== 'enchantment' && !disclosureCardFields.has(key)) ||
        [card.name, card.description].some(text => typeof text === 'string' && unresolvedTemplate.test(text))) {
      publicationError('native deck enchantment preview face disagrees with its current candidate');
    }
    let beforeFace = absent;
    if (Object.hasOwn(row, 'before')) {
      const fields = before && typeof before === 'object' && !Array.isArray(before) ? Object.entries(before) : [];
      if (!fields.length || fields.some(([key, text]) => (key !== 'name' && key !== 'description') ||
          typeof text !== 'string' || !text.trim() || unresolvedTemplate.test(text))) {
        publicationError('invalid native deck enchantment original face');
      }
      beforeFace = face(before.name, before.description);
    }
    const enchantment = detachedPreviewEnchantment(card.enchantment, 'deck enchantment');
    if (enchantment?.kind !== kind || Object.keys(card.enchantment).some(key => !previewEnchantmentFields.has(key)) ||
        !enchantment.status || !enchantment.description_key ||
        (enchantment.name !== null && (!enchantment.name.trim() || unresolvedTemplate.test(enchantment.name)))) {
      publicationError('native deck enchantment preview does not show the pending enchantment');
    }
    byRef.set(row.ref, { card: row.ref, before: { face: beforeFace }, description: detachedCardFace(card, enchantment) });
  }
  return known(candidates.flatMap(({ ref }) => byRef.has(ref) ? [byRef.get(ref)] : []));
}

function deckEnchantmentSelection(prompt, candidates, cards) {
  const raw = prompt.enchantment_selection;
  if (raw === undefined) return absent;
  if (prompt.kind !== 'card_select' || prompt.selection_ui !== 'grid' ||
      prompt.selection_order_schema !== 'autospire-selection-order-v3' ||
      prompt.max_select === 0 || prompt.transform_source !== undefined || prompt.transform_previews !== undefined ||
      !candidates.every(row => cards.cardRefs.get(row.ref)?.zone === 'deck')) {
    publicationError('native deck enchantment does not match its current selection');
  }
  const confirmation = prompt.max_select === 1 ? 'enchanted_card' : 'selected_cards';
  if (raw?.source !== 'native_deck_enchant_v1' || Object.keys(raw).some(field => !deckEnchantmentFields.has(field)) ||
      typeof raw.kind !== 'string' || !/^ENCHANTMENT\.[A-Z0-9_]+$/.test(raw.kind) ||
      raw.confirmation !== confirmation) {
    publicationError('invalid native deck enchantment selection');
  }
  for (const field of ['title', 'description', 'instruction']) {
    if (Object.hasOwn(raw, field) &&
        (typeof raw[field] !== 'string' || !raw[field].trim() || unresolvedTemplate.test(raw[field]))) {
      publicationError('invalid native deck enchantment text');
    }
  }
  return known({
    source: raw.source, definition: known(raw.kind), face: face(raw.title, raw.description),
    instruction: publicText(raw.instruction), confirmation, previews: deckEnchantmentPreviews(raw, candidates, cards),
  });
}

function selectionInstruction(decision, candidates, { cardRows }) {
  const { prompt, combat_pile_inspection: inspection } = decision.publication;
  const { hand_instruction: hand, combat_pile_instruction: pile } = prompt;
  if (hand === undefined && pile === undefined) return absent;
  const isHand = hand !== undefined;
  const zone = cardRows.get(candidates[0]?.ref)?.zone;
  const concealedPile = zone === 'offer' && decision.card_ref_scope === 'combat_decision_v1' &&
    (inspection === 'blocked' || inspection === 'unknown');
  const combatZone = zone === 'hand' || zone === 'play' || combatPileZones.has(zone);
  if ((isHand && pile !== undefined) || prompt.kind !== 'card_select' ||
      prompt.selection_ui !== (isHand ? 'hand' : 'grid') ||
      (isHand ? zone !== 'hand' : !combatZone && !concealedPile) ||
      !candidates.every(row => cardRows.get(row.ref)?.zone === zone) ||
      prompt.enchantment_selection !== undefined || prompt.transform_source !== undefined ||
      prompt.transform_previews !== undefined) {
    publicationError('native selection instruction disagrees with its current picker');
  }
  const instruction = isHand ? hand : pile;
  if (typeof instruction !== 'string' || !instruction.trim() || unresolvedTemplate.test(instruction)) {
    publicationError('invalid native selection instruction text');
  }
  return publicText(instruction);
}

function slyGoldCandidates(prompt, candidates, cards) {
  const refs = prompt.sly_gold_candidates;
  if (refs === undefined) return absent;
  if (!Array.isArray(refs) || !cards.combat || prompt.kind !== 'card_select' || prompt.selection_ui !== 'hand' ||
      prompt.selection_order_schema !== 'autospire-selection-order-v3' ||
      prompt.enchantment_selection !== undefined || prompt.transform_source !== undefined ||
      prompt.transform_previews !== undefined) {
    publicationError('native Sly gold highlights disagree with their current picker');
  }
  let next = 0;
  for (const { ref } of candidates) {
    const card = cards.cardRows.get(ref);
    if (card?.zone !== 'hand') publicationError('native Sly gold picker has a non-hand candidate');
    if (ref !== refs[next]) continue;
    if (card.sly_this_turn !== true) publicationError('native Sly gold card has no published Sly state');
    next++;
  }
  if (next !== refs.length) publicationError('native Sly gold references are not in current candidate order');
  return known(refs.slice());
}

function sceneFields(decision, binding, cards, shelves) {
  const { publication, state, frame } = decision;
  const prompt = publication.prompt;
  const { type } = binding.scene;
  if (type !== 'card_select' && prompt?.enchantment_selection !== undefined) {
    publicationError('native deck enchantment outside a card selection');
  }
  if (type !== 'card_select' &&
      (prompt?.hand_instruction !== undefined || prompt?.combat_pile_instruction !== undefined)) {
    publicationError('native selection instruction outside a card selection');
  }
  if (type !== 'card_select' && prompt?.sly_gold_candidates !== undefined) {
    publicationError('native Sly gold highlights outside a card selection');
  }
  switch (type) {
    case 'combat':
    case 'map': return {};
    case 'terminal':
      if (typeof state.victory !== 'boolean') publicationError('missing terminal outcome');
      return { result: state.victory ? 'victory' : 'defeat' };
    case 'event': return eventFields(publication);
    case 'shop': {
      const boundEntries = keyedRows(binding.scene.entries?.value, 'key');
      return { slots: shelves.slots,
        entries: entries(publication.choices, row => shopEntry(row, cards, shelves, boundEntries.get(row.ref))) };
    }
    case 'rest': {
      const boundEntries = keyedRows(binding.scene.entries?.value, 'key');
      return { entries: entries(publication.choices, row => restEntry(row, cards, boundEntries.get(row.ref))) };
    }
    case 'rewards': return { entries: entries(publication.rewards, row => reward(row, cards, true)) };
    case 'treasure': {
      if (state.treasure_stage === 'unopened') {
        if (publication.rewards?.length) publicationError('unopened chest exposes relics');
        return { stage: 'unopened' };
      }
      if (state.treasure_stage !== 'revealed' || !publication.rewards?.length ||
          publication.rewards.some(row => row.kind !== 'relic')) publicationError('invalid chest reveal');
      return { stage: 'revealed', relics: publication.rewards.map(row => reward(row, cards)) };
    }
    case 'card_reward': {
      const fromEvent = prompt.from_event;
      if (fromEvent !== undefined && typeof fromEvent !== 'boolean') publicationError('invalid event reward source');
      if (prompt.from_event !== undefined && frame.from_event !== undefined && frame.from_event !== fromEvent)
        publicationError('event reward source disagrees with its display copy');
      return {
        source: stringField(prompt.source), from_event: boolField(fromEvent), cards: prompt.candidates.map(cards.promptCard),
        alternatives: prompt.alternatives.map(row => ({ key: row.ref, kind: row.kind, after_selected: row.after_selected })),
      };
    }
    case 'card_select': {
      const selection = binding.scene.selection;
      const rows = binding.selectionRows;
      if (!rows || selection.candidates.length !== rows.length ||
          selection.candidates.some((row, i) => (row.key ?? row.card?.key) !== rows[i].ref)) {
        publicationError('bound selection candidates disagree with published order');
      }
      const candidates = rows.map(cards.promptCard);
      return { selection: { ...selection, source: stringField(prompt.source), candidates,
        instruction: selectionInstruction(decision, rows, cards),
        sly_gold_candidates: slyGoldCandidates(prompt, rows, cards),
        enchantment: deckEnchantmentSelection(prompt, rows, cards),
        ...clawsTransformPreviews(prompt.transform_previews, rows, cards.cardRefs) } };
    }
    case 'bundle_select': return {
      source: stringField(prompt.source), bundles: prompt.candidates.map(bundle => ({ key: bundle.ref,
        cards: bundle.cards.map((ref, index) => cards.cardUse(ref,
          frame.bundles?.find(row => row.index === bundle.index)?.cards?.[index])) })),
    };
    case 'crystal': return crystalFields(state);
    default: publicationError('unhandled scene type: ' + type);
  }
}

function queryBossDetails(decision, map, result) {
  const { publication, state } = decision;
  const primary = state.context.boss;
  const positionKey = ({ row, col }) => row * 7 + col;
  const nodes = publication.map ?? [];
  if (result !== undefined) {
    // The caller owns the exclusive command channel and associates the raw
    // reply with its current decision. The reply has no revision of its own.
    const samePosition = (first, second) => first === null || second === null
      ? first === second : first?.row === second?.row && first?.col === second?.col;
    if (result?.type !== 'map' ||
        map.state !== 'known' || !samePosition(result.current_coord, map.value.current.value) ||
        !Array.isArray(result.rows) || !result.rows.every(Array.isArray) ||
        ['act', 'act_id', 'floor', 'room_type'].some(key => result.context?.[key] !== state.context[key]) ||
        (primary && result.boss?.id !== primary.id) ||
        (primary?.name != null && result.boss?.name !== primary.name)) {
      publicationError('map query disagrees with its decision');
    }
    const lookup = new Map();
    let iconStart;
    for (const node of nodes) {
      lookup.set(positionKey(node), node);
      if (node.ancient_icon_id !== undefined) iconStart = node;
    }
    const checkedMarkers = map.value.quest_markers.state === 'known' ? new Set() : null;
    function matchNode(row) {
      const node = row && lookup.get(positionKey(row));
      if (!node || node.row !== row.row || node.col !== row.col || row.type !== node.kind ||
          row.quest_marker_visible !== node.quest_marker_visible || row.ancient_icon_id !== node.ancient_icon_id) return null;
      checkedMarkers?.add(node.ref);
      return node;
    }
    for (const row of result.rows.flat()) {
      const node = matchNode(row);
      if (!node || row.visited !== node.visited || row.current !== node.current ||
          !isDeepStrictEqual(row.children?.map(child => lookup.get(positionKey(child))?.ref), node.children)) {
        publicationError('map query node disagrees with its decision');
      }
    }
    for (const boss of [result.boss, result.second_boss]) {
      if (boss == null) continue;
      const node = matchNode(boss);
      if (!node || node.encounter_id?.split('.').at(-1) !== boss.id) {
        publicationError('map query boss disagrees with its decision');
      }
    }
    if (checkedMarkers || iconStart || result.start !== undefined) {
      const start = matchNode(result.start);
      if (!start || (iconStart && start !== iconStart)) publicationError('map query start disagrees with its decision');
    }
    if (checkedMarkers && checkedMarkers.size !== nodes.length) {
      publicationError('map query quest marker coverage disagrees with its decision');
    }
  }
  const primaryNode = primary && nodes.find(node => node.encounter_id?.split('.').at(-1) === primary.id);
  const details = [];
  function bossName(node, name) {
    if (name == null) return;
    const subject = node ? { kind: 'map_node', position: { row: node.row, col: node.col } } : { kind: 'map' };
    details.push({ subject, name });
  }
  bossName(result?.boss ?? primaryNode, result?.boss?.name ?? primary?.name);
  bossName(result?.second_boss, result?.second_boss?.name);
  return details;
}

const waxRelicTitle = 'TOY_BOX.waxRelicPrefix';
const seaGlassTitles = new Set(['DEFECT', 'IRONCLAD', 'NECROBINDER', 'REGENT', 'SILENT']
  .map(character => `SEA_GLASS.${character}.title`));

function inspectedRelicTitle(row, reward) {
  if (!Object.hasOwn(row, 'inspection_title')) return undefined;
  const title = row.inspection_title;
  if (!title || typeof title !== 'object' || Array.isArray(title) || Object.keys(title).length !== 2 ||
      !Object.hasOwn(title, 'key') || !Object.hasOwn(title, 'text') ||
      typeof title.key !== 'string' || typeof title.text !== 'string' || !title.text.trim() ||
      /[\u0000-\u001f\u007f]/.test(title.text) || title.text === title.key || unresolvedTemplate.test(title.text)) {
    publicationError('invalid native relic inspection title');
  }
  const supported = reward
    ? row.kind === 'relic' && typeof row.model_id === 'string' && /^RELIC\.[A-Z0-9_]+$/.test(row.model_id) && title.key === waxRelicTitle
    : row.kind === 'RELIC.SEA_GLASS' ? seaGlassTitles.has(title.key) : row.wax === true && title.key === waxRelicTitle;
  if (!supported) publicationError('invalid native relic inspection title source');
  return title.text;
}

const disclosureCardFields = new Set(['kind', 'card_type', 'rarity', 'target_type', 'upgrade', 'cost_kind', 'cost',
  'star_cost_kind', 'star_cost', 'keywords', 'replay_count', 'name', 'description']);
const eventTipModel = new Map([['potion', /^POTION\.[A-Z0-9_]+$/], ['relic', /^RELIC\.[A-Z0-9_]+$/]]);

function eventFocusInspection(row, page, sceneType) {
  const batch = row.hover_tips;
  if (sceneType !== 'event' || row.enabled !== true || row.action !== 'choose_option' || row.argument !== 'option_index' ||
      !page || !page.event_id || row.event_id !== page.event_id || row.event_id === 'EVENT.THE_ARCHITECT' ||
      !page.page_key || row.page_key !== page.page_key ||
      row.page_key === 'ABANDON_RUN_CONFIRMATION.header') {
    publicationError('invalid native event option focus');
  }
  return { kind: 'tooltip', subject: { kind: 'object', key: row.ref }, source: 'event_option_focus',
    tips: nativePublicTips(batch), complete: batch.complete };
}

function nativePublicTips(batch) {
  if (!batch || typeof batch.complete !== 'boolean' || !Array.isArray(batch.items) || Object.keys(batch).length !== 2)
    publicationError('invalid native event option focus or public tips');
  return batch.items.map(item => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) publicationError('invalid native event option tip');
    if (item.kind === 'card') {
      const card = item.card;
      if (Object.keys(item).length !== 2 || !card || typeof card !== 'object' || Array.isArray(card) ||
          Object.keys(card).some(key => !disclosureCardFields.has(key)) || !/^CARD\.[A-Z0-9_]+$/.test(card.kind) ||
          [card.name, card.description].some(text => text === null ? batch.complete : typeof text !== 'string' || text.includes('{'))) {
        publicationError('invalid native event option card tip');
      }
      return { kind: 'card', card: detachedCardFace(card) };
    }
    const model = eventTipModel.get(item.kind);
    if (!(model || item.kind === 'text') || Object.keys(item).some(key =>
      key !== 'kind' && key !== 'title' && key !== 'description' && !(model && key === 'model_id')) ||
        model && (typeof item.model_id !== 'string' || !model.test(item.model_id)) ||
        batch.complete && !Object.hasOwn(item, 'description') ||
        !model && !Object.hasOwn(item, 'title') && !Object.hasOwn(item, 'description')) {
      publicationError('invalid native event option text or object tip');
    }
    for (const field of ['title', 'description']) {
      if (Object.hasOwn(item, field) && (typeof item[field] !== 'string' || item[field].includes('{')))
        publicationError('invalid native event option tip content');
    }
    const content = face(item.title, item.description).value ?? inline({ title: absent, description: absent, notes: absent });
    return { kind: item.kind, ...(model && { definition: known(item.model_id) }), content };
  });
}

function potionOfferInspection(row, definition, surface) {
  const batch = row.potion_hover_tips;
  const primary = batch?.items?.[0];
  if (primary?.kind !== 'potion' || primary.model_id !== definition ||
      (batch.complete && typeof primary.title !== 'string')) {
    publicationError(`unbound native potion ${surface} hover`);
  }
  const tips = nativePublicTips(batch);
  if (tips.some((tip, index) => index > 0 && tip.kind !== 'card' && tip.kind !== 'text'))
    publicationError(`invalid native potion ${surface} extra tip`);
  return { kind: 'tooltip', subject: { kind: 'object', key: row.ref },
    source: `potion_${surface}_hover`, tips, complete: batch.complete };
}

function hasPotionOfferTips(rows) {
  return Array.isArray(rows) && rows.some(row => row && Object.hasOwn(row, 'potion_hover_tips'));
}

const orbNumericLabels = new Map([
  ['ORB.LIGHTNING_ORB', 'passive'], ['ORB.FROST_ORB', 'passive'], ['ORB.GLASS_ORB', 'passive'],
  ['ORB.DARK_ORB', 'passive_and_evoke'], ['ORB.PLASMA_ORB', 'none'],
]);

function addOrbInspections(details, { frame, publication, phase }, displayDetail) {
  const emptyKey = 'empty_orb_slot_hover_tip';
  const hasPresentation = row => row != null && (Object.hasOwn(row, 'hover_tip') || Object.hasOwn(row, 'numeric_labels'));
  if (Object.hasOwn(frame, emptyKey) || Array.isArray(frame.orbs) && frame.orbs.some(hasPresentation)) {
    publicationError('orb presentation belongs to the authoritative combat publication');
  }
  const active = Array.isArray(publication.enemies);
  const orbRows = Array.isArray(publication.orbs);
  const orbs = orbRows ? publication.orbs : [];
  const hasEmptyTip = Object.hasOwn(publication, emptyKey);
  if (hasEmptyTip || orbs.some(hasPresentation)) {
    const capacity = publication.orb_slots;
    const handPeek = phase === 'card_select' && publication.prompt?.kind === 'card_select' &&
      publication.prompt.selection_ui === 'hand' && publication.combat_pile_inspection === 'available';
    if (!active || (phase !== 'combat_play' && !handPeek) || frame.recovered_from !== undefined || !orbRows ||
        !Number.isInteger(capacity) || capacity < orbs.length || (hasEmptyTip && capacity === orbs.length)) {
      publicationError('unbound native orb presentation');
    }
    const refs = new Set();
    for (const [index, row] of orbs.entries()) {
      if (row?.position !== index || typeof row.ref !== 'string' || !row.ref || refs.has(row.ref)) {
        publicationError('invalid native orb slot binding');
      }
      refs.add(row.ref);
      if (hasPresentation(row) && (!Object.hasOwn(row, 'numeric_labels') ||
          !orbNumericLabels.has(row.kind) || orbNumericLabels.get(row.kind) !== row.numeric_labels)) {
        publicationError('invalid native orb numeric labels');
      }
    }
  }
  if (!active) return;

  function addTip(subject, tip) {
    if (!tip || typeof tip !== 'object' || Array.isArray(tip) || Object.keys(tip).length !== 2 ||
        [tip.title, tip.description].some(text => typeof text !== 'string' || !text.trim() || unresolvedTemplate.test(text))) {
      publicationError('invalid native orb hover tip');
    }
    const content = face(tip.title, tip.description).value;
    details.push({ kind: 'tooltip', source: 'orb_hover', subject, tips: [{ kind: 'text', content }] });
  }
  const displays = keyedRows(frame.orbs, 'index');
  for (const row of orbs) {
    const subject = { kind: 'orb', index: row.position };
    if (Object.hasOwn(row, 'hover_tip')) addTip(subject, row.hover_tip);
    else displayDetail(subject, displays.get(row.position));
  }
  if (hasEmptyTip) addTip({ kind: 'resource', resource: 'orb_slots' }, publication[emptyKey]);
}

function topBarFloor({ frame, state, publication, phase }) {
  if (Object.hasOwn(frame, 'top_bar_floor')) {
    publicationError('top-bar floor belongs to the authoritative publication');
  }
  const floor = publication.top_bar_floor;
  if (floor === undefined) return absent;
  const value = intField(floor);
  const room = state.context?.room_type;
  const inWindow = phase === 'map_select' && room === 'Map' ||
    phase === 'combat_play' && (room === 'Monster' || room === 'Elite' || room === 'Boss');
  if (value.state !== 'known' || value.value < 0 || !inWindow) {
    publicationError('invalid native top-bar floor');
  }
  return frame.recovered_from === undefined ? value : absent;
}

function topBarBossReadout({ frame, state, publication, phase }) {
  const key = 'top_bar_boss';
  if (Object.hasOwn(frame, key)) {
    publicationError('top-bar boss belongs to the authoritative publication');
  }
  if (!Object.hasOwn(publication, key)) return;
  const row = publication[key];
  if ((phase !== 'map_select' && phase !== 'combat_play') || !row || typeof row !== 'object' || Array.isArray(row) ||
      Object.keys(row).some(field => field !== 'icons' && field !== 'title' && field !== 'description') ||
      !Array.isArray(row.icons) || row.icons.length > 2 ||
      (row.icons.length === 0 && (phase !== 'combat_play' || state.context?.room_type !== 'Boss')) || (row.icons.length === 2
        ? row.icons[0] === row.icons[1] || row.icons.some(icon => !gloryBossIcons.has(icon))
        : row.icons.some(icon => !topBarBossIcons.has(icon)))) {
    publicationError('invalid native top-bar boss icons');
  }
  for (const field of ['title', 'description']) {
    if (Object.hasOwn(row, field) && (row.icons.length === 0 || typeof row[field] !== 'string' ||
        !row[field].trim() || unresolvedTemplate.test(row[field]))) {
      publicationError('invalid native top-bar boss tooltip');
    }
  }
  if (frame.recovered_from === undefined) return row;
}

function buildInspections(decision, sceneType, bosses, shopDisplay, topBarBoss) {
  const { publication, state, frame } = decision;
  if (Object.hasOwn(frame, 'potion_hover_tips') || Object.hasOwn(publication, 'potion_hover_tips') ||
      hasPotionOfferTips(frame.choices)) {
    publicationError('potion offer hover belongs to its authoritative offer row');
  }
  const page = publication.event_page;
  const details = [];
  function detail(subject, text) {
    if (text.state === 'known') details.push({ kind: 'detail', subject, content: text.value });
  }
  if (page) {
    detail({ kind: 'scene' }, face(page.title, page.description));
  }
  else if (sceneType === 'event') detail({ kind: 'scene' }, face(frame.event_name, frame.description));
  detail({ kind: 'player' }, face(state.player?.name));
  detail({ kind: 'map' }, face(state.context?.act_name));
  for (const { subject, name } of bosses) detail(subject, face(name));
  if (topBarBoss) {
    const content = face(topBarBoss.title, topBarBoss.description);
    if (content.state === 'known') details.push({ kind: 'tooltip', subject: { kind: 'top_bar_boss' },
      tips: [{ kind: 'text', content: content.value }] });
  }
  function displayDetail(subject, display) {
    if (display) detail(subject, face(display.name, display.description));
  }
  for (const [index, row] of (publication.relics ?? []).entries()) {
    const display = state.player?.relics?.[index];
    const title = inspectedRelicTitle(row, false);
    if (title !== undefined && display?.name != null && title !== display.name) {
      publicationError('conflicting native relic inspection titles');
    }
    detail({ kind: 'relic', index }, face(title ?? display?.name, display?.description));
  }
  if (sceneType === 'rewards') {
    for (const row of publication.rewards ?? []) {
      const title = inspectedRelicTitle(row, true);
      if (title !== undefined) detail({ kind: 'object', key: row.ref }, face(title));
      if (Object.hasOwn(row, 'potion_hover_tips')) {
        if (frame.recovered_from !== undefined || row.kind !== 'potion')
          publicationError('unbound native potion reward hover');
        details.push(potionOfferInspection(row, row.model_id, 'reward'));
      }
    }
  }
  const potions = keyedRows(state.player?.potions, 'index');
  if (state.player?.potions?.some(row => row && Object.hasOwn(row, 'holder_hover_tips')))
    publicationError('potion hover tips belong to the authoritative holder row');
  const holders = publication.potions ?? [];
  const holderWindow = sceneType === 'combat' && decision.phase === 'combat_play' && publication.combat_pile_inspection === 'available' ||
    sceneType === 'map' && decision.phase === 'map_select' && state.context?.room_type === 'Map' &&
    publication.legal_actions?.some(row => row.command?.action === 'select_map_node');
  for (const row of holders) {
    const display = potions.get(row.index);
    if (display && display.slot !== row.slot) publicationError('potion display references a different slot');
    const subject = { kind: 'object', key: row.ref };
    displayDetail(subject, display);
    if (Object.hasOwn(row, 'holder_hover_tips')) {
      if (!holderWindow || frame.recovered_from !== undefined || !display ||
          !Number.isInteger(row.slot) || row.slot < 0 || row.slot >= state.player.max_potion_count ||
          !Number.isInteger(state.player.max_potion_count) || typeof row.ref !== 'string' || !row.ref ||
          typeof row.kind !== 'string' || !/^POTION\.[A-Z0-9_]+$/.test(row.kind) ||
          holders.some(other => other !== row && (other.ref === row.ref || other.slot === row.slot || other.index === row.index))) {
        publicationError('unbound native potion holder hover tips');
      }
      const tips = nativePublicTips(row.holder_hover_tips);
      if (tips.some(tip => tip.kind !== 'card' && tip.kind !== 'text'))
        publicationError('invalid native potion holder tip type');
      details.push({ kind: 'tooltip', subject, source: 'potion_holder_hover', tips, complete: row.holder_hover_tips.complete });
    }
  }
  if (shopDisplay) {
    for (const row of publication.choices ?? []) {
      if (row.offer_kind !== 'relic' && row.offer_kind !== 'potion') continue;
      const subject = { kind: 'object', key: row.ref };
      const display = shopDisplay[row.offer_kind]?.get(row.index);
      displayDetail(subject, display);
      if (display && Object.hasOwn(display, 'relic_inspection'))
        details.push(...shopRelicInspection(row, display.relic_inspection, subject));
    }
  }
  if (Array.isArray(publication.enemies)) {
    const enemies = keyedRows(state.enemies, 'index');
    const powersByOwner = new Map([['player', { owner: { kind: 'player' }, rows: frame.player_powers }]]);
    for (const [position, enemy] of publication.enemies.entries()) {
      const display = enemies.get(enemy.index);
      displayDetail({ kind: 'object', key: enemy.ref }, display);
      if (powersByOwner.has(enemy.ref)) publicationError('duplicate native enemy reference');
      addIntentInspections(details, decision, enemy, position);
      powersByOwner.set(enemy.ref, { owner: { kind: 'creature', key: enemy.ref }, rows: display?.powers });
    }
    const osty = state.osty;
    if (typeof osty?.ref === 'string' &&
        publication.pets?.some(pet => pet.ref === osty.ref && pet.kind === 'MONSTER.OSTY')) {
      displayDetail({ kind: 'object', key: osty.ref }, osty);
    }
    const nextPowerIndex = new Map();
    for (const power of publication.effects ?? []) {
      const source = powersByOwner.get(power.owner);
      if (!source?.rows) continue;
      const index = nextPowerIndex.get(power.owner) ?? 0;
      nextPowerIndex.set(power.owner, index + 1);
      displayDetail({ kind: 'power', owner: source.owner, index }, source.rows[index]);
    }
  }
  addOrbInspections(details, decision, displayDetail);
  const optionDisplay = sceneType === 'event' ? keyedRows(frame.options, 'index') : new Map();
  for (const row of publication.choices ?? []) {
    if (Object.hasOwn(row, 'potion_hover_tips')) {
      // The current shelf corroborates stock and ordinal. The authoritative
      // choice supplies the offer identity even when purchase is disabled.
      if (sceneType !== 'shop' || decision.phase !== 'shop' || state.context?.room_type !== 'Shop' ||
          frame.recovered_from !== undefined || row.offer_kind !== 'potion' ||
          shopDisplay?.potion?.get(row.index)?.is_stocked !== true) {
        publicationError('unbound native potion shop hover');
      }
      details.push(potionOfferInspection(row, row.definition_id, 'shop'));
    }
    if (Object.hasOwn(row, 'hover_tips')) details.push(eventFocusInspection(row, page, sceneType));
    if (Object.hasOwn(row, 'lethal_warning') && sceneType !== 'event') publicationError('event button warning outside event');
    if (row.event_id == null) continue;
    const display = optionDisplay.get(row.index);
    if (display?.text_key != null && display.text_key !== row.option_key) {
      publicationError('event option identity does not match its display');
    }
    if (display && display.lethal_warning !== row.lethal_warning) publicationError('conflicting native event button warning');
    const content = face(row.title ?? display?.title, row.description ?? display?.description);
    if (content.state === 'known') details.push({ kind: 'detail', subject: { kind: 'object', key: row.ref },
      content: eventOptionContent(content.value, eventOptionTextSource(row.event_id, row.option_key)) });
  }
  return details.length ? known(details) : absent;
}

/** Project the reviewed CLI fields and an optional same-decision get_map reply. */
export function projectCliObservation(decision, binding, options) {
  return projectObservation(decision, binding, options);
}

// Reuse public grouping keys across adjacent decisions. Instance bindings are rebuilt.
export function createCliObservationProjector() {
  let previous;
  return (decision, binding, options) => {
    const current = { keys: new Map(), previous };
    const observation = projectObservation(decision, binding, options, current);
    previous = { keys: current.keys };
    return observation;
  };
}

function projectObservation(decision, binding, {
  mapQuery, canonicalCardParameters,
} = {}, reuse) {
  if (binding?.revision !== decision?.revision || !binding?.scene || binding.kind === 'incomplete') {
    const gaps = binding?.gaps?.map(gap => gap.code).join(', ');
    publicationError(gaps ? 'unsupported public action domain (' + gaps + ')' : 'requires an action binding for this decision');
  }
  const { state, publication } = decision;
  if (state.player == null || state.context == null) publicationError('missing player or context');
  const visibleQueue = visibleCombatQueue(decision);
  const topBarBoss = topBarBossReadout(decision);
  if (publication.health_bar_cues_source !== undefined) {
    const canPeekHealthBars = decision.phase === 'card_select' && binding.scene.type === 'card_select' &&
      publication.combat_pile_inspection === 'available';
    if (publication.health_bar_cues_source !== 'native_health_bar_v1' ||
        (decision.phase !== 'combat_play' && !canPeekHealthBars) || !Array.isArray(publication.enemies)) {
      publicationError('invalid native health bar warning source');
    }
  }
  const { player: rawPlayer, context } = state;
  const byOwner = new Map();
  for (const row of publication.effects ?? []) {
    if (!byOwner.has(row.owner)) byOwner.set(row.owner, []);
    byOwner.get(row.owner).push(powerFacts(row, decision.power_values_source));
  }
  const powers = owner => Array.isArray(publication.effects) ? known(byOwner.get(owner) ?? []) : absent;
  const battle = buildBattle(decision, powers);
  const map = mapProjection(publication, context);
  if (binding.scene.type === 'map' && map.state !== 'known') publicationError('map decision has no known map');
  const bosses = queryBossDetails(decision, map, mapQuery);
  const cards = buildCards(decision, reuse, canonicalCardParameters);
  const combat = cards.combat === null ? inapplicable : known({
    player_turn: intField(publication.player_turn), energy: intField(state.energy),
    max_energy: intField(state.max_energy), stars: intField(publication.stars, inapplicable),
    orb_slots: intField(publication.orb_slots),
    ...cards.combat, visible_queue: visibleQueue,
    pets: entries(publication.pets, row => ({
      ...creatureHealth(row, undefined, decision), key: row.ref, definition: stringField(row.kind),
      block: intField(row.block), alive: boolField(row.alive), powers: powers(row.ref),
    })),
    orbs: entries(publication.orbs, row => ({
      definition: stringField(row.kind), position: intField(row.position),
      passive: intField(row.passive), evoke: intField(row.evoke), numeric_labels: stringField(row.numeric_labels),
    })),
  });
  const player = {
    character: stringField(publication.character), ascension: intField(context.ascension),
    act: intField(context.act), act_definition: stringField(context.act_id),
    floor: intField(context.floor), total_floor: topBarFloor(decision), block: intField(rawPlayer.block),
    gold: intField(rawPlayer.gold), ...playerHealth(rawPlayer, decision), max_potion_count: intField(rawPlayer.max_potion_count),
    relics: entries(publication.relics, row => relicFacts(row, decision.inventory_values_source)),
    potions: entries(publication.potions, row => ({
      key: row.ref, definition: stringField(row.kind), target_type: stringField(row.target_type),
      usage: stringField(row.usage), position: intField(row.slot),
      parameters: inventoryParameters(row, decision.inventory_values_source),
    })),
    powers: powers('player'), deck: cards.deck, combat,
  };

  const shelves = binding.scene.type === 'shop' ? shopShelves(decision) : undefined;
  const fields = sceneFields(decision, binding, cards, shelves);
  const inspections = buildInspections(decision, binding.scene.type, bosses, shelves?.display, topBarBoss);
  const scene = Object.assign(binding.scene, {
    room_type: stringField(context.room_type), boss: stringField(context.boss?.id), map, battle, ...fields,
  });
  if (decision.phase === 'map_select' || decision.phase === 'combat_play') {
    scene.top_bar_bosses = topBarBoss ? known([...topBarBoss.icons]) : absent;
  }
  return { player, scene, card_refs: [...cards.cardRefs.values()], inspections };
}
