import { isDeepStrictEqual } from 'node:util';

const phases = new Map([
  ['combat_play', 'combat'], ['map_select', 'map'], ['event_choice', 'event'],
  ['shop', 'shop'], ['rest_site', 'rest'], ['reward_screen', 'rewards'],
  ['card_select', 'card_select'], ['card_reward', 'card_reward'],
  ['bundle_select', 'bundle_select'], ['treasure', 'treasure'],
]);
const potionScenes = new Set(['combat', 'map', 'event', 'crystal', 'shop', 'rest', 'rewards', 'treasure',
  'card_select', 'card_reward', 'bundle_select']);
const purchaseIndices = new Map([['buy_card', 'card_index'], ['buy_relic', 'relic_index'], ['buy_potion', 'potion_index']]);
const chooseRoutes = new Map([
  ['select_card_reward', ['card_reward', 'candidates', 'reward_card', 'card_index']],
  ['select_reward_alternative', ['card_reward', 'alternatives', 'reward_alternative', 'alternative_index']],
  ['select_bundle', ['bundle_select', 'candidates', 'bundle', 'bundle_index']],
]);
const trialConfirmation = 'ABANDON_RUN_CONFIRMATION.header';
const trialAnswers = ['GENERIC_POPUP.confirm', 'GENERIC_POPUP.cancel'];
const isKey = value => typeof value === 'string' && value.length > 0;
const isIndex = value => Number.isInteger(value) && value >= 0 && value <= 2147483647;
const submit = selected => ({ operation: 'choose', control: 'submit', selected });

function requireBinding(condition, detail) {
  if (!condition) throw new TypeError(`Invalid sts2-cli action binding: ${detail}`);
}

function hasFields(value, ...fields) {
  return value !== null && typeof value === 'object' && !Array.isArray(value) &&
    Object.keys(value).length === fields.length && fields.every(field => Object.hasOwn(value, field));
}

function refIndex(rows, name) {
  requireBinding(Array.isArray(rows), `${name} is missing`);
  const indexed = new Map();
  for (const row of rows) {
    requireBinding(isKey(row?.ref) && !indexed.has(row.ref), `${name} must have unique instance references`);
    indexed.set(row.ref, row);
  }
  return indexed;
}

function parameterRef(row, index, role) {
  const parameter = row.parameters[index];
  requireBinding(hasFields(parameter, 'role', 'ref') && parameter.role === role && isKey(parameter.ref),
    `${row.command.action} requires a ${role} reference`);
  return parameter.ref;
}

function checkRow(row) {
  const { command, parameters } = row ?? {};
  requireBinding(hasFields(row, 'command', 'parameters') &&
    hasFields(command, 'cmd', 'action', 'args') && command.cmd === 'action' &&
    isKey(command.action) && Array.isArray(parameters),
    'malformed finite action row');
}

function checkArgs(row, count, ...keys) {
  const { command: { action, args }, parameters } = row;
  requireBinding(parameters.length === count && hasFields(args, ...keys) && keys.every(key => isIndex(args[key])),
    `${action} has unexpected arguments or roles`);
}

function matchingRecord(index, ref, position, role) {
  const record = index.get(ref);
  requireBinding(record && record.index === position, `${role} reference and index disagree`);
  return record;
}

function checkChoice(row, choice) {
  const { action, args } = row.command;
  requireBinding(choice?.action === action && choice.enabled === true &&
    (choice.argument === null || args[choice.argument] === choice.index), `${action} disagrees with its scene entry`);
}

function deckOption(choice) {
  return choice.action === 'choose_option' && (choice.kind === 'SMITH' || choice.kind === 'COOK');
}

function addParentArgument(choice, type, lookup) {
  const shop = type === 'shop' && choice.action === 'remove_card';
  const rest = type === 'rest' && deckOption(choice);
  requireBinding(shop || rest, 'unexpected card argument on a scene entry');
  const argument = choice.card_argument;
  const cook = rest && choice.kind === 'COOK';
  const ordered = argument?.order === 'ordered';
  const opens = Object.hasOwn(argument ?? {}, 'submission');
  requireBinding(hasFields(argument, 'candidates', 'minimum', 'maximum', 'allow_repeated', 'order', ...(opens ? ['submission'] : [])) &&
    (!opens || (argument.submission === 'open_selection' && choice.enabled === true)) &&
    Array.isArray(argument.candidates) && isIndex(argument.minimum) && argument.maximum === argument.minimum &&
    argument.allow_repeated === false && (argument.order === 'unordered' || (cook && ordered)) && typeof choice.enabled === 'boolean',
  'malformed parent card argument');
  const { minimum, maximum } = argument;
  requireBinding((!shop || minimum === 1) && (choice.kind !== 'COOK' || minimum === 2) &&
    (!choice.enabled || (minimum > 0 && minimum <= argument.candidates.length)), 'invalid parent card argument count');

  const cards = lookup('cards');
  const candidates = [...argument.candidates];
  const indices = new Map();
  for (const [index, key] of candidates.entries()) {
    requireBinding(isKey(key) && cards.get(key)?.zone === 'deck' && !indices.has(key),
      'parent argument candidates must be distinct published deck instances');
    indices.set(key, index);
  }
  const card_argument = { ...argument, candidates, previews: { state: 'not_provided' } };
  const common = { key: choice.ref, enabled: { state: 'known', value: choice.enabled }, card_argument };
  const entry = shop ? { ...common, kind: 'removal_service' }
    : { ...common, kind: 'rest_option', option_kind: choice.kind };
  return { entry, indices, minimum, maximum, ordered };
}

function normalizeRow(row, context) {
  checkRow(row);
  const { type, lookup, gaps, seenChoices, seenClaims, seenDrops, parentArguments } = context;
  const { action, args } = row.command;
  switch (action) {
    case 'play_card':
    case 'use_potion':
    case 'discard_potion': {
      const potion = action !== 'play_card';
      requireBinding(potion ? potionScenes.has(type) : type === 'combat', `${action} outside its phase`);
      requireBinding(!potion || !context.combatPicker, 'pending combat choice cannot settle a potion');
      const sourceIndex = potion ? 'potion_index' : 'card_index';
      const targetIndex = Object.hasOwn(args ?? {}, 'target_index');
      requireBinding(!targetIndex || (type === 'combat' && action !== 'discard_potion'), `${action} cannot have a target here`);
      checkArgs(row, targetIndex ? 2 : 1, sourceIndex, ...(targetIndex ? ['target_index'] : []));
      const source = parameterRef(row, 0, 'source');
      const record = matchingRecord(lookup(potion ? 'potions' : 'cards'), source, args[sourceIndex], 'source');
      requireBinding(potion || record.zone === 'hand', 'card action does not refer to the current hand');
      if (action === 'discard_potion') return { operation: 'discard', source };
      const target = targetIndex ? parameterRef(row, 1, 'target') : null;
      if (targetIndex) matchingRecord(lookup('enemies'), target, args.target_index, 'target');
      return { operation: 'use', source, target };
    }
    case 'end_turn':
      requireBinding(type === 'combat', 'end_turn outside combat');
      checkArgs(row, 0);
      return { operation: 'end_turn' };
    case 'select_map_node': {
      requireBinding(type === 'map', 'travel outside a map decision');
      checkArgs(row, 1, 'row', 'col');
      const point = lookup('map').get(parameterRef(row, 0, 'map_node'));
      const { row: rank, col } = args;
      requireBinding(point?.row === rank && point.col === col, 'map reference disagrees with the joint destination');
      return { operation: 'travel', destination: { row: rank, col } };
    }
    case 'choose_option': {
      requireBinding(type === 'event' || type === 'rest' || type === 'crystal', 'choose_option outside its phase');
      checkArgs(row, type === 'crystal' ? 4 : 1, 'option_index');
      const ref = parameterRef(row, 0, 'choice');
      const choice = matchingRecord(lookup('choices'), ref, args.option_index, 'choice');
      checkChoice(row, choice);
      requireBinding(choice.argument === 'option_index', 'choose_option has a different route from its scene entry');
      seenChoices.add(ref);
      if (type === 'crystal') return normalizeDivine(row, choice, lookup('crystal_cells'));
      if (type === 'rest' && deckOption(choice)) {
        if (choice.card_argument?.submission === 'open_selection') return submit([ref]);
        if (parentArguments.has(ref)) return { kind: 'option_cards', option: ref };
        gaps.push({ code: 'unpublished_card_argument', action, option: ref, option_kind: choice.kind });
        return null;
      }
      return submit([ref]);
    }
    case 'buy_card':
    case 'buy_relic':
    case 'buy_potion':
    case 'remove_card': {
      requireBinding(type === 'shop', `${action} outside a shop decision`);
      const indexKey = purchaseIndices.get(action);
      checkArgs(row, 1, ...(indexKey ? [indexKey] : []));
      const shop_entry = parameterRef(row, 0, 'shop_entry');
      const choice = lookup('choices').get(shop_entry);
      checkChoice(row, choice);
      requireBinding(choice.argument === (indexKey ?? null), `${action} has a different route from its scene entry`);
      seenChoices.add(shop_entry);
      if (action === 'remove_card') {
        if (choice.card_argument?.submission === 'open_selection') return { operation: 'buy', shop_entry };
        if (parentArguments.has(shop_entry)) return { kind: 'purchase_cards', shop_entry };
        gaps.push({ code: 'unpublished_card_argument', action, shop_entry });
        return null;
      }
      return { operation: 'buy', shop_entry };
    }
    case 'leave_room': {
      requireBinding(type === 'shop' || type === 'rest', 'leave_room outside its phase');
      checkArgs(row, 1);
      const ref = parameterRef(row, 0, 'choice');
      const choice = lookup('choices').get(ref);
      checkChoice(row, choice);
      requireBinding(choice.argument === null, 'leave_room cannot take an argument');
      seenChoices.add(ref);
      return { operation: 'leave', scope: 'room' };
    }
    case 'leave_rewards':
      requireBinding(type === 'rewards', 'leave_rewards outside a reward screen');
      checkArgs(row, 0);
      return { operation: 'leave', scope: 'rewards' };
    case 'open_chest':
      requireBinding(type === 'treasure' && context.treasureStage === 'unopened', 'open_chest without an unopened chest');
      checkArgs(row, 0);
      return { operation: 'open_chest' };
    case 'take_reward':
    case 'skip_reward': {
      requireBinding(type === 'rewards' || (type === 'treasure' && context.treasureStage === 'revealed'),
        `${action} outside a revealed reward phase`);
      checkArgs(row, 1, 'reward_index');
      const reward = parameterRef(row, 0, 'reward');
      const entry = matchingRecord(lookup('rewards'), reward, args.reward_index, 'reward');
      requireBinding(action !== 'take_reward' || entry.enabled === true, 'take_reward references a disabled reward');
      (action === 'take_reward' ? seenClaims : seenDrops).add(reward);
      return { operation: action, reward };
    }
  }

  const chooseRoute = chooseRoutes.get(action);
  if (chooseRoute) {
    const [sceneType, group, role, arg] = chooseRoute;
    requireBinding(type === sceneType, `${action} outside its pending choice phase`);
    checkArgs(row, 1, arg);
    const ref = parameterRef(row, 0, role);
    matchingRecord(lookup(group), ref, args[arg], role);
    seenChoices.add(ref);
    return submit([ref]);
  }

  gaps.push({ code: 'unsupported_cli_action', action });
  return null;
}

function normalizeDivine(row, choice, cells) {
  const [toolParam, xParam, yParam] = row.parameters.slice(1);
  const [tool, x, y] = [toolParam, xParam, yParam].map((parameter, index) => {
    const role = ['tool', 'x', 'y'][index];
    requireBinding(hasFields(parameter, 'role', 'value') && parameter.role === role, `divine requires ${role}`);
    return parameter.value;
  });
  requireBinding((tool === 'small' || tool === 'big') && isIndex(x) && isIndex(y) && x <= 10 && y <= 10,
    'invalid crystal tool or original cell coordinate');
  const cell = cells.get(choice.cell_ref);
  requireBinding(choice.tool === tool && cell?.x === x && cell.y === y && cell.hidden === true &&
    row.command.args.option_index === 2 * (y * 11 + x) + (tool === 'small' ? 0 : 1),
  'crystal action, original cell, and native option disagree');
  return { operation: 'divine', tool, x, y };
}

function selectionIndices(keys, { indices, minimum, maximum, wirePositions }, ordered) {
  if (!Array.isArray(keys) || keys.length < minimum || keys.length > maximum) return null;
  const selected = [];
  const used = ordered ? new Set() : null;
  let last = -1;
  for (const key of keys) {
    const index = indices.get(key);
    if (index === undefined || (ordered ? used.has(index) : index <= last)) return null;
    used?.add(index);
    selected.push(wirePositions ? wirePositions[index] : index);
    last = index;
  }
  if (wirePositions && !ordered) selected.sort((a, b) => a - b);
  return selected.join(',');
}

export function isDarvTransformPrompt(prompt) {
  return prompt?.kind === 'card_select' && prompt.source === 'DARV.pages.INITIAL.options.ASTROLABE' &&
    prompt.transform_source === 'RELIC.ASTROLABE' && prompt.selection_order_schema === 'autospire-selection-order-v3' &&
    prompt.selection_order === 'ordered' && prompt.selection_ui === 'grid' && prompt.allow_repeated === false &&
    prompt.parameter_role === 'selected' && prompt.min_select === 3 && prompt.max_select === 3 && prompt.cancelable === false &&
    Array.isArray(prompt.candidates) && prompt.candidates.length > 3;
}

function checkCardRewardPrompt(prompt, candidates, canSkip) {
  const { min_select: minimum, max_select: maximum, alternatives } = prompt;
  requireBinding((minimum === undefined || minimum === 1) && (maximum === undefined || maximum === 1) &&
    candidates.size > 0, 'card reward requires exactly one answer and at least one card');
  for (const [index, candidate] of prompt.candidates.entries()) {
    requireBinding(candidate.index === index, 'reward card index disagrees with its native position');
  }
  let hasSkip = false;
  for (const [index, alternative] of alternatives.entries()) {
    requireBinding(alternative.index === index && !candidates.has(alternative.ref),
      'reward alternative must have its own reference and native position');
    if (typeof alternative.kind === 'string' && alternative.kind.toLowerCase() === 'skip') hasSkip = true;
  }
  requireBinding(canSkip === undefined || canSkip === hasSkip, 'card reward can_skip disagrees with its alternatives');
}

function bindPending(prompt, cards, cardRefScope, inspection) {
  const { candidates, min_select: minimum, max_select: requestedMax, cancelable, selection_order: order } = prompt;
  const normalization = prompt.submission_order_normalization;
  requireBinding(prompt.selection_order_schema === 'autospire-selection-order-v3' && prompt.allow_repeated === false &&
    prompt.parameter_role === 'selected' && Array.isArray(candidates) && candidates.length > 0 &&
    isIndex(minimum) && isIndex(requestedMax) &&
    typeof cancelable === 'boolean' && (prompt.selection_ui === 'hand' || prompt.selection_ui === 'grid'),
  'invalid pending card selection contract');
  const maximum = Math.min(requestedMax, candidates.length);
  const ordered = order === 'ordered';
  requireBinding(minimum <= maximum && (ordered || order === 'unordered') && (!ordered || maximum > 1),
    'invalid selection bounds or order');
  let definitions;
  if (normalization !== undefined) {
    requireBinding(normalization === 'definition_ordinal_v1' && ordered &&
      prompt.selection_ui === 'grid' && minimum === 5 && requestedMax === 5 && candidates.length > 5 && !cancelable,
    'invalid pending selection definition order');
    definitions = new Map();
  }
  const indices = new Map();
  const publicOrder = prompt.candidate_display_order_known;
  const drawSlots = [];
  for (const [index, candidate] of candidates.entries()) {
    const ref = candidate?.ref;
    const card = cards.get(ref);
    requireBinding(candidate?.index === index && isKey(ref) && card && !indices.has(ref),
      'pending candidates must be distinct published card instances with matching indices');
    indices.set(ref, index);
    if (definitions) {
      requireBinding(card.zone === 'deck' && typeof card.kind === 'string' && /^CARD\.[A-Z0-9_]+$/.test(card.kind),
        'selection definition order requires published permanent card definitions');
      definitions.set(ref, card.kind);
    }
    if (card.zone === 'draw') drawSlots.push(index);
  }
  // The producer keeps the draw grid's order certificate when its candidate
  // faces are visible but the full pile is unavailable.
  const concealedDraw = typeof publicOrder === 'boolean' && drawSlots.length === 0 &&
    cardRefScope === 'combat_decision_v1' && (inspection === 'blocked' || inspection === 'unknown') &&
    candidates.every(({ ref }) => cards.get(ref).zone === 'offer');
  requireBinding(publicOrder === undefined || (typeof publicOrder === 'boolean' && prompt.selection_ui === 'grid'
    && (drawSlots.length === candidates.length || concealedDraw)), 'invalid draw selection display-order evidence');
  // A draw grid without a display-order certificate cannot expose the native
  // order through model candidates or their reference table.
  let candidateRows = candidates;
  let wirePositions;
  if (publicOrder === undefined && drawSlots.length > 1 && prompt.selection_ui === 'grid') {
    const byRef = drawSlots.map(i => candidates[i]).sort((a, b) => a.ref < b.ref ? -1 : a.ref > b.ref ? 1 : 0);
    candidateRows = candidates.slice();
    drawSlots.forEach((slot, i) => { candidateRows[slot] = byRef[i]; });
    wirePositions = candidateRows.map((row, index) => {
      indices.set(row.ref, index);
      return row.index;
    });
  }
  const references = candidateRows.map(row => ({ kind: 'reference', key: row.ref }));
  // The native selector resolves skip_select and an empty select_cards through the same empty answer.
  const canCancel = minimum > 0 && cancelable;
  const selection = { candidates: references, minimum, maximum, ui: prompt.selection_ui, order,
    allow_repeated: false, cancelable: canCancel };
  if (definitions) selection.submission_order_normalization = normalization;
  if (prompt.transform_source !== undefined) {
    requireBinding(isDarvTransformPrompt(prompt) && candidates.every(row => cards.get(row.ref).zone === 'deck'),
    'invalid native transform selection source');
    selection.transform_source = prompt.transform_source;
  }
  if ((drawSlots.length || concealedDraw) && prompt.selection_ui === 'grid') {
    selection.candidate_display_order = publicOrder === true ? 'native' : 'unverified';
  }
  const domain = { indices, minimum, maximum, wirePositions };
  function selectedIndices(action) {
    if (action?.operation !== 'choose') return null;
    if (action.control === 'cancel' && canCancel && hasFields(action, 'operation', 'control')) return '';
    if (action.control !== 'submit' || !hasFields(action, 'operation', 'control', 'selected')) return null;
    if (definitions) {
      if (!Array.isArray(action.selected) || action.selected.length !== minimum) return null;
      let previous = '';
      for (const ref of action.selected) {
        const definition = definitions.get(ref);
        if (definition === undefined || definition < previous) return null;
        previous = definition;
      }
    }
    return selectionIndices(action.selected, domain, ordered);
  }
  return { selection, selectedIndices, candidateRows };
}

function actionKey(action) {
  const operation = action?.operation;
  // Length distinguishes the source from any opaque characters in either key.
  switch (operation) {
    case 'use':
      if (isKey(action.source) && (action.target === null || isKey(action.target))) {
        return `use:${action.source.length}:${action.source}:${action.target ?? ''}`;
      }
      break;
    case 'discard':
      if (isKey(action.source)) return `discard:${action.source}`;
      break;
    case 'buy':
      if (isKey(action.shop_entry)) return `buy:${action.shop_entry}`;
      break;
    case 'choose':
      if (isKey(action.selected?.[0])) return `choose:${action.selected[0]}`;
      break;
    case 'travel':
      if (isIndex(action.destination?.row) && isIndex(action.destination?.col)) {
        return `travel:${action.destination.row}:${action.destination.col}`;
      }
      break;
    case 'divine':
      if ((action.tool === 'small' || action.tool === 'big') && isIndex(action.x) && isIndex(action.y)) {
        return `divine:${action.tool}:${action.x}:${action.y}`;
      }
      break;
    case 'take_reward':
    case 'skip_reward':
      if (isKey(action.reward)) return `${operation}:${action.reward}`;
      break;
    case 'leave':
      if (action.scope === 'rewards' || action.scope === 'room') return `leave:${action.scope}`;
      break;
    case 'open_chest':
    case 'end_turn': return operation;
  }
  return null;
}

function finiteCommandKey(command) {
  const keys = Object.keys(command.args).sort();
  return `${command.action}:${keys.map(key => `${key}=${command.args[key]}`).join(',')}`;
}

function routeDeckArgument(action, { command, argument }) {
  if (action.operation === 'buy') {
    if (!hasFields(action, 'operation', 'shop_entry', 'cards')) return null;
  } else if (!hasFields(action, 'operation', 'control', 'selected', 'cards') || action.control !== 'submit' ||
      !Array.isArray(action.selected) || action.selected.length !== 1) return null;
  const indices = selectionIndices(action.cards, argument, argument.ordered);
  return indices === null ? null : { ...command, args: { ...command.args, indices } };
}

/**
 * Bind the domain and command routes to a single CLI revision. A caller may
 * supply the verified producer identity from its launch or capture metadata.
 */
export function bindCliActions({ frame, publication, phase, revision, card_ref_scope: cardRefScope }, profile) {
  const base = { revision };
  if (profile !== undefined) {
    requireBinding(typeof profile?.producer_id === 'string' && /^[0-9a-f]{64}$/.test(profile.producer_id),
      'producer profile requires the verified SHA-256 identity');
    base.producer_id = profile.producer_id;
  }
  if (phase === 'game_over') {
    requireBinding(publication.legal_actions.length === 0 && !publication.prompt, 'terminal publication has actions');
    return { ...base, kind: 'terminal', actions: { kind: 'terminal' }, scene: { type: 'terminal' } };
  }

  const type = phase === 'event_choice' && frame.minigame === 'crystal_sphere' ? 'crystal' : phases.get(phase);
  const gaps = [];
  function incomplete() {
    return { ...base, kind: 'incomplete', gaps };
  }
  if (!type) {
    gaps.push({ code: 'unsupported_cli_phase', phase });
    return incomplete();
  }
  if (type === 'crystal') {
    requireBinding(frame.crystal_context?.grid_width === 11 && frame.crystal_context?.grid_height === 11,
      'missing 11×11 crystal grid context');
  }
  if (type === 'treasure') {
    requireBinding(frame.treasure_stage === 'unopened' || frame.treasure_stage === 'revealed', 'missing treasure stage');
  }
  const promptType = ['card_select', 'card_reward', 'bundle_select'].includes(type) ? type : null;
  const { prompt } = publication;
  if (promptType && prompt?.kind !== promptType) {
    gaps.push({ code: 'missing_cli_selection_prompt', phase });
    return incomplete();
  }
  requireBinding(promptType || !prompt, 'selection prompt disagrees with its phase');

  const indexed = new Map();
  function lookup(name) {
    if (!indexed.has(name)) {
      const source = name === 'crystal_cells' ? frame : name === 'candidates' || name === 'alternatives' ? prompt : publication;
      indexed.set(name, refIndex(source[name], name));
    }
    return indexed.get(name);
  }
  const parentArguments = new Map();
  if (type === 'shop' || type === 'rest') {
    for (const choice of lookup('choices').values()) {
      if (Object.hasOwn(choice, 'used')) {
        const hasArgument = Object.hasOwn(choice, 'card_argument');
        requireBinding(type === 'shop' && choice.offer_kind === 'service' && choice.action === 'remove_card' &&
          choice.kind === 'remove_card' && choice.argument === null && typeof choice.used === 'boolean' &&
          (choice.used ? choice.enabled === false && choice.price == null && !hasArgument
            : isIndex(choice.price) && hasArgument), 'invalid native shop removal service status');
      }
      // Legacy disabled removals do not distinguish insufficient gold from
      // a used service. Their candidate rows cannot attest a visible picker.
      if (type === 'shop' && choice.action === 'remove_card' && choice.enabled === false &&
          !Object.hasOwn(choice, 'used')) continue;
      if (Object.hasOwn(choice, 'card_argument')) parentArguments.set(choice.ref, addParentArgument(choice, type, lookup));
    }
  }
  const byAction = new Map();
  const commands = new Set();
  const seenChoices = new Set();
  const seenClaims = new Set();
  const seenDrops = new Set();
  const context = {
    type, lookup, gaps, seenChoices, seenClaims, seenDrops,
    parentArguments, treasureStage: frame.treasure_stage,
    combatPicker: promptType !== null &&
      (Array.isArray(publication.enemies) || publication.combat_pile_inspection !== undefined),
  };
  const rules = [];
  for (const row of publication.legal_actions) {
    const action = normalizeRow(row, context);
    if (!action) continue;
    let key = actionKey(action);
    let argument;
    if (action.kind === 'option_cards') {
      key = `choose:${action.option}`;
      argument = parentArguments.get(action.option);
    } else if (action.kind === 'purchase_cards') {
      key = `buy:${action.shop_entry}`;
      argument = parentArguments.get(action.shop_entry);
    }
    const commandKey = finiteCommandKey(row.command);
    requireBinding(!byAction.has(key) && !commands.has(commandKey), 'ambiguous normalized action or native command');
    const command = Object.freeze({ ...row.command, args: Object.freeze({ ...row.command.args }) });
    if (action.selected) Object.freeze(action.selected);
    if (action.destination) Object.freeze(action.destination);
    Object.freeze(action);
    byAction.set(key, { action, command, argument });
    commands.add(commandKey);
    if (argument) rules.push(action);
    else if (rules.at(-1)?.kind === 'finite') rules.at(-1).legal.push(action);
    else rules.push({ kind: 'finite', legal: [action] });
  }

  if (type === 'event' || type === 'crystal' || type === 'shop' || type === 'rest') {
    const choices = lookup('choices');
    for (const choice of choices.values()) {
      if (choice.enabled === true && !seenChoices.has(choice.ref)) {
        gaps.push({ code: 'missing_enabled_cli_choice', ref: choice.ref });
      }
    }
    if (type === 'event' && publication.choices.some(choice => choice.page_key === trialConfirmation)) {
      const valid = choices.size === trialAnswers.length && byAction.size === trialAnswers.length &&
        publication.choices.every(choice => choice.event_id === 'EVENT.TRIAL' && choice.page_key === trialConfirmation &&
          choice.enabled === true && trialAnswers[choice.index] === choice.option_key && seenChoices.has(choice.ref));
      if (!valid) gaps.push({ code: 'incomplete_trial_abandon_confirmation' });
    }
  }
  if (type === 'card_reward' || type === 'bundle_select') {
    const candidates = lookup('candidates');
    let references = candidates.keys();
    if (type === 'card_reward') {
      const alternatives = lookup('alternatives');
      checkCardRewardPrompt(prompt, candidates, frame.can_skip);
      references = [...references, ...alternatives.keys()];
    }
    for (const ref of references) {
      if (!seenChoices.has(ref)) gaps.push({ code: 'unrouted_cli_choice_candidate', ref });
    }
  }
  if (type === 'rewards' || (type === 'treasure' && context.treasureStage === 'revealed')) {
    for (const entry of lookup('rewards').values()) {
      if (entry.enabled === true && !seenClaims.has(entry.ref)) gaps.push({ code: 'missing_take_reward_route', ref: entry.ref });
      if (type === 'treasure' && !seenDrops.has(entry.ref)) gaps.push({ code: 'missing_treasure_skip_route', ref: entry.ref });
    }
  }

  const scene = { type };
  if (parentArguments.size) {
    scene.entries = { state: 'known', value: Array.from(parentArguments.values(), argument => argument.entry) };
  }
  let pending;
  if (type === 'card_select') {
    const { min_select: minimum, max_select: maximum } = frame;
    requireBinding((minimum === undefined || minimum === prompt.min_select) &&
      (maximum === undefined || maximum === prompt.max_select), 'card selection bounds disagree with the displayed counts');
    pending = bindPending(prompt, lookup('cards'), cardRefScope, publication.combat_pile_inspection);
    rules.push({ kind: 'pending_cards' });
    scene.selection = pending.selection;
  }
  if (!rules.length && !gaps.length) gaps.push({ code: 'empty_active_cli_domain', phase });
  if (gaps.length) return incomplete();

  return {
    ...base, kind: 'active', actions: { kind: 'active', rules }, scene,
    selectionRows: pending?.candidateRows,
    route(action, expectedCliRevision) {
      if (expectedCliRevision !== revision) return null;
      if (pending) {
        const indices = pending.selectedIndices(action);
        if (indices !== null) return { cmd: 'action', action: 'select_cards', args: { indices } };
      }
      if (!byAction.size) return null;
      const entry = byAction.get(actionKey(action));
      if (entry?.argument) return routeDeckArgument(action, entry);
      return entry && isDeepStrictEqual(entry.action, action) ? entry.command : null;
    },
  };
}
