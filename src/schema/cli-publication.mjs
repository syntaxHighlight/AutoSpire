import { isDeepStrictEqual } from 'node:util';
import { isDarvTransformPrompt } from './cli-actions.mjs';
import { projectCliCardResult, projectCliCardTransform, projectCliDetachedCardFace, projectCliPublicFace } from './cli-observation.mjs';

export const cliObservationSchema = 'autospire-observation-v5';

const noDisclosures = Object.freeze({ disclosures: Object.freeze([]), disclosure_coverage: 'not_provided' });
const notProvided = Object.freeze({ state: 'not_provided' });
const disclosureCardFields = new Set([
  'kind', 'card_type', 'rarity', 'target_type', 'upgrade', 'cost_kind', 'cost', 'star_cost_kind', 'star_cost',
  'keywords', 'replay_count', 'name', 'description',
]);
const slipperyBridge = {
  event: 'EVENT.SLIPPERY_BRIDGE',
  // SlipperyBridge.HoldOn keeps the exact Overcome option key on all of
  // these pages. GetHoldOnSuffix switches to LOOP at seven.
  sourcePages: new Set([
    'SLIPPERY_BRIDGE.pages.INITIAL.description',
    ...[0, 1, 2, 3, 4, 5, 6, 'LOOP'].map(suffix => `SLIPPERY_BRIDGE.pages.HOLD_ON_${suffix}.description`),
  ]),
  option: 'SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME',
  completion: 'SLIPPERY_BRIDGE.pages.OVERCOME.description',
};
// The fixed original layout inventory lists Ancient, Combat and Custom
// overrides. A default-layout completion cannot belong to these events.
const nonDefaultCompletionEvents = new Set([
  'DARV', 'NEOW', 'NONUPEIPE', 'OROBAS', 'PAEL', 'TANX', 'TEZCATARA', 'VAKUU',
  'FAKE_MERCHANT', 'PUNCH_OFF', 'THE_ARCHITECT', 'THE_LANTERN_KEY',
]);
const eventPageKey = /^[A-Z][A-Z0-9_]*\.pages\.[A-Z0-9_]+\.description$/;
const eventOptionKey = /^[A-Z][A-Z0-9_]*\.pages\.[A-Z0-9_]+\.options\.[A-Z0-9_]+$/;
const trialVerdict = /^TRIAL\.pages\.(MERCHANT|NOBLE|NONDESCRIPT)\.options\.(GUILTY|INNOCENT)$/;
const lanternReturn = {
  event: 'EVENT.THE_LANTERN_KEY',
  initial: 'THE_LANTERN_KEY.pages.INITIAL.description',
  option: 'THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY',
  completion: 'THE_LANTERN_KEY.pages.DONE.options.RETURN_THE_KEY.description',
};
const treasury = {
  event: 'EVENT.SUNKEN_TREASURY',
  initial: 'SUNKEN_TREASURY.pages.INITIAL.description',
  outcomes: new Map([
    ['SUNKEN_TREASURY.pages.INITIAL.options.FIRST_CHEST', 'SUNKEN_TREASURY.pages.FIRST_CHEST.description'],
    ['SUNKEN_TREASURY.pages.INITIAL.options.SECOND_CHEST', 'SUNKEN_TREASURY.pages.SECOND_CHEST.description'],
  ]),
};
const wongo = {
  event: 'EVENT.WELCOME_TO_WONGOS',
  initial: 'WELCOME_TO_WONGOS.pages.INITIAL.description',
  option: 'WELCOME_TO_WONGOS.pages.INITIAL.options.LEAVE',
  completion: 'WELCOME_TO_WONGOS.pages.LEAVE.description',
};
const book = {
  event: 'EVENT.SELF_HELP_BOOK',
  initial: 'SELF_HELP_BOOK.pages.INITIAL.description',
  outcomes: new Map([
    ['SELF_HELP_BOOK.pages.INITIAL.options.READ_THE_BACK', ['SELF_HELP_BOOK.pages.READ_THE_BACK.description', 'Attack', 'ENCHANTMENT.SHARP']],
    ['SELF_HELP_BOOK.pages.INITIAL.options.READ_PASSAGE', ['SELF_HELP_BOOK.pages.READ_PASSAGE.description', 'Skill', 'ENCHANTMENT.NIMBLE']],
    ['SELF_HELP_BOOK.pages.INITIAL.options.READ_ENTIRE_BOOK', ['SELF_HELP_BOOK.pages.READ_ENTIRE_BOOK.description', 'Power', 'ENCHANTMENT.SWIFT']],
  ]),
};
const dummyEvent = 'EVENT.BATTLEWORN_DUMMY';
const dummyEncounter = level => `ENCOUNTER.BATTLEWORN_DUMMY_EVENT_V${level}_ENCOUNTER`;
const dummyEncounters = new Set([1, 2, 3].map(dummyEncounter));
const dummyUpgradeEncounter = dummyEncounter(2);
const dummyUpgradeScope = 'event_combat_upgrade_previews_v1';
const dummyCompletionScope = 'event_combat_completion_page_v1';
const combatPreviewScopes = new Set(['card_cmd_preview_single_combat_v1', 'card_cmd_preview_combat_v2']);
const dummyOutcomes = {
  victory: 'BATTLEWORN_DUMMY.pages.VICTORY.description',
  timeout: 'BATTLEWORN_DUMMY.pages.DEFEAT.description',
};
const dummyActions = {
  combat_play: new Set(['play_card', 'end_turn', 'use_potion']),
  reward_screen: new Set(['take_reward', 'leave_rewards']),
  card_select: new Set(['select_cards']),
  card_reward: new Set(['select_card_reward', 'select_reward_alternative']),
  bundle_select: new Set(['select_bundle']),
};
const darv = { event: 'EVENT.DARV', initial: 'DARV.pages.INITIAL.description', option: 'DARV.pages.INITIAL.options.ASTROLABE' };
const pandorasBox = { ...darv, option: 'DARV.pages.INITIAL.options.PANDORAS_BOX', relic: 'RELIC.PANDORAS_BOX' };
const isIndex = value => Number.isInteger(value) && value >= 0 && value <= 2147483647;
const hasFields = (value, ...fields) => value !== null && typeof value === 'object' && !Array.isArray(value) &&
  Object.keys(value).length === fields.length && fields.every(field => Object.hasOwn(value, field));
const hasVisibleText = value => typeof value === 'string' && value.trim().length > 0 &&
  !/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/.test(value);

function referenceParameter(parameter, role) {
  return hasFields(parameter, 'role', 'ref') && parameter.role === role &&
    typeof parameter.ref === 'string' && parameter.ref ? parameter.ref : null;
}

function onlyReference(parameters, role) {
  return Array.isArray(parameters) && parameters.length === 1 ? referenceParameter(parameters[0], role) : null;
}

function directSuccessor(before, after) {
  return typeof before?.revision === 'string' && before.revision.length > 0 &&
    typeof after?.revision === 'string' && after.revision.length > 0 && before.revision !== after.revision &&
    after.frame?.type === 'decision' && after.frame.recovered_from === undefined &&
    after.frame.autospire === after.publication && after.publication?.revision === after.revision &&
    after.frame === after.state && after.state.decision === after.phase;
}

function publishedEventOption(before, command) {
  const source = before?.publication?.event_page;
  if (before?.phase !== 'event_choice' || !source ||
      !hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' || command.action !== 'choose_option' ||
      !hasFields(command.args, 'option_index') || !isIndex(command.args.option_index)) return null;
  const options = before.publication.choices?.filter(row => row.index === command.args.option_index);
  const routes = before.publication.legal_actions?.filter(row => isDeepStrictEqual(row.command, command));
  const option = options?.[0];
  return options?.length === 1 && routes?.length === 1 && option.enabled === true &&
    typeof option.ref === 'string' && !!option.ref && option.event_id === source.event_id && option.page_key === source.page_key &&
    !before.publication.choices.some(row => row !== option && row.ref === option.ref) &&
    typeof option.option_key === 'string' && !!option.option_key && option.kind === option.option_key &&
    option.action === command.action && option.argument === 'option_index' &&
    onlyReference(routes[0].parameters, 'choice') === option.ref ? option : null;
}

function boundEventOption(before, command, definition) {
  const source = before?.publication?.event_page;
  return source?.event_id === definition.event &&
    (definition.sourcePages ? definition.sourcePages.has(source.page_key) : source.page_key === definition.initial) &&
    publishedEventOption(before, command)?.option_key === definition.option;
}

function singleCompletionPage(batch, ...extraFields) {
  const page = batch.pages?.[0];
  const fields = ['event_id', 'page_key', 'language', 'description'];
  if (!hasFields(batch, 'scope', 'pages', 'source', 'before_revision', 'after_revision', ...extraFields) ||
      !Array.isArray(batch.pages) || batch.pages.length !== 1 ||
      !(hasFields(page, ...fields, 'title') || hasFields(page, ...fields))) {
    throw new TypeError('Invalid sts2-cli event completion disclosure');
  }
  return page;
}

function submittedDummySelection(prompt, command) {
  if (command.action !== 'select_cards' || !hasFields(command.args, 'indices') ||
      typeof command.args.indices !== 'string') return false;
  if (prompt?.kind !== 'card_select' || !Array.isArray(prompt.candidates) ||
      !['ordered', 'unordered'].includes(prompt.selection_order) || prompt.allow_repeated !== false ||
      !isIndex(prompt.min_select) || !isIndex(prompt.max_select)) return false;
  const indices = command.args.indices === '' ? [] : command.args.indices.split(',').map(Number);
  return indices.join(',') === command.args.indices && new Set(indices).size === indices.length &&
    indices.length <= prompt.max_select && (indices.length >= prompt.min_select || !indices.length && prompt.cancelable === true) &&
    indices.every((index, i) => isIndex(index) && prompt.candidates[index]?.index === index &&
      (prompt.selection_order === 'ordered' || i === 0 || indices[i - 1] < index));
}

function dummyExecutionBoundary({ before, command, after } = {}) {
  const origin = before?.publication?.event_combat_origin;
  if (!hasFields(origin, 'event_id', 'encounter_id') || origin.event_id !== dummyEvent ||
      !dummyEncounters.has(origin.encounter_id) || before.recovered || before.frame?.recovered_from !== undefined ||
      !directSuccessor(before, after) || !hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' ||
      !dummyActions[before.phase]?.has(command.action)) return null;
  const routes = before.publication.legal_actions?.filter(row => isDeepStrictEqual(row.command, command));
  const selection = before.phase === 'card_select' && submittedDummySelection(before.publication.prompt, command);
  if (routes?.length !== 1 && !selection) return null;
  const from = before?.state?.context;
  const to = after?.state?.context;
  const earlier = currentMapNode(before?.publication);
  const later = currentMapNode(after?.publication);
  if (!isIndex(from?.floor) || from.floor !== to?.floor ||
      !isIndex(from.act) || from.act !== to.act || from.act_id !== to.act_id || from.ascension !== to.ascension ||
      !before.publication.character || before.publication.character !== after.publication.character ||
      !earlier || !later || earlier.ref !== later.ref ||
      earlier.row !== later.row || earlier.col !== later.col || before.publication.event_page !== undefined ||
      after.publication.event_page !== undefined ||
      after.publication.prompt !== undefined || !Number.isInteger(after.state.player?.hp) || after.state.player.hp <= 0) {
    return null;
  }
  return { origin, from, to, selection };
}

function matchesDummyReceipt(batch, { before, command, after }) {
  return batch.before_revision === before.revision && batch.after_revision === after.revision &&
    isDeepStrictEqual(batch.command, command);
}

function dummyCombatCompletion(batch, execution, boundary = dummyExecutionBoundary(execution)) {
  const page = singleCompletionPage(batch, 'command');
  const source = batch.source;
  if (!boundary || !matchesDummyReceipt(batch, execution) || !hasFields(source, 'event_id', 'encounter_id', 'result') ||
      boundary.origin.event_id !== source.event_id || boundary.origin.encounter_id !== source.encounter_id ||
      !Object.hasOwn(dummyOutcomes, source.result) || page.event_id !== dummyEvent ||
      page.page_key !== dummyOutcomes[source.result] || !['en', 'zh'].includes(page.language) || !Object.hasOwn(page, 'title')) {
    throw new TypeError('Battleworn Dummy completion does not match its native combat, overlay and direct successor');
  }
  const { before, after } = execution;
  const eligiblePhase = boundary.from.room_type === 'Monster'
    ? ['combat_play', 'card_select'].includes(before.phase)
    : boundary.from.room_type === 'Event' && source.result === 'victory' &&
      ['reward_screen', 'card_reward', 'card_select', 'bundle_select'].includes(before.phase);
  if (!eligiblePhase || after.phase !== 'map_select' || boundary.to.room_type !== 'Map' ||
      after.publication.event_combat_origin !== undefined) {
    throw new TypeError('Battleworn Dummy completion does not match its native combat, overlay and direct successor');
  }
  return completionNotice(page);
}

function dummyCombatUpgrades(batch, execution, boundary = dummyExecutionBoundary(execution)) {
  if (!hasFields(batch, 'scope', 'command', 'source', 'cards', 'before_revision', 'after_revision') ||
      !Array.isArray(batch.cards) || batch.cards.length < 1 || batch.cards.length > 2) {
    throw new TypeError('Invalid Battleworn Dummy upgrade preview batch');
  }
  if (!boundary || !matchesDummyReceipt(batch, execution) || boundary.origin.encounter_id !== dummyUpgradeEncounter ||
      !isDeepStrictEqual(boundary.origin, batch.source) || boundary.from.room_type !== 'Monster') {
    throw new TypeError('Battleworn Dummy upgrades do not match their original second-setting combat action');
  }
  const { before, command, after } = execution;
  const eligibleAction = before.phase === 'card_select' ? boundary.selection
    : before.phase === 'combat_play' && (command.action !== 'play_card' || boundCardPlay(execution));
  const linkedSuccessor = after.phase === 'map_select'
    ? boundary.to.room_type === 'Map' && after.publication.event_combat_origin === undefined
    : after.phase === 'reward_screen' && boundary.to.room_type === 'Event' && Array.isArray(after.publication.rewards) &&
      isDeepStrictEqual(after.publication.event_combat_origin, boundary.origin);
  if (!eligibleAction || !linkedSuccessor) {
    throw new TypeError('Battleworn Dummy upgrades do not match their direct map or parent reward successor');
  }
  // Native capture owns the preview order. The deck provides no animation
  // positions, and separate permanent instances can yield identical faces.
  return Array.from(batch.cards, row => {
    const card = requireDisclosureCard(row);
    if (!isIndex(card.upgrade) || card.upgrade === 0) {
      throw new TypeError('Invalid Battleworn Dummy upgraded card face');
    }
    return projectCliCardResult(card);
  });
}

function completionNotice(page) {
  const hasTitle = Object.hasOwn(page, 'title');
  if (typeof page.language !== 'string' || !hasVisibleText(page.description) || page.description === page.page_key ||
      hasTitle && (!hasVisibleText(page.title) || page.title === page.event_id.slice('EVENT.'.length) + '.title')) {
    throw new TypeError('Invalid sts2-cli event completion visible text');
  }
  const face = projectCliPublicFace(page.title, page.description);
  if (!face.value?.value.description.value?.length || hasTitle && !face.value?.value.title.value?.length) {
    throw new TypeError('Invalid sts2-cli event completion visible text');
  }
  const { event_id, page_key, language } = page;
  return { kind: 'notice', content: face.value, event_page: { event_id, page_key, language } };
}

function boundCompletionKeys(origin, page) {
  if (typeof page.event_id !== 'string' || !/^EVENT\.[A-Z][A-Z0-9_]*$/.test(page.event_id) ||
      typeof page.page_key !== 'string' || page.event_id !== origin.event_id || page.page_key === origin.page_key) return false;
  const entry = page.event_id.slice('EVENT.'.length);
  if (page.event_id === lanternReturn.event)
    return origin.page_key === lanternReturn.initial && origin.option_key === lanternReturn.option &&
      page.page_key === lanternReturn.completion;
  if (page.event_id === treasury.event)
    return origin.page_key === treasury.initial && page.page_key === treasury.outcomes.get(origin.option_key);
  if (nonDefaultCompletionEvents.has(entry) || page.event_id === dummyEvent) return false;
  if (entry === 'TRIAL')
    return origin.page_key === 'TRIAL.trialFormat' && page.page_key === 'TRIAL.trialResult' && trialVerdict.test(origin.option_key);
  if (entry === 'SLIPPERY_BRIDGE')
    return slipperyBridge.sourcePages.has(origin.page_key) && origin.option_key === slipperyBridge.option &&
      page.page_key === slipperyBridge.completion;
  const owns = (key, pattern) => typeof key === 'string' && key.startsWith(entry + '.pages.') && pattern.test(key);
  if (!owns(origin.page_key, eventPageKey) || !owns(page.page_key, eventPageKey)) return false;
  return origin.option_key === 'PROCEED'
    ? entry === 'RELIC_TRADER' && origin.page_key === 'RELIC_TRADER.pages.INITIAL.description' &&
      page.page_key === 'RELIC_TRADER.pages.DONE.description'
    : owns(origin.option_key, eventOptionKey);
}

function completionMapSuccessor(batch, before, after) {
  const from = before?.state?.context;
  const to = after?.state?.context;
  return !before?.recovered && before?.frame?.recovered_from === undefined && directSuccessor(before, after) &&
    batch.before_revision === before.revision && batch.after_revision === after.revision &&
    after.phase === 'map_select' && after.publication.event_page === undefined && after.publication.prompt === undefined &&
    from?.room_type === 'Event' && to?.room_type === 'Map' &&
    isIndex(from.floor) && from.floor === to.floor && isIndex(from.act) && from.act === to.act &&
    before.publication.character && before.publication.character === after.publication.character &&
    from.ascension === to.ascension;
}

function currentMapNode(publication) {
  if (!Array.isArray(publication?.map)) return null;
  const nodes = publication.map.filter(row => row?.current === true);
  if (nodes.length === 1 && typeof nodes[0].ref === 'string' && nodes[0].ref &&
      isIndex(nodes[0].row) && isIndex(nodes[0].col)) return nodes[0];
  return null;
}

function eventCompletion(batch, { before, command, after } = {}, ...extraFields) {
  const page = singleCompletionPage(batch, ...extraFields);
  const origin = batch.source;
  const source = before?.publication?.event_page;
  if (!source || before.publication.prompt !== undefined || !completionMapSuccessor(batch, before, after)) {
    throw new TypeError('Event completion disclosure is not bound to its direct map successor');
  }
  const option = publishedEventOption(before, command);
  if (!option || !hasFields(origin, 'event_id', 'page_key', 'option_key', 'option_ref', 'option_index') ||
      origin.event_id !== source.event_id || origin.page_key !== source.page_key ||
      origin.option_key !== option.option_key || origin.option_ref !== option.ref || origin.option_index !== option.index) {
    throw new TypeError('Event completion disclosure does not match the published source option');
  }
  const bodyOnly = page.event_id === lanternReturn.event;
  if (!boundCompletionKeys(origin, page) || !['en', 'zh'].includes(page.language) || page.language !== source.language ||
      (bodyOnly ? Object.hasOwn(page, 'title') : !Object.hasOwn(page, 'title') || page.title !== source.title)) {
    throw new TypeError('Event completion page disagrees with its native source event');
  }
  return completionNotice(page);
}

function wongoDowngradePage(batch, execution) {
  const notice = eventCompletion(batch, execution, 'card');
  const { before, after } = execution;
  const from = before.state.context;
  const to = after.state.context;
  const previousNode = currentMapNode(before.publication);
  const nextNode = currentMapNode(after.publication);
  const hp = after.state.player?.hp;
  if (batch.source.event_id !== wongo.event || batch.source.page_key !== wongo.initial ||
      batch.source.option_key !== wongo.option || notice.event_page.page_key !== wongo.completion ||
      from.act !== 2 || !hasVisibleText(from.act_id) || from.act_id !== to.act_id ||
      !isIndex(from.ascension) || !Number.isInteger(hp) || hp <= 0 ||
      !previousNode || !nextNode || previousNode.ref !== nextNode.ref || previousNode.row !== nextNode.row ||
      previousNode.col !== nextNode.col) {
    throw new TypeError('Wongo card preview does not match its exact Leave option and map settlement');
  }
  const card = requireDisclosureCard(batch.card);
  if (card.upgrade !== 0) throw new TypeError('Wongo card preview must show the downgraded card');
  return [projectCliCardResult(card), notice];
}

function bookSelectionCompletion(batch, { before, command, after } = {}) {
  const page = singleCompletionPage(batch);
  const claim = batch.source;
  const prompt = before?.publication?.prompt;
  const origin = prompt?.event_origin;
  const result = book.outcomes.get(origin?.option_key);
  const previousNode = currentMapNode(before?.publication);
  const nextNode = currentMapNode(after?.publication);
  if (before?.phase !== 'card_select' || before.publication.event_page !== undefined ||
      !completionMapSuccessor(batch, before, after) ||
      !previousNode || !nextNode || previousNode.ref !== nextNode.ref ||
      previousNode.row !== nextNode.row || previousNode.col !== nextNode.col ||
      !hasFields(origin, 'event_id', 'page_key', 'option_key', 'language', 'title') ||
      origin.event_id !== book.event || origin.page_key !== book.initial || !result ||
      !['en', 'zh'].includes(origin.language) || !hasVisibleText(origin.title) ||
      prompt.kind !== 'card_select' || prompt.source !== origin.option_key ||
      prompt.selection_order_schema !== 'autospire-selection-order-v3' || prompt.selection_ui !== 'grid' ||
      prompt.selection_order !== 'unordered' || prompt.allow_repeated !== false || prompt.cancelable !== false ||
      prompt.parameter_role !== 'selected' || prompt.min_select !== 1 || prompt.max_select !== 1 ||
      !Array.isArray(prompt.candidates) || prompt.candidates.length <= 1 ||
      !hasFields(claim, 'event_id', 'page_key', 'option_key', 'selected_ref') ||
      claim.event_id !== origin.event_id || claim.page_key !== origin.page_key || claim.option_key !== origin.option_key) {
    throw new TypeError('Self Help Book completion lacks its native selection origin or direct map successor');
  }
  if (!hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' || command.action !== 'select_cards' ||
      !hasFields(command.args, 'indices') || typeof command.args.indices !== 'string') {
    throw new TypeError('Self Help Book completion requires the submitted single-card selection');
  }
  const index = Number(command.args.indices);
  const candidate = prompt.candidates[index];
  if (!isIndex(index) || String(index) !== command.args.indices || candidate?.index !== index ||
      typeof candidate.ref !== 'string' || !candidate.ref || claim.selected_ref !== candidate.ref ||
      prompt.candidates.some(row => row !== candidate && row.ref === candidate.ref)) {
    throw new TypeError('Self Help Book completion does not identify the submitted card');
  }
  const [completedPage, cardType, enchantment] = result;
  const owns = row => row.zone === 'deck' && row.ref === candidate.ref;
  const previous = before.publication.cards?.filter(owns);
  const current = after.publication.cards?.filter(owns);
  if (previous?.length !== 1 || current?.length !== 1 || previous[0].card_type !== cardType || previous[0].enchantment !== null ||
      typeof previous[0].kind !== 'string' || !previous[0].kind.startsWith('CARD.') || !isIndex(previous[0].upgrade) ||
      previous[0].kind !== current[0].kind || previous[0].upgrade !== current[0].upgrade || current[0].card_type !== cardType ||
      current[0].enchantment?.kind !== enchantment || current[0].enchantment?.amount !== 2) {
    throw new TypeError('Self Help Book completion disagrees with the actual deck enchantment');
  }
  if (page.event_id !== book.event || page.page_key !== completedPage || page.language !== origin.language || page.title !== origin.title)
    throw new TypeError('Self Help Book completion disagrees with the native finished page');
  return completionNotice(page);
}

function cardPlayRoute(route, args) {
  const targeted = hasFields(args, 'card_index', 'target_index') && isIndex(args.target_index);
  if ((!targeted && !hasFields(args, 'card_index')) || !isIndex(args.card_index)) return null;
  const { parameters } = route ?? {};
  if (!Array.isArray(parameters) || parameters.length !== (targeted ? 2 : 1)) return null;
  const [source, target] = parameters;
  return referenceParameter(source, 'source') && (!targeted || referenceParameter(target, 'target')) ? parameters : null;
}

function boundCardPlay({ before, command, after } = {}) {
  if (before?.phase !== 'combat_play' || !directSuccessor(before, after) ||
      !hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' || command.action !== 'play_card') {
    return false;
  }
  const { legal_actions, cards, enemies } = before.publication ?? {};
  const routes = legal_actions?.filter(row => isDeepStrictEqual(row?.command, command));
  const refs = routes?.length === 1 ? cardPlayRoute(routes[0], command.args) : null;
  if (!refs) return false;
  const [source, target] = refs;
  return cards?.some(card => card?.ref === source.ref && card.zone === 'hand' && card.index === command.args.card_index &&
    card.can_play !== false) && (!target || enemies?.some(enemy => enemy?.ref === target.ref && enemy.index === command.args.target_index));
}

function merchantPurchaseFailure(batch, { before, command, after } = {}) {
  if (!hasFields(batch, 'scope', 'shop_entry', 'status') || typeof batch.shop_entry !== 'string' || !batch.shop_entry ||
      !['FailureForbidden', 'FailureSpace'].includes(batch.status) ||
      before?.phase !== 'shop' || !directSuccessor(before, after) || after.phase !== 'shop' ||
      !hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' || command.action !== 'buy_potion' ||
      !hasFields(command.args, 'potion_index') || !isIndex(command.args.potion_index)) {
    throw new TypeError('Invalid CLI merchant purchase failure or direct shop successor');
  }
  const { shop_entry } = batch;
  const sameSlot = row => row.action === 'buy_potion' && row.argument === 'potion_index' &&
    row.offer_kind === 'potion' && row.index === command.args.potion_index;
  const offered = before.publication.choices?.filter(sameSlot);
  const remaining = after.publication.choices?.filter(sameSlot);
  const routes = before.publication.legal_actions?.filter(row => isDeepStrictEqual(row.command, command));
  if (offered?.length !== 1 || offered[0].ref !== shop_entry || offered[0].enabled !== true ||
      typeof offered[0].definition_id !== 'string' || !offered[0].definition_id ||
      remaining?.length !== 1 || remaining[0].ref !== shop_entry || remaining[0].definition_id !== offered[0].definition_id ||
      routes?.length !== 1 || onlyReference(routes[0].parameters, 'shop_entry') !== shop_entry) {
    throw new TypeError('Merchant decline does not match the published purchase and potion still on its shelf');
  }
  return { kind: 'merchant_purchase_failure', shop_entry, status: batch.status };
}

const earring = 'RELIC.WHISPERING_EARRING';

function whisperingEarring(batch, { before, command, after } = {}) {
  if (!hasFields(batch, 'scope', 'source', 'speaker', 'loc_table', 'loc_key', 'language', 'text') ||
      batch.source !== earring || batch.speaker !== 'player' || batch.loc_table !== 'relics' ||
      !['WHISPERING_EARRING.approval', 'WHISPERING_EARRING.warning'].includes(batch.loc_key) ||
      !['en', 'zh'].includes(batch.language) || !hasVisibleText(batch.text) || batch.text === batch.loc_key) {
    throw new TypeError('Invalid Whispering Earring dialogue');
  }
  if (before?.phase !== 'map_select' || !directSuccessor(before, after) || after.phase !== 'combat_play' ||
      !hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' || command.action !== 'select_map_node' ||
      !hasFields(command.args, 'col', 'row') || !isIndex(command.args.col) || !isIndex(command.args.row) ||
      !before.publication.relics?.some(row => row.kind === earring) ||
      !after.publication.relics?.some(row => row.kind === earring) ||
      !before.publication.character || before.publication.character !== after.publication.character ||
      after.state.context?.room_type !== 'Monster' || after.state.round !== 1 || after.publication.player_turn !== 1 ||
      !Number.isInteger(after.state.player?.hp) || after.state.player.hp <= 0) {
    throw new TypeError('Whispering Earring dialogue lacks its direct first-turn combat entry');
  }
  const routes = before.publication.legal_actions.filter(row => isDeepStrictEqual(row.command, command));
  const route = routes[0];
  const ref = onlyReference(route?.parameters, 'map_node');
  const atDestination = node => node.ref === ref && node.kind === 'Monster' &&
    node.row === command.args.row && node.col === command.args.col;
  if (routes.length !== 1 || !ref ||
      !before.publication.map?.some(atDestination) || !after.publication.map?.some(node => node.current === true && atDestination(node))) {
    throw new TypeError('Whispering Earring dialogue disagrees with the submitted map destination');
  }
  const content = projectCliPublicFace(undefined, batch.text).value;
  if (!content?.value.description.value?.length) throw new TypeError('Invalid Whispering Earring visible text');
  const { source, speaker, loc_table, loc_key, language } = batch;
  return { kind: 'dialogue', source, speaker, loc_table, loc_key, language, content };
}

function requireDisclosureCard(card) {
  const fields = card && typeof card === 'object' ? Object.keys(card) : [];
  if (fields.length !== disclosureCardFields.size || fields.some(field => !disclosureCardFields.has(field))) {
    throw new TypeError('Invalid sts2-cli disclosed card face');
  }
  return card;
}

function pandorasBoxCard(raw) {
  if (!raw || !Object.hasOwn(raw, 'enchantment'))
    return projectCliDetachedCardFace(requireDisclosureCard(raw), null);
  const { enchantment, ...card } = raw;
  if (!hasFields(enchantment, 'kind', 'amount', 'status', 'description_key', 'name') ||
      typeof enchantment.kind !== 'string' || !/^ENCHANTMENT\.[A-Z0-9_]+$/.test(enchantment.kind) ||
      !(enchantment.amount === null || Number.isInteger(enchantment.amount)) ||
      !hasVisibleText(enchantment.status) || !hasVisibleText(enchantment.description_key) ||
      (enchantment.name !== null && (!hasVisibleText(enchantment.name) || enchantment.name.includes('{')))) {
    throw new TypeError('Invalid Pandora’s Box public card enchantment');
  }
  return projectCliDetachedCardFace(requireDisclosureCard(card), enchantment);
}

function pandorasBoxCardWithViews(raw) {
  const { upgrade_preview, unupgraded_preview, ...current } = raw ?? {};
  const card = pandorasBoxCard(current);
  const comparisons = [];
  const level = card.upgrade.value;
  for (const [variant, published, expectedLevel] of [
    ['base', unupgraded_preview, 0], ['upgrade', upgrade_preview, level + 1],
  ]) {
    if (published === undefined) continue;
    const face = pandorasBoxCard(published);
    if (face.definition.value !== card.definition.value || face.upgrade.value !== expectedLevel || expectedLevel === level)
      throw new TypeError('Pandora’s Box comparison view disagrees with its actual result card');
    comparisons.push({ variant, certainty: 'exact_preview', card: face, tips: notProvided });
  }
  const views = comparisons.length ? { state: 'known', value: comparisons } : notProvided;
  return { ...card, views };
}

function pandorasBoxCards(batch, { before, command, after } = {}) {
  if (!hasFields(batch, 'scope', 'command', 'source', 'cards', 'before_revision', 'after_revision') ||
      !hasFields(batch.source, 'event_id', 'option_key', 'relic_id') ||
      batch.source.event_id !== pandorasBox.event || batch.source.option_key !== pandorasBox.option ||
      batch.source.relic_id !== pandorasBox.relic || !Array.isArray(batch.cards) || batch.cards.length === 0) {
    throw new TypeError('Invalid Pandora’s Box result page');
  }
  const priorRelics = before?.publication?.relics;
  const acquiredRelics = after?.publication?.relics;
  const ownsBox = row => row?.kind === pandorasBox.relic;
  const previousNode = currentMapNode(before?.publication);
  const nextNode = currentMapNode(after?.publication);
  if (!boundEventOption(before, command, pandorasBox) || !isDeepStrictEqual(batch.command, command) ||
      !completionMapSuccessor(batch, before, after) || before.publication.prompt !== undefined ||
      ![2, 3].includes(before.state.context.act) || before.state.context.act_id !== after.state.context.act_id ||
      !['en', 'zh'].includes(before.publication.event_page.language) ||
      !previousNode || !nextNode || previousNode.ref !== nextNode.ref || previousNode.row !== nextNode.row ||
      previousNode.col !== nextNode.col ||
      !Array.isArray(priorRelics) || priorRelics.some(ownsBox) || !Array.isArray(acquiredRelics) || !acquiredRelics.some(ownsBox)) {
    throw new TypeError('Pandora’s Box result page does not match its direct Darv option, acquisition and successor');
  }
  const cards = Array.from(batch.cards, pandorasBoxCardWithViews);
  return { kind: 'card_result_batch', source: pandorasBox.relic, cards };
}

function astrolabeOriginalRefs(before, command, deck) {
  const prompt = before?.publication?.prompt;
  if (boundEventOption(before, command, darv)) {
    // FromDeckForTransformation enumerates the permanent deck in order. A
    // deck card is transformable exactly when it lacks the Eternal keyword.
    if (deck.some(row => typeof row.card_type !== 'string' || !Array.isArray(row.keywords))) {
      throw new TypeError('Astrolabe automatic transform requires the published deck types and keywords');
    }
    const refs = deck.filter(row => row.card_type !== 'Quest' && !row.keywords.includes('Eternal')).map(row => row.ref);
    if (!refs.length || refs.length > 3) throw new TypeError('Astrolabe option cannot automatically transform this deck');
    return refs;
  }
  if (before?.phase !== 'card_select' || !isDarvTransformPrompt(prompt) ||
      !hasFields(command, 'cmd', 'action', 'args') || command.cmd !== 'action' || command.action !== 'select_cards' ||
      !hasFields(command.args, 'indices') || typeof command.args.indices !== 'string') {
    throw new TypeError('Astrolabe disclosure is not bound to a direct Darv transform selection');
  }
  const indices = command.args.indices.split(',').map(Number);
  if (indices.length !== 3 || !indices.every(isIndex) || indices.join(',') !== command.args.indices ||
      new Set(indices).size !== indices.length) throw new TypeError('Invalid Astrolabe selection indices');
  return indices.map(index => {
    const candidate = prompt.candidates[index];
    if (candidate?.index !== index) throw new TypeError('Invalid Astrolabe candidate index');
    return candidate.ref;
  });
}

function matchesDisclosedDeckCard(row, card) {
  return row && row.kind === card.kind && row.card_type === card.card_type && row.upgrade === card.upgrade;
}

function astrolabeTransforms(batch, { before, command, after } = {}) {
  if (!hasFields(batch, 'scope', 'pairs') || !Array.isArray(batch.pairs) || !batch.pairs.length || batch.pairs.length > 3 ||
      !Array.isArray(before?.publication?.cards) || !directSuccessor(before, after) ||
      after.phase !== 'map_select' || !Array.isArray(after.publication.cards)) {
    throw new TypeError('Astrolabe disclosure lacks its deck or direct map successor');
  }
  const deck = before.publication.cards.filter(row => row.zone === 'deck');
  const selected = astrolabeOriginalRefs(before, command, deck);
  if (batch.pairs.length !== selected.length) throw new TypeError('Astrolabe disclosure differs from the number of selected cards');
  const priorDeck = new Map(deck.map(row => [row.ref, row]));
  const successorRefs = new Set();
  const additions = [];
  for (const row of after.publication.cards) {
    if (row.zone !== 'deck') continue;
    if (typeof row.ref !== 'string' || !row.ref || successorRefs.has(row.ref)) throw new TypeError('Invalid successor deck');
    successorRefs.add(row.ref);
    if (!priorDeck.has(row.ref)) additions.push(row);
  }
  const used = new Set();
  let nextAddition = 0;
  return batch.pairs.map((pair, i) => {
    if (!hasFields(pair, 'original_ref', 'original', 'replacement') || typeof pair.original_ref !== 'string' ||
        !pair.original_ref || used.has(pair.original_ref) || selected[i] !== pair.original_ref) {
      throw new TypeError('Astrolabe disclosure differs from the submitted selection order');
    }
    const original = requireDisclosureCard(pair.original);
    const replacement = requireDisclosureCard(pair.replacement);
    const prior = priorDeck.get(pair.original_ref);
    if (!matchesDisclosedDeckCard(prior, original) || original.card_type === 'Quest' || !Array.isArray(original.keywords) ||
        original.keywords.includes('Eternal') || successorRefs.has(pair.original_ref)) {
      throw new TypeError('Astrolabe disclosure does not match the selected deck card');
    }
    while (nextAddition < additions.length && !matchesDisclosedDeckCard(additions[nextAddition], replacement)) nextAddition++;
    if (nextAddition === additions.length) throw new TypeError('Astrolabe replacements disagree with successor deck order');
    nextAddition++;
    used.add(pair.original_ref);
    return projectCliCardTransform(pair.original_ref, original, replacement);
  });
}

function combatCardPreviews(batch, execution) {
  const { before, command, after } = execution ?? {};
  if (!hasFields(batch, 'scope', 'before_revision', 'after_revision', 'args', 'reveals') ||
      !Array.isArray(batch.reveals) || batch.reveals.length === 0 || batch.reveals.length > 51) {
    throw new TypeError('Invalid ordered combat card preview batch');
  }
  if (!boundCardPlay(execution) || before.recovered || before.frame?.recovered_from !== undefined ||
      batch.before_revision !== before.revision || batch.after_revision !== after.revision ||
      !isDeepStrictEqual(batch.args, command.args)) {
    throw new TypeError('Combat card preview batch does not match the executed card route and revisions');
  }
  const from = before.state?.context;
  const to = after.state.context;
  if (!before.publication.character || before.publication.character !== after.publication.character ||
      !isIndex(from?.act) || !isIndex(from.floor) || !isIndex(from.ascension) ||
      from.act !== to?.act || from.act_id !== to.act_id || from.floor !== to.floor || from.ascension !== to.ascension) {
    throw new TypeError('Combat card preview batch crosses a run context');
  }
  let hasPileAdd = false;
  const sources = new Array(batch.reveals.length);
  const disclosures = Array.from(batch.reveals, (row, index) => {
    if (!hasFields(row, 'source', 'card') || (row.source !== 'preview' && row.source !== 'pile_add')) {
      throw new TypeError('Invalid combat card preview source');
    }
    if (row.source === 'pile_add') hasPileAdd = true;
    sources[index] = row.source;
    return projectCliCardResult(requireDisclosureCard(row.card));
  });
  if (!hasPileAdd) throw new TypeError('Ordered combat card preview lacks a pile-add display');
  return { disclosures, sources };
}

function singleCombatCardPreviews(batch, execution) {
  if (!hasFields(batch, 'scope', 'cards') || !Array.isArray(batch.cards) || !batch.cards.length || batch.cards.length > 51) {
    throw new TypeError('Invalid sts2-cli disclosure batch');
  }
  if (!boundCardPlay(execution)) throw new TypeError('Card preview disclosure is not bound to a published combat play_card and its direct successor');
  return Array.from(batch.cards, card => projectCliCardResult(requireDisclosureCard(card)));
}

function decodeDisclosures(batch, execution, owner) {
  if (batch === undefined) return noDisclosures;
  let disclosures;
  let sources;
  switch (batch?.scope) {
    case 'card_cmd_transform_astrolabe_v1': disclosures = astrolabeTransforms(batch, execution); break;
    case 'pandoras_box_cards_view_v1':
      if (owner?.completed === false) throw new TypeError('Pandora’s Box result page requires a completed step');
      disclosures = [pandorasBoxCards(batch, execution)];
      break;
    case 'merchant_purchase_failure_v1': disclosures = [merchantPurchaseFailure(batch, execution)]; break;
    case 'event_completion_page_v2':
      if (owner?.completed === false) throw new TypeError('Event completion disclosure requires a completed step');
      disclosures = [eventCompletion(batch, execution)];
      break;
    case 'wongo_downgrade_page_v1':
      if (owner?.completed === false) throw new TypeError('Wongo card preview requires a completed step');
      disclosures = wongoDowngradePage(batch, execution);
      break;
    case 'self_help_book_selection_completion_v1':
      if (owner?.completed === false) throw new TypeError('Self Help Book completion requires a completed selection');
      disclosures = [bookSelectionCompletion(batch, execution)];
      break;
    case dummyCompletionScope:
      if (owner?.completed === false) throw new TypeError('Battleworn Dummy completion requires a completed step');
      disclosures = [dummyCombatCompletion(batch, execution)];
      break;
    case dummyUpgradeScope:
      if (owner?.completed === false) throw new TypeError('Battleworn Dummy upgrades require a completed step');
      disclosures = dummyCombatUpgrades(batch, execution);
      break;
    case 'card_preview_and_event_combat_completion_v1': {
      const [cards, result] = Array.isArray(batch.batches) ? batch.batches : [];
      if (!hasFields(batch, 'scope', 'batches') || !Array.isArray(batch.batches) || batch.batches.length !== 2 ||
          result?.scope !== dummyCompletionScope || owner?.completed === false || !combatPreviewScopes.has(cards?.scope)) {
        throw new TypeError('Invalid combined Battleworn Dummy and card preview disclosure');
      }
      if (cards.scope === 'card_cmd_preview_combat_v2') ({ disclosures, sources } = combatCardPreviews(cards, execution));
      else disclosures = singleCombatCardPreviews(cards, execution);
      disclosures.push(dummyCombatCompletion(result, execution));
      break;
    }
    case 'event_combat_disclosures_v2': {
      if (!hasFields(batch, 'scope', 'batches') || !Array.isArray(batch.batches) ||
          batch.batches.length < 2 || batch.batches.length > 3 || owner?.completed === false) {
        throw new TypeError('Invalid combined Battleworn Dummy upgrade disclosures');
      }
      const [first, second, third] = batch.batches;
      const cards = combatPreviewScopes.has(first?.scope) ? first : undefined;
      const upgrade = cards ? second : first;
      const hasResult = !cards || batch.batches.length === 3;
      const result = cards ? third : second;
      if (upgrade?.scope !== dummyUpgradeScope || !cards && batch.batches.length !== 2 ||
          hasResult && (result?.scope !== dummyCompletionScope || result.source?.result !== 'victory')) {
        throw new TypeError('Invalid combined Battleworn Dummy upgrade disclosures');
      }
      if (cards?.scope === 'card_cmd_preview_combat_v2') ({ disclosures, sources } = combatCardPreviews(cards, execution));
      else disclosures = cards ? singleCombatCardPreviews(cards, execution) : [];
      const boundary = dummyExecutionBoundary(execution);
      disclosures.push(...dummyCombatUpgrades(upgrade, execution, boundary));
      if (hasResult) disclosures.push(dummyCombatCompletion(result, execution, boundary));
      break;
    }
    case 'whispering_earring_talk_v1':
      if (owner?.completed === false) throw new TypeError('Whispering Earring dialogue requires completed travel');
      disclosures = [whisperingEarring(batch, execution)];
      break;
    case 'card_cmd_preview_combat_v2':
      ({ disclosures, sources } = combatCardPreviews(batch, execution));
      break;
    case 'card_cmd_preview_single_combat_v1': disclosures = singleCombatCardPreviews(batch, execution); break;
    default: throw new TypeError('Invalid sts2-cli disclosure batch');
  }
  if (owner?.disclosures !== batch) throw new TypeError('CLI disclosure batch is not attached to the direct execution response');
  // CPU-only origin of card reveals, in their producer order.
  return { disclosures, disclosure_coverage: 'partial', ...(sources && { evidence: { disclosure_sources: sources } }) };
}

/** Direct actions own their disclosures on the response; automatic actions own them on the step. */
export function readCliDisclosures(batch, execution) {
  return decodeDisclosures(batch, execution, execution?.after?.frame);
}

const boulderBatchIssue = Object.freeze(['rolling_boulder_multi_target_batch_v1']);
const unknownProgress = Object.freeze({ state: 'unknown' });
const zeroActs = Object.freeze([0, 0, 0]);
const zeroProgress = Object.freeze({ state: 'known', value: Object.freeze({ floors_by_act: zeroActs, bosses_by_act: zeroActs }) });

// The wire uses integer zero for a measured empty step. An archive expands it
// into two zero vectors. Positive milestones have the same owner in both forms.
export function validateCliMilestones(value, beforeAct, isTravel, beforeRoom, afterAct) {
  if (!isIndex(beforeAct) || beforeAct < 1 || beforeAct > 3) throw new TypeError('Invalid native progress act');
  const counted = rows => Array.isArray(rows) && rows.length === 3 &&
    [0, 1, 2].every(index => rows[index] === 0 || rows[index] === 1 && index === beforeAct - 1);
  if (!hasFields(value, 'floors_by_act', 'bosses_by_act') || !counted(value.floors_by_act) || !counted(value.bosses_by_act)) {
    throw new TypeError('Invalid native execution progress');
  }
  const floor = value.floors_by_act[beforeAct - 1];
  const boss = value.bosses_by_act[beforeAct - 1];
  if ((floor && (!isTravel || beforeAct !== afterAct)) ||
      (boss && beforeRoom !== 'Boss' && !floor)) throw new TypeError('Native milestone disagrees with its execution');
  return Boolean(floor || boss);
}

// Native milestones are execution facts. A missing measurement cannot establish zero.
export function readCliProgress(value, command, beforeAct, beforeRoom, afterAct) {
  if (value === undefined) return unknownProgress;
  if (value === 0) {
    if (!isIndex(beforeAct) || beforeAct < 1 || beforeAct > 3) throw new TypeError('Invalid native progress act');
    return zeroProgress;
  }
  if (!validateCliMilestones(value, beforeAct, command.action === 'select_map_node', beforeRoom, afterAct)) {
    throw new TypeError('Invalid empty native execution progress');
  }
  return { state: 'known', value: { floors_by_act: [...value.floors_by_act], bosses_by_act: [...value.bosses_by_act] } };
}

// Borrow the frame and its extension. Model inputs are built from reviewed
// public fields in a separate projection.
export function readCliDecision(frame) {
  const publication = frame?.autospire;
  if (frame?.type !== 'decision' || publication?.schema !== cliObservationSchema
      || publication.action_ir_schema !== 'autospire-action-ir-v2') {
    throw new TypeError('Expected an sts2-cli v5 decision with action IR v2');
  }
  if (typeof frame.decision !== 'string' || !frame.decision
      || !publication.revision || typeof publication.revision !== 'string'
      || !Array.isArray(publication.legal_actions)) {
    throw new TypeError('Malformed sts2-cli decision state, revision or legal_actions');
  }
  if (Object.hasOwn(publication, 'disclosures')) {
    throw new TypeError('CLI disclosures belong to an execution response, outside the decision publication');
  }
  if (Object.hasOwn(publication, 'execution_progress')) {
    throw new TypeError('CLI progress belongs to the execution, outside the decision publication');
  }
  const issues = publication.collection_issues;
  if (Object.hasOwn(frame, 'collection_issues') ||
      issues !== undefined && (!Array.isArray(issues) || issues.length !== 1 || issues[0] !== boulderBatchIssue[0])) {
    throw new TypeError('Invalid CLI collection issues');
  }
  const cardRefScope = publication.card_ref_scope;
  if (Object.hasOwn(frame, 'card_ref_scope') ||
      Object.hasOwn(publication, 'card_ref_scope') &&
        (cardRefScope !== 'combat_decision_v1' || !Array.isArray(publication.enemies))) {
    throw new TypeError('Invalid CLI combat card reference scope');
  }
  const inventorySource = publication.inventory_values_source;
  if (Object.hasOwn(frame, 'inventory_values_source') ||
      Object.hasOwn(publication, 'inventory_values_source') &&
        (inventorySource !== 'native_inventory_tooltip_v1' || !Array.isArray(publication.relics) ||
          !Array.isArray(publication.potions))) {
    throw new TypeError('Invalid CLI held inventory values source');
  }
  const powerSource = publication.power_values_source;
  if (Object.hasOwn(frame, 'power_values_source') ||
      Object.hasOwn(publication, 'power_values_source') &&
        (powerSource !== 'native_power_tooltip_v2' || !Array.isArray(publication.effects))) {
    throw new TypeError('Invalid CLI power values source');
  }
  const decision = { frame, publication, state: frame, phase: frame.decision, revision: publication.revision };
  if (issues !== undefined && frame.recovered_from === undefined) decision.collection_issues = boulderBatchIssue;
  if (cardRefScope !== undefined && frame.recovered_from === undefined) decision.card_ref_scope = cardRefScope;
  if (inventorySource !== undefined && frame.recovered_from === undefined) decision.inventory_values_source = inventorySource;
  if (powerSource !== undefined && frame.recovered_from === undefined) decision.power_values_source = powerSource;
  return decision;
}

export function isCliSuccessor(before, after) {
  return directSuccessor(before, after) && before.publication.character === after.publication.character &&
    before.state.context?.ascension === after.state.context?.ascension;
}

export function readCliExecutionEvidence(before, command, after, owner = after.frame) {
  const context = before.state.context;
  const disclosures = decodeDisclosures(owner.disclosures, { before, command, after }, owner);
  const progress = readCliProgress(owner.execution_progress, command, context?.act, context?.room_type, after.state.context?.act);
  return { progress, ...disclosures };
}

// Advance only collapses these three producer branches. An ordinary legal move
// might be the policy's decision even when the value of the chosen action is known.
function forcedCommand(before, command) {
  const { phase, publication } = before;
  if (publication.legal_actions.length !== 1 || !hasFields(command, 'cmd', 'action', 'args') ||
      command.cmd !== 'action') return false;
  const row = publication.legal_actions[0];
  if (!hasFields(row, 'command', 'parameters') || !Array.isArray(row.parameters) ||
      !isDeepStrictEqual(row.command, command)) return false;
  const args = command.args;
  if (phase === 'map_select' && command.action === 'select_map_node') {
    return hasFields(args, 'col', 'row') && isIndex(args.col) && isIndex(args.row) &&
      onlyReference(row.parameters, 'map_node') !== null;
  }
  if (phase === 'reward_screen' && command.action === 'leave_rewards') {
    return hasFields(args) && row.parameters.length === 0 &&
      Array.isArray(publication.rewards) && publication.rewards.length === 0;
  }
  if (phase !== 'event_choice' || command.action !== 'choose_option'
      || !hasFields(args, 'option_index') || !isIndex(args.option_index)) return false;
  const enabled = publication.choices?.filter(item => item.enabled === true);
  const option = enabled?.[0];
  return enabled?.length === 1 && option.kind === 'PROCEED' && option.action === command.action
    && option.argument === 'option_index' && option.index === args.option_index && typeof option.ref === 'string'
    && onlyReference(row.parameters, 'choice') === option.ref;
}

export function hasCliAutomaticCommand(decision) {
  return forcedCommand(decision, decision.publication.legal_actions[0]?.command);
}

// Compare the published decision, excluding the frame's execution metadata
// and the extension's revision. Revisions inside public data are significant.
function samePublication(left, right, section) {
  if (left === right) return true;
  if (left === null || right === null || typeof left !== 'object' || typeof right !== 'object') return false;
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right) && left.length === right.length &&
      left.every((item, index) => samePublication(item, right[index]));
  }
  const excluded = excludedPublicationFields[section];
  const leftKeys = Object.keys(left);
  const rightKeys = Object.keys(right);
  if (!excluded && leftKeys.length !== rightKeys.length) return false;
  let count = 0;
  for (const key of leftKeys) {
    if (excluded?.has(key)) continue;
    count++;
    if (!Object.hasOwn(right, key) || !samePublication(left[key], right[key],
      section === 'frame' && key === 'autospire' ? 'extension' : undefined)) return false;
  }
  return excluded === undefined || count === rightKeys.filter(key => !excluded.has(key)).length;
}

const excludedPublicationFields = {
  frame: new Set(['run_start', 'disclosures', 'execution_progress']),
  extension: new Set(['revision']),
};

function validStop(stop, transitions, final, unchanged) {
  const last = transitions.at(-1);
  if (last?.completed === false) return stop === 'pending';
  if (final.phase === 'game_over') return stop === 'terminal';
  if (unchanged) return stop === 'no_progress';
  const legal = final.publication.legal_actions;
  switch (stop) {
    case 'pending': return true;
    case 'empty': return legal.length === 0;
    case 'external': return legal.length > 0 && !forcedCommand(final, legal[0]?.command);
    case 'budget': return !!last && forcedCommand(final, legal[0]?.command);
    default: return false;
  }
}

// Each v2 step publishes only its after decision; the existing local snapshot
// is the before decision. A zero-step response reuses start as its final state.
export function readCliAdvance(start, frame, request) {
  const interrupted = frame?.stop === 'interrupted';
  if (frame?.type !== 'advance_result' || frame.version !== 2 || frame.start_revision !== start.revision ||
      !Array.isArray(frame.steps) || frame.steps.length > 32 || typeof frame.stop !== 'string' ||
      Object.keys(frame).length !== 5 + Number(interrupted) ||
      Object.hasOwn(frame, 'failure') !== interrupted ||
      (interrupted && (frame.failure?.type !== 'error' || frame.failure.error_kind !== 'fault' ||
        typeof frame.failure.message !== 'string' || !frame.failure.message))) {
    throw new TypeError('Invalid sts2-cli advance receipt');
  }
  // An archived envelope can be inspected on its own. When the submitted
  // command is available, also bind the length and stop to its actual budget.
  if (request !== undefined && (request?.cmd !== 'advance' || request.revision !== start.revision ||
      !Number.isInteger(request.max_steps) || request.max_steps < 1 || request.max_steps > 32 ||
      frame.steps.length > request.max_steps || (frame.stop === 'budget' && frame.steps.length !== request.max_steps))) {
    throw new TypeError('CLI advance receipt does not match the submitted request');
  }
  let previous = start;
  const revisions = new Set([start.revision]);
  const transitions = [];
  let unchanged = false;
  for (const step of frame.steps) {
    if (transitions.at(-1)?.completed === false) throw new TypeError('CLI advance continued past a pending operation');
    if (unchanged) throw new TypeError('CLI advance continued past an unchanged publication');
    if (typeof step?.completed !== 'boolean' ||
        Object.keys(step).length !== 3 + Number(Object.hasOwn(step, 'disclosures')) + Number(Object.hasOwn(step, 'execution_progress')) ||
        !forcedCommand(previous, step.command)) {
      throw new TypeError('Invalid or disconnected CLI advance step');
    }
    const after = readCliDecision(step.after);
    if (Object.hasOwn(step.after, 'disclosures')) throw new TypeError('CLI advance disclosures must be on their step');
    if (Object.hasOwn(step.after, 'execution_progress')) throw new TypeError('CLI advance progress must be on its step');
    if (revisions.has(after.revision)) throw new TypeError('Repeated CLI advance revision');
    if (!isCliSuccessor(previous, after)) {
      throw new TypeError('CLI advance step has no direct successor in this run');
    }
    unchanged = step.completed && after.phase !== 'game_over' && previous.phase === after.phase &&
      samePublication(previous.frame, after.frame, 'frame');
    // A positive collector finding applies to the rest of this run even if a
    // later capture lacks the optional marker. It stays outside public facts.
    if (previous.collection_issues) after.collection_issues ??= previous.collection_issues;
    const execution = readCliExecutionEvidence(previous, step.command, after, step);
    transitions.push({ before: previous, after, command: step.command, completed: step.completed,
      ...(after.collection_issues ? { evidence: { collection_issues: after.collection_issues } } : {}),
      ...execution });
    revisions.add(after.revision);
    previous = after;
  }
  const valid = interrupted
    ? transitions.at(-1)?.completed === true && previous.phase !== 'game_over' && !unchanged
    : validStop(frame.stop, transitions, previous, unchanged);
  if (!valid) throw new TypeError('Invalid CLI advance stop for this decision');
  return { transitions, final: previous, stop: frame.stop, ...(interrupted ? { failure: frame.failure } : {}) };
}
