const version = 'action-prefix-v1';
const invalid = Object.freeze({ kind: 'invalid' });
const valid = Object.freeze({ kind: 'complete' });
const listEnd = Object.freeze({ kind: 'list_end' });
const cancel = Object.freeze({ kind: 'cancel' });

const operations = new Set([
  'use', 'buy', 'choose', 'travel', 'divine', 'discard', 'end_turn',
  'open_chest', 'take_reward', 'skip_reward', 'leave',
]);
const roles = new Set([
  'source', 'target', 'shop_entry', 'choice_item', 'selected_card', 'argument_card', 'reward',
]);

const operation = name => ({ kind: 'operation', operation: name });
const object = (role, key) => ({ kind: 'object', role, key });
const isRecord = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const isKey = value => typeof value === 'string' && value.length > 0;
const isCount = value => Number.isSafeInteger(value) && value >= 0;
const isInt32 = value => Number.isInteger(value) && value >= -2147483648 && value <= 2147483647;
const isCellCoordinate = value => Number.isInteger(value) && value >= 0 && value <= 10;
const cardDefinition = /^CARD\.[A-Z0-9_]+$/;

function hasFields(value, ...fields) {
  return isRecord(value) && Object.keys(value).length === fields.length &&
    fields.every(field => Object.hasOwn(value, field));
}

function contractError(reason) {
  throw new TypeError(`${version} action contract: ${reason}`);
}

// Fixed enum segments and a final opaque key distinguish tokens without serializing them.
function tokenKey(token) {
  switch (token?.kind) {
    case 'operation':
      if (hasFields(token, 'kind', 'operation') && operations.has(token.operation)) {
        return `operation:${token.operation}`;
      }
      break;
    case 'object':
      if (hasFields(token, 'kind', 'role', 'key') && roles.has(token.role) && isKey(token.key)) {
        return `object:${token.role}:${token.key}`;
      }
      break;
    case 'implicit_target':
    case 'cancel':
    case 'list_end':
      if (hasFields(token, 'kind')) return token.kind;
      break;
    case 'map_position': {
      const { destination } = token;
      if (hasFields(token, 'kind', 'destination') && hasFields(destination, 'row', 'col') &&
          isInt32(destination.row) && isInt32(destination.col)) {
        return `map_position:${destination.row}:${destination.col}`;
      }
      break;
    }
    case 'divination_tool':
      if (hasFields(token, 'kind', 'tool') && (token.tool === 'small' || token.tool === 'big')) {
        return `divination_tool:${token.tool}`;
      }
      break;
    case 'crystal_cell':
      if (hasFields(token, 'kind', 'x', 'y') && isCellCoordinate(token.x) && isCellCoordinate(token.y)) {
        return `crystal_cell:${token.x}:${token.y}`;
      }
      break;
    case 'leave_scope':
      if (hasFields(token, 'kind', 'scope') && (token.scope === 'room' || token.scope === 'rewards')) {
        return `leave_scope:${token.scope}`;
      }
      break;
  }
  return undefined;
}

function withCards(tokens, role, cards) {
  if (!Array.isArray(cards)) return null;
  for (const key of cards) tokens.push(object(role, key));
  tokens.push(listEnd);
  return tokens;
}

function actionTokens(action) {
  const start = operation(action?.operation);
  switch (start.operation) {
    case 'use':
      if (hasFields(action, 'operation', 'source', 'target')) {
        const target = action.target === null ? { kind: 'implicit_target' } : object('target', action.target);
        return [start, object('source', action.source), target];
      }
      break;
    case 'discard':
      if (hasFields(action, 'operation', 'source')) return [start, object('source', action.source)];
      break;
    case 'buy': {
      const entry = object('shop_entry', action.shop_entry);
      if (hasFields(action, 'operation', 'shop_entry')) return [start, entry];
      if (hasFields(action, 'operation', 'shop_entry', 'cards')) {
        return withCards([start, entry], 'argument_card', action.cards);
      }
      break;
    }
    case 'choose':
      if (action.control === 'cancel' && hasFields(action, 'operation', 'control')) return [start, cancel];
      if (action.control !== 'submit' || !Array.isArray(action.selected)) break;
      if (action.selected.length === 1) {
        const choice = object('choice_item', action.selected[0]);
        if (hasFields(action, 'operation', 'control', 'selected')) return [start, choice];
        if (hasFields(action, 'operation', 'control', 'selected', 'cards')) {
          return withCards([start, choice], 'argument_card', action.cards);
        }
      } else if (hasFields(action, 'operation', 'control', 'selected')) {
        return withCards([start], 'selected_card', action.selected);
      }
      break;
    case 'travel':
      if (hasFields(action, 'operation', 'destination') && hasFields(action.destination, 'row', 'col')) {
        return [start, { kind: 'map_position', destination: { ...action.destination } }];
      }
      break;
    case 'divine':
      if (hasFields(action, 'operation', 'tool', 'x', 'y')) {
        return [start, { kind: 'divination_tool', tool: action.tool }, { kind: 'crystal_cell', x: action.x, y: action.y }];
      }
      break;
    case 'take_reward':
    case 'skip_reward':
      if (hasFields(action, 'operation', 'reward')) return [start, object('reward', action.reward)];
      break;
    case 'leave':
      if (hasFields(action, 'operation', 'scope')) return [start, { kind: 'leave_scope', scope: action.scope }];
      break;
    case 'open_chest':
    case 'end_turn':
      if (hasFields(action, 'operation')) return [start];
      break;
  }
  return null;
}

function copyFiniteAction(action) {
  if (action.operation === 'travel') return { ...action, destination: { ...action.destination } };
  if (action.operation === 'choose') return { ...action, selected: [...action.selected] };
  return { ...action };
}

function pathNode(root, tokens) {
  let node = root;
  for (const token of tokens) {
    if (node.action) contractError('a complete action also has a legal extension');
    const key = tokenKey(token);
    if (key === undefined) contractError('invalid action parameter');
    if (!node.edges.has(key)) {
      if (token.kind === 'map_position') Object.freeze(token.destination);
      node.edges.set(key, { token: Object.freeze(token), node: { edges: new Map() } });
    }
    node = node.edges.get(key).node;
  }
  return node;
}

function addFinite(root, action) {
  const tokens = actionTokens(action);
  if (tokens === null || tokens.at(-1).kind === 'list_end' || tokens.at(-1).kind === 'cancel') {
    contractError('finite rules must publish fixed-length actions');
  }
  const node = pathNode(root, tokens);
  if (node.action) contractError('duplicate complete action');
  if (node.edges.size || node.selection) contractError('a complete action also has a legal extension');
  node.action = copyFiniteAction(action);
}

function readDefinitionOrder(observation, indices) {
  const deck = observation?.player?.deck;
  const groups = deck?.state === 'known' && deck.value?.kind === 'inline' && deck.value.value?.groups;
  if (!Array.isArray(groups) || !Array.isArray(observation.card_refs)) {
    contractError('definition-normalized selection requires an expanded public deck and card references');
  }
  const definitions = new Array(indices.size);
  const counts = new Map();
  let bound = 0;
  for (const ref of observation.card_refs) {
    const index = indices.get(ref?.key);
    if (index === undefined) continue;
    const definition = groups[ref.group]?.description?.definition;
    if (ref.zone !== 'deck' || !isCount(ref.group) || definitions[index] !== undefined ||
        definition?.state !== 'known' || typeof definition.value !== 'string' ||
        !cardDefinition.test(definition.value)) {
      contractError('definition-normalized candidate must bind one known public deck definition');
    }
    definitions[index] = definition.value;
    counts.set(definition.value, (counts.get(definition.value) ?? 0) + 1);
    bound++;
  }
  if (bound !== definitions.length) {
    contractError('definition-normalized candidate is missing its public deck reference');
  }

  // All definition IDs share the CARD. prefix. JavaScript string sorting
  // compares the same UTF-16 code units as the native ordinal entry sort.
  const ordered = Array.from(counts.keys()).sort();
  const rank = new Map(ordered.map((definition, index) => [definition, index]));
  const remaining = new Array(ordered.length);
  let suffix = 0;
  for (let index = ordered.length - 1; index >= 0; index--) {
    suffix += counts.get(ordered[index]);
    remaining[index] = suffix;
  }
  return { ranks: definitions.map(definition => rank.get(definition)), remaining };
}

function addSelection(root, tokens, role, contract, makeAction, observation) {
  if (!Array.isArray(contract?.candidates) || !isCount(contract.minimum) || !isCount(contract.maximum) ||
      contract.minimum > contract.maximum || contract.allow_repeated !== false ||
      (contract.order !== 'ordered' && contract.order !== 'unordered')) {
    contractError('invalid card selection contract');
  }
  const pending = role === 'selected_card';
  if (!pending && contract.submission !== undefined) {
    contractError('a separate card picker requires a finite opening action');
  }
  const { minimum, candidates } = contract;
  const maximum = Math.min(contract.maximum, candidates.length);
  if (minimum > maximum || (pending && (contract.maximum !== maximum || typeof contract.cancelable !== 'boolean')) ||
      (maximum <= 1 && contract.order === 'ordered')) {
    contractError('invalid card selection bounds or order');
  }
  const normalization = contract.submission_order_normalization;
  if (normalization !== undefined && (!pending || normalization !== 'definition_ordinal_v1' ||
      contract.order !== 'ordered' || candidates.some(candidate => candidate?.kind !== 'reference'))) {
    contractError('definition order normalization requires an ordered pending deck selection');
  }

  const node = pathNode(root, tokens);
  if (node.action) contractError('a complete action also has a legal extension');
  if (node.selection) contractError('duplicate card selection rule');
  const indices = new Map();
  const objects = [];
  for (const candidate of candidates) {
    const key = pending ? cardUseKey(candidate) : candidate;
    if (!isKey(key) || indices.has(key)) contractError('card candidate keys must be valid and unique');
    indices.set(key, objects.length);
    objects.push(Object.freeze(object(role, key)));
  }
  node.selection = {
    indices, objects, role, makeAction, minimum, maximum,
    ordered: contract.order === 'ordered', cancelable: pending && contract.cancelable,
    definitionOrder: normalization === undefined ? undefined : readDefinitionOrder(observation, indices),
  };
}

function cardUseKey(candidate) {
  if (candidate?.kind === 'reference') return candidate.key;
  if (candidate?.kind === 'inline' && candidate.card?.zone === 'offer') return candidate.card.key;
  return undefined;
}

function indexEntries(scene) {
  if (scene?.entries?.state !== 'known' || !Array.isArray(scene.entries.value)) {
    contractError('parameterized rules require known scene entries');
  }
  const entries = new Map();
  for (const entry of scene.entries.value) {
    if (!isKey(entry?.key) || entries.has(entry.key)) contractError('scene entry keys must be valid and unique');
    entries.set(entry.key, entry);
  }
  return entries;
}

function checkFiniteCardArguments(root, scene) {
  const shop = scene?.type === 'shop';
  if ((!shop && scene?.type !== 'rest') || scene.entries?.state !== 'known' || !Array.isArray(scene.entries.value)) return;
  const options = root.edges.get(shop ? 'operation:buy' : 'operation:choose')?.node.edges;
  if (!options) return;
  const role = shop ? 'shop_entry' : 'choice_item';
  for (const entry of scene.entries.value) {
    const argument = entry?.card_argument;
    if (argument && argument.submission !== 'open_selection' && isKey(entry.key) &&
        options.get(`object:${role}:${entry.key}`)?.node.action) {
      contractError('a folded card argument requires a parameterized action');
    }
  }
}

function compileRules(rules, observation) {
  const scene = observation?.scene;
  const root = { edges: new Map() };
  let entries;
  for (const rule of rules) {
    switch (rule?.kind) {
      case 'finite':
        if (!Array.isArray(rule.legal) || rule.legal.length === 0) contractError('empty finite rule');
        for (const action of rule.legal) addFinite(root, action);
        break;
      case 'pending_cards':
        if (scene?.type !== 'card_select') contractError('pending_cards requires a card selection scene');
        addSelection(root, [operation('choose')], 'selected_card', scene.selection,
          selected => ({ operation: 'choose', control: 'submit', selected }), observation);
        break;
      case 'purchase_cards': {
        if (scene?.type !== 'shop') contractError('purchase_cards requires a shop scene');
        entries ??= indexEntries(scene);
        const shop_entry = rule.shop_entry;
        const entry = entries.get(shop_entry);
        if (entry?.kind !== 'removal_service' || entry.enabled?.state !== 'known' || entry.enabled.value !== true) {
          contractError('purchase_cards requires an enabled removal service');
        }
        addSelection(root, [operation('buy'), object('shop_entry', shop_entry)], 'argument_card',
          entry.card_argument, cards => ({ operation: 'buy', shop_entry, cards }));
        break;
      }
      case 'option_cards': {
        if (scene?.type !== 'rest') contractError('option_cards requires a rest scene');
        entries ??= indexEntries(scene);
        const option = rule.option;
        const entry = entries.get(option);
        if (entry?.kind !== 'rest_option' || (entry.option_kind !== 'SMITH' && entry.option_kind !== 'COOK') ||
            entry.enabled?.state !== 'known' || entry.enabled.value !== true) {
          contractError('option_cards requires an enabled SMITH or COOK option');
        }
        addSelection(root, [operation('choose'), object('choice_item', option)], 'argument_card',
          entry.card_argument, cards => ({ operation: 'choose', control: 'submit', selected: [option], cards }));
        break;
      }
      default:
        contractError('unknown action rule');
    }
  }

  // These paths differ by object role but would decode to the same singleton answer.
  const choose = root.edges.get('operation:choose')?.node;
  const pending = choose?.selection;
  if (pending && pending.minimum <= 1 && pending.maximum >= 1) {
    for (const { node, token } of choose.edges.values()) {
      if (node.action && pending.indices.has(token.key)) contractError('duplicate complete action');
    }
  }
  checkFiniteCardArguments(root, scene);
  return root;
}

function branch(legalNext) {
  return Object.freeze({ kind: 'branch', legal_next: Object.freeze(legalNext) });
}

function canFollowDefinition(selection, index, count, last, usedAtLastRank) {
  const { ranks, remaining } = selection.definitionOrder;
  const rank = ranks[index];
  const lastRank = ranks[last] ?? -1;
  // Earlier ranks cannot be revisited. Only picks from this rank can have
  // consumed any of the remaining suffix of the candidate domain.
  return rank >= lastRank &&
    count + remaining[rank] - (rank === lastRank ? usedAtLastRank : 0) >= selection.minimum;
}

function appendSelectionNext(legalNext, selection, count, last, used, usedAtLastRank = 0) {
  if (count === 0 && selection.cancelable) legalNext.push(cancel);
  if (count >= selection.minimum) legalNext.push(listEnd);
  if (count === selection.maximum) return;

  const { objects, ordered, minimum } = selection;
  const start = ordered ? 0 : last + 1;
  const stop = ordered ? objects.length : Math.min(objects.length, objects.length + count + 1 - minimum);
  for (let index = start; index < stop; index++) {
    if (!used?.has(index) && (!selection.definitionOrder ||
        canFollowDefinition(selection, index, count, last, usedAtLastRank))) legalNext.push(objects[index]);
  }
}

function followSelection(selection, tokens, offset, mode) {
  // Only a completed list needs its own action and selected-card array.
  const selected = mode !== 'validate' && tokens[tokens.length - 1]?.kind === 'list_end' ? [] : null;
  let count = 0;
  const used = selection.ordered ? new Set() : null;
  let last = -1;
  let usedAtLastRank = 0;
  for (let step = offset; step < tokens.length; step++) {
    const token = tokens[step];
    if (token?.kind === 'cancel' && selection.cancelable && step === offset &&
        step === tokens.length - 1 && hasFields(token, 'kind')) {
      return mode === 'validate' ? valid : { kind: 'complete', action: { operation: 'choose', control: 'cancel' } };
    }
    if (token?.kind === 'list_end' && step === tokens.length - 1 &&
        count >= selection.minimum && hasFields(token, 'kind')) {
      return mode === 'validate' ? valid : { kind: 'complete', action: selection.makeAction(selected) };
    }
    if (count >= selection.maximum || token?.kind !== 'object' || token.role !== selection.role) return invalid;

    const index = selection.indices.get(token.key);
    // Candidate tokens returned by this codec have already been validated and frozen.
    if (index === undefined || (token !== selection.objects[index] &&
        !hasFields(token, 'kind', 'role', 'key'))) return invalid;
    if (selection.ordered) {
      if (used.has(index)) return invalid;
      if (selection.definitionOrder) {
        if (!canFollowDefinition(selection, index, count, last, usedAtLastRank)) return invalid;
        const { ranks } = selection.definitionOrder;
        usedAtLastRank = ranks[index] === ranks[last] ? usedAtLastRank + 1 : 1;
      }
      used.add(index);
    } else if (index <= last || count + selection.objects.length - index < selection.minimum) {
      return invalid;
    }
    if (selected) selected.push(token.key);
    count++;
    last = index;
  }

  if (mode !== 'inspect') return invalid;
  const legalNext = [];
  appendSelectionNext(legalNext, selection, count, last, used, usedAtLastRank);
  return branch(legalNext);
}

function resolve(root, tokens, mode) {
  if (!Array.isArray(tokens)) return invalid;
  let node = root;
  for (let index = 0; index < tokens.length; index++) {
    const edge = node.edges.size > 0 && node.edges.get(tokenKey(tokens[index]));
    if (edge) {
      node = edge.node;
    } else {
      return node.selection ? followSelection(node.selection, tokens, index, mode) : invalid;
    }
  }
  if (node.action) return mode === 'validate' ? valid : { kind: 'complete', action: copyFiniteAction(node.action) };
  if (mode !== 'inspect') return invalid;
  if (!node.branch) {
    const legalNext = Array.from(node.edges.values(), edge => edge.token);
    if (node.selection) appendSelectionNext(legalNext, node.selection, 0, -1, null);
    node.branch = branch(legalNext);
  }
  return node.branch;
}

/** Compile once per published decision and reuse its finite prefixes and card indices. */
export function compileActionCodec(snapshot) {
  if (snapshot?.schema !== 'scene-action-v2' || snapshot.actions?.kind !== 'active' ||
      !Array.isArray(snapshot.actions.rules) || snapshot.actions.rules.length === 0 ||
      !hasFields(snapshot.decision, 'run_id', 'revision') || !isKey(snapshot.decision.run_id) ||
      !isCount(snapshot.decision.revision) || !isKey(snapshot.catalog_id) || !isKey(snapshot.publication_id)) {
    contractError('expected an active decision and its publication binding');
  }
  const decision = Object.freeze({ ...snapshot.decision });
  const catalog_id = snapshot.catalog_id;
  const publication_id = snapshot.publication_id;
  const root = compileRules(snapshot.actions.rules, snapshot.observation);
  let choice;

  function matchesDecision(value) {
    return value.catalog_id === catalog_id && value.publication_id === publication_id &&
      value.decision.run_id === decision.run_id && value.decision.revision === decision.revision;
  }

  return Object.freeze({
    version,
    matchesDecision,
    hasChoice() {
      if (choice !== undefined) return choice;
      const prefix = [];
      while (choice === undefined) {
        const state = resolve(root, prefix, 'inspect');
        if (state.kind === 'complete') choice = false;
        else if (state.legal_next.length > 1) choice = true;
        else prefix.push(state.legal_next[0]);
      }
      return choice;
    },
    inspect_prefix(prefix) {
      return resolve(root, prefix, 'inspect');
    },
    encode(action) {
      let tokens = actionTokens(action);
      if (!tokens) return null;
      let state = resolve(root, tokens, 'validate');
      // A singleton submit may be published as a finite choice or as a card list.
      if (state.kind !== 'complete' && tokens.length === 2 && tokens[1].role === 'choice_item') {
        tokens = withCards([tokens[0]], 'selected_card', action.selected);
        state = resolve(root, tokens, 'validate');
      }
      return state.kind === 'complete' ? { codec: version, decision, catalog_id, publication_id, tokens } : null;
    },
    decode(encoded) {
      if (!hasFields(encoded, 'codec', 'decision', 'catalog_id', 'publication_id', 'tokens') ||
          encoded.codec !== version || !hasFields(encoded.decision, 'run_id', 'revision') || !matchesDecision(encoded)) return null;
      const state = resolve(root, encoded.tokens, 'decode');
      return state.kind === 'complete' ? state.action : null;
    },
  });
}

/** Snapshot-based form of the public ActionCodec interface for one-off calls. */
export const actionCodec = Object.freeze({
  version,
  inspect_prefix(snapshot, prefix) {
    return compileActionCodec(snapshot).inspect_prefix(prefix);
  },
  encode(snapshot, action) {
    return compileActionCodec(snapshot).encode(action);
  },
  decode(snapshot, encoded) {
    return compileActionCodec(snapshot).decode(encoded);
  },
});
