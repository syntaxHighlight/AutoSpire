import { createHash } from 'node:crypto';

const contentId = /^[0-9a-f]{64}$/;
const knownFields = new Map([
  ['deck', 'deck'], ['face', 'public_face'],
]);
const directFields = new Map([
  ['layout', 'map_layout'], ['content', 'public_face'],
]);
const assetFields = new Map([
  ['deck', ['groups', 'display_order', 'sequence']],
  ['map_layout', ['act', 'nodes']],
  ['public_face', ['title', 'description', 'notes']],
]);
const availability = new Set(['unknown', 'not_applicable', 'not_provided']);
const externalCacheEntries = 64;
const externalCacheCharacters = 256 * 1024;

function invalid(detail) {
  throw new TypeError('Invalid shared asset: ' + detail);
}

function isRecord(value) {
  if (value === null || typeof value !== 'object') return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function hasFields(value, keys) {
  return isRecord(value) && Object.keys(value).length === keys.length
    && keys.every(key => Object.hasOwn(value, key));
}

function isId(value) {
  return typeof value === 'string' && contentId.test(value);
}

function validCount(value) {
  return Number.isSafeInteger(value) && value >= 0;
}

function observesBefore(status) {
  return status === 'abandoned' || status === 'interrupted';
}

function matchesReceiptBefore(identity, before) {
  return isRecord(before?.observation) && typeof identity?.run_id === 'string' && identity.run_id.length > 0
    && validCount(identity.revision) && identity.run_id === before.decision?.run_id
    && identity.revision === before.decision.revision;
}

/**
 * Store an exact reuse of the caller's already-persisted before observation.
 * Supply the original snapshot to preserve the identity proof during packing.
 */
export function packCliReceipt(receipt, before) {
  if (!observesBefore(receipt?.status) || receipt.observed !== before?.observation
      || !matchesReceiptBefore(receipt.before, before)) return receipt;
  const { run_id, revision } = receipt.before;
  return Object.freeze({ ...receipt, observed: Object.freeze({ kind: 'before_observation', run_id, revision }) });
}

/** Restore a stored reference using the before snapshot read for this run and revision. */
export function unpackCliReceipt(receipt, before) {
  const reference = receipt?.observed;
  if (reference?.kind !== 'before_observation') return receipt;
  if (!observesBefore(receipt.status) || !hasFields(reference, ['kind', 'run_id', 'revision'])
      || !matchesReceiptBefore(receipt.before, before) || reference.run_id !== receipt.before.run_id
      || reference.revision !== receipt.before.revision) {
    throw new TypeError('Invalid CLI receipt before_observation reference');
  }
  return Object.freeze({ ...receipt, observed: before.observation });
}

function checkedText(value) {
  if (!value.isWellFormed()) invalid('invalid Unicode string');
  return value;
}

/** Canonical JSON text for a JSON value. Shared references are ordinary fields here. */
export function canonicalJson(value) {
  return canonicalEncoder()(value);
}

function canonicalEncoder(sharedField) {
  const active = new Set();
  function encode(item) {
    if (item === null || typeof item === 'boolean' || (typeof item === 'number' && Number.isFinite(item)))
      return JSON.stringify(item);
    if (typeof item === 'string') return JSON.stringify(checkedText(item));
    if (!isRecord(item) && !Array.isArray(item)) invalid('expected a JSON value');
    if (active.has(item)) invalid('cyclic inline value');
    active.add(item);
    try {
      if (Array.isArray(item)) return '[' + Array.from(item, encode).join(',') + ']';
      // JCS orders object keys by raw UTF-16 code units.
      const fields = Object.keys(item).sort().map(key => {
        const value = item[key];
        const shared = sharedField?.(key, value);
        return JSON.stringify(checkedText(key)) + ':' + (shared ?? encode(value));
      });
      return '{' + fields.join(',') + '}';
    } finally {
      active.delete(item);
    }
  }
  return encode;
}

function identity(kind, encodedValue) {
  const encoded = '{"kind":"' + kind + '","value":' + encodedValue + '}';
  return { id: createHash('sha256').update(encoded, 'utf8').digest('hex'), characters: encoded.length };
}

function createAssetIdentifier(encode = canonicalEncoder()) {
  const faces = new Map();
  return (kind, validatedValue) => {
    if (kind !== 'public_face') return identity(kind, encode(validatedValue));
    // Within a projection or store operation, repeated faces built in the
    // same field order can skip both canonical serialization and hashing.
    const exact = JSON.stringify(validatedValue);
    let id = faces.get(exact);
    if (id === undefined) {
      id = identity(kind, encode(validatedValue));
      faces.set(exact, id);
    }
    return id;
  };
}

function checkedAvailability(field) {
  if (field?.state === 'known' && hasFields(field, ['state', 'value'])) return 'known';
  if (availability.has(field?.state) && hasFields(field, ['state'])) return field.state;
  invalid('malformed shared field availability');
}

function visitAvailability(field, transform) {
  const state = checkedAvailability(field);
  return state === 'known'
    ? Object.freeze({ state, value: transform(field.value) })
    : Object.freeze({ state });
}

// Traverse fixed schema fields rather than infer the asset kind from its
// payload. CardUse.inline/card and CardUse.reference/key remain local.
function visit(value, shared, active) {
  if (value === null || typeof value === 'boolean') return value;
  if (typeof value === 'number' && Number.isFinite(value)) return value === 0 ? 0 : value;
  if (typeof value === 'string') return checkedText(value);
  if (!isRecord(value) && !Array.isArray(value)) invalid('expected a JSON value');
  if (active.has(value)) invalid('cyclic inline value');
  active.add(value);
  try {
    if (Array.isArray(value))
      return Object.freeze(Array.from(value, item => visit(item, shared, active)));
    if ((value.kind === 'inline' && Object.hasOwn(value, 'value'))
        || (value.kind === 'reference' && Object.hasOwn(value, 'id'))) {
      invalid('shared wrapper outside a declared field');
    }
    return Object.freeze(Object.fromEntries(Object.entries(value).map(([key, field]) => {
      const knownKind = knownFields.get(key);
      const directKind = directFields.get(key);
      const mapped = knownKind ? visitAvailability(field, inner => shared(inner, knownKind))
        : directKind ? shared(field, directKind) : visit(field, shared, active);
      return [checkedText(key), mapped];
    })));
  } finally {
    active.delete(value);
  }
}

// Expand only the changed paths of a snapshot or asset already normalized
// by visit. graph has verified every reference before an inline value is read.
function expandPacked(value, inline) {
  if (value === null || typeof value !== 'object') return value;
  let expanded;
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index++) {
      const previous = value[index];
      const next = expandPacked(previous, inline);
      if (next !== previous) (expanded ??= value.slice())[index] = next;
    }
  } else {
    for (const key of Object.keys(value)) {
      const previous = value[key];
      const known = knownFields.get(key);
      let next;
      if (known) {
        next = previous.state === 'known' ? Object.freeze({ state: 'known', value: inline(previous.value, known) }) : previous;
      } else {
        const direct = directFields.get(key);
        next = direct ? inline(previous, direct) : expandPacked(previous, inline);
      }
      if (next !== previous) (expanded ??= { ...value })[key] = next;
    }
  }
  return expanded ? Object.freeze(expanded) : value;
}

function validateAssetValue(kind, value) {
  const fields = assetFields.get(kind);
  if (!fields || !hasFields(value, fields)) invalid('unexpected fields for ' + kind);
  switch (kind) {
    case 'deck':
      if (!Array.isArray(value.groups)) invalid('invalid deck groups');
      break;
    case 'map_layout':
      if (!Number.isInteger(value.act) || value.act < 1 || value.act > 3 || !Array.isArray(value.nodes))
        invalid('invalid map layout');
      break;
    case 'public_face':
      for (const key of fields) {
        if (checkedAvailability(value[key]) === 'known' && !Array.isArray(value[key].value))
          invalid('invalid ' + kind + ' ' + key);
      }
      break;
  }
}

function assertRecord(asset) {
  if (!hasFields(asset, ['id', 'kind', 'value']) || !isId(asset.id) || !assetFields.has(asset.kind))
    invalid('expected a typed immutable content record');
}

function referenceId(wrapper) {
  return wrapper?.kind === 'reference' && hasFields(wrapper, ['kind', 'id']) && isId(wrapper.id)
    ? wrapper.id : undefined;
}

function inlineValue(wrapper, kind) {
  if (wrapper?.kind !== 'inline' || !hasFields(wrapper, ['kind', 'value'])) invalid('expected a ' + kind + ' wrapper');
  validateAssetValue(kind, wrapper.value);
  return wrapper.value;
}

/**
 * Create one keyer per decision. The input is a CardFacts and common views
 * whose unordered members and exact numbers are already normalized. Compare
 * the returned JCS text as UTF-8 bytes. Reference availability and kind are
 * checked when reading or storing a snapshot. This only derives the group key.
 */
export function createCardGroupKey() {
  const encode = canonicalEncoder((key, field) => {
    const knownKind = knownFields.get(key);
    if (knownKind) {
      const state = checkedAvailability(field);
      return state === 'known' ? '{"state":"known","value":' + encodedReference(field.value, knownKind) + '}'
        : '{"state":"' + state + '"}';
    }
    const directKind = directFields.get(key);
    return directKind ? encodedReference(field, directKind) : undefined;
  });
  const identify = createAssetIdentifier(encode);
  function encodedReference(wrapper, kind) {
    const id = referenceId(wrapper) ?? identify(kind, inlineValue(wrapper, kind)).id;
    return '{"id":"' + id + '","kind":"reference"}';
  }
  return ({ description, views }) => encode({ description, views });
}

/**
 * Store shared fields in validated scene-action-v2 snapshots. This checks the
 * shared graph and content identities. Validate the rest of the snapshot first.
 * Use one store per run. An explicit assets bundle or a store without a writer
 * can retain its in-memory records. External records use a bounded small-block
 * cache, and successful insertions keep a lightweight set of content IDs.
 * The callbacks address the same repository. readAsset(id) synchronously
 * returns a stored SharedAsset or undefined. writeAsset(asset) synchronously
 * inserts an immutable block. If it throws after inserting or on a concurrent
 * insert, an available reader must confirm the exact stored block. Confirmed
 * existing blocks are not returned as new assets. With no reader, use an
 * idempotent writer that treats a verified identical block as success.
 */
export function createSharedAssetStore({ assets = [], readAsset, writeAsset } = {}) {
  if ((readAsset !== undefined && typeof readAsset !== 'function')
      || (writeAsset !== undefined && typeof writeAsset !== 'function')) invalid('expected synchronous storage callbacks');
  const imported = new Map();
  for (const asset of assets) {
    assertRecord(asset);
    if (imported.has(asset.id)) invalid('duplicate imported asset ' + asset.id);
    imported.set(asset.id, asset);
  }
  const written = new Set();
  const resident = new Map();
  const cache = new Map();
  let cachedCharacters = 0;
  let runId;

  function remember(entry, external) {
    const { asset: { id }, characters } = entry;
    written.add(id);
    // Reload a stored parent that supplies embedded children whenever it is
    // referenced, so eviction cannot lose its only copy of a child.
    if (entry.storedInlineChildren) return;
    if (!readAsset || !external) {
      resident.set(id, entry);
      if (!readAsset) imported.delete(id);
      return;
    }
    if (characters > externalCacheCharacters || cache.has(id)) return;
    while (cache.size >= externalCacheEntries || cachedCharacters + characters > externalCacheCharacters) {
      const oldest = cache.keys().next().value;
      cachedCharacters -= cache.get(oldest).characters;
      cache.delete(oldest);
    }
    cache.set(id, entry);
    cachedCharacters += characters;
  }

  function existing(id) {
    const entry = cache.get(id);
    if (entry) {
      cache.delete(id);
      cache.set(id, entry);
    }
    return resident.get(id) ?? entry;
  }

  function prepare(writing = false) {
    const local = new Map();
    const loaded = new Map();
    const missing = new Set();
    const active = new Set();
    const identify = createAssetIdentifier();

    function normalized(kind, raw, storedId) {
      const dependencies = [];
      let storedInlineChildren = false;
      const value = visit(raw, (wrapper, childKind) => {
        const ref = index(wrapper, childKind);
        dependencies.push({ id: ref.id, kind: childKind });
        if (storedId !== undefined && wrapper.kind === 'inline') storedInlineChildren = true;
        return ref;
      }, active);
      const { id: computedId, characters } = identify(kind, value);
      const id = storedId ?? computedId;
      return {
        asset: Object.freeze({ id, kind, value }), reference: Object.freeze({ kind: 'reference', id }),
        computedId, characters, dependencies, storedInlineChildren,
      };
    }

    function index(wrapper, kind) {
      const id = referenceId(wrapper);
      if (id !== undefined) return Object.freeze({ kind: 'reference', id });
      const entry = normalized(kind, inlineValue(wrapper, kind));
      const previous = local.get(entry.asset.id);
      if (previous) return previous.reference;
      local.set(entry.asset.id, entry);
      return entry.reference;
    }

    function checkKind(entry, kind) {
      const { id, kind: found } = entry.asset;
      if (found !== kind) invalid('expected ' + kind + ' for ' + id + ', found ' + found);
      return entry;
    }

    function fromStorage(raw, id, kind) {
      assertRecord(raw);
      if (raw.id !== id) invalid('repository returned another content ID');
      checkKind({ asset: raw }, kind);
      validateAssetValue(kind, raw.value);
      return normalized(kind, raw.value, id);
    }

    function lookup(id, kind) {
      const supplied = writing && imported.has(id) ? undefined : local.get(id);
      let entry = supplied ?? loaded.get(id) ?? existing(id);
      if (entry) return checkKind(entry, kind);
      if (missing.has(id)) return undefined;
      const raw = imported.get(id) ?? readAsset?.(id);
      if (raw == null) {
        missing.add(id);
        return undefined;
      }
      entry = fromStorage(raw, id, kind);
      loaded.set(id, entry);
      return entry;
    }

    function graph(roots) {
      const ordered = new Map();
      const loading = new Set();
      // Stage all referenced roots before following their dependencies. This
      // also exposes inline children carried by raw imported parent records.
      for (const { id, kind } of roots) lookup(id, kind);
      function check({ id, kind }) {
        if (loading.has(id)) invalid('cyclic shared reference ' + id);
        const verified = ordered.get(id);
        if (verified) return checkKind(verified, kind);
        const entry = lookup(id, kind);
        if (!entry) invalid('unresolved shared reference ' + id);
        loading.add(id);
        for (const dep of entry.dependencies) check(dep);
        loading.delete(id);
        if (entry.computedId !== id) invalid('content hash mismatch for ' + id);
        ordered.set(id, entry);
      }
      for (const root of roots) check(root);
      for (const entry of ordered.values()) {
        if (loaded.get(entry.asset.id) === entry) remember(entry, true);
      }
      return ordered;
    }

    function confirmStored(entry, failure) {
      if (!readAsset) throw failure;
      const { id, kind } = entry.asset;
      let raw;
      try {
        raw = readAsset(id);
      } catch {
        throw failure;
      }
      if (raw == null) throw failure;
      const recovered = fromStorage(raw, id, kind);
      if (recovered.computedId !== id) invalid('content hash mismatch for ' + id);
    }

    function pack(snapshot) {
      const roots = [];
      const packed = visit(snapshot, (wrapper, kind) => {
        const ref = index(wrapper, kind);
        roots.push({ id: ref.id, kind });
        return ref;
      }, active);
      return { packed, ordered: graph(roots) };
    }

    function readExpanded(ordered, read) {
      const expanded = new Map();
      function inline({ id }) {
        if (!expanded.has(id)) {
          const entry = ordered.get(id);
          const value = entry.dependencies.length ? expandPacked(entry.asset.value, inline) : entry.asset.value;
          const wrapper = Object.freeze({ kind: 'inline', value });
          expanded.set(id, wrapper);
        }
        return expanded.get(id);
      }
      return read(inline);
    }

    return { pack, graph, confirmStored, readExpanded };
  }

  function snapshotShape(snapshot) {
    const id = snapshot?.decision?.run_id;
    if (snapshot?.schema !== 'scene-action-v2' || typeof id !== 'string' || !id
        || !isRecord(snapshot.observation) || !isRecord(snapshot.actions))
      invalid('expected a scene-action-v2 snapshot');
    if (runId !== undefined && runId !== id) invalid('a shared-asset store belongs to a single run');
    runId = id;
  }

  function writeSnapshot(snapshot) {
    snapshotShape(snapshot);
    const operation = prepare(true);
    const { packed, ordered } = operation.pack(snapshot);
    const added = [];
    for (const [id, entry] of ordered) {
      if (written.has(id)) continue;
      // The writer owns atomic insertion. Verify through the reader only
      // when an insertion throws and its result is uncertain.
      let result, recovered = false;
      try {
        result = writeAsset?.(entry.asset);
      } catch (failure) {
        operation.confirmStored(entry, failure);
        recovered = true;
      }
      if (!recovered) {
        if (typeof result?.then === 'function') invalid('writeAsset must complete synchronously');
        added.push(entry.asset);
      }
      remember(entry, Boolean(writeAsset));
    }
    return Object.freeze({ snapshot: packed, assets: Object.freeze(added) });
  }

  function readSnapshot(snapshot) {
    snapshotShape(snapshot);
    const operation = prepare();
    const { packed, ordered } = operation.pack(snapshot);
    return operation.readExpanded(ordered, inline => expandPacked(packed, inline));
  }

  function resolve(reference, kind) {
    const id = referenceId(reference);
    if (id === undefined || !assetFields.has(kind)) invalid('expected a reference and known asset kind');
    const operation = prepare();
    return operation.readExpanded(operation.graph([{ id, kind }]), inline => inline(reference).value);
  }

  return Object.freeze({ writeSnapshot, readSnapshot, resolve });
}
