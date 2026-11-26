function isRecord(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function valuesEqual(before, after) {
  if (Object.is(before, after)) return true;
  if (Array.isArray(before) && Array.isArray(after)) {
    return before.length === after.length &&
      before.every((value, index) => valuesEqual(value, after[index]));
  }
  if (isRecord(before) && isRecord(after)) {
    const keys = Object.keys(before);
    return keys.length === Object.keys(after).length &&
      keys.every(key => Object.hasOwn(after, key) && valuesEqual(before[key], after[key]));
  }
  return false;
}

function visit(before, after, path, edits) {
  if (Object.is(before, after)) return;
  if (isRecord(before) && isRecord(after)) {
    for (const key of Object.keys(before)) {
      path.push(key);
      if (Object.hasOwn(after, key)) {
        visit(before[key], after[key], path, edits);
      } else {
        edits.push({ kind: 'remove', path: path.slice(), before: before[key] });
      }
      path.pop();
    }
    for (const key of Object.keys(after)) {
      if (!Object.hasOwn(before, key)) {
        edits.push({ kind: 'add', path: [...path, key], after: after[key] });
      }
    }
  } else if (!valuesEqual(before, after)) {
    edits.push({ kind: 'replace', path: path.slice(), before, after });
  }
}

/**
 * Diff acyclic JSON trees. Plain and null-prototype records are compared by
 * their own enumerable string keys. Arrays are ordered and replaced as units.
 * Paths are field segments, with [] addressing the root. Walk earlier keys in
 * depth-first order, then newly added keys of each record in later key order.
 * Traversal uses the JavaScript call stack, so nesting depth is bounded by it.
 * Edit payloads borrow input values, so use immutable snapshots.
 */
export function diffValues(before, after) {
  const edits = [];
  visit(before, after, [], edits);
  return edits;
}

function indexRows(rows, keyOf, side) {
  const indexed = new Map();
  for (const [index, value] of rows.entries()) {
    const key = keyOf(value, index);
    if (typeof key !== 'string' && !Number.isFinite(key)) {
      throw new TypeError(`Expected a string or finite number key at ${side}[${index}]`);
    }
    if (indexed.has(key)) {
      throw new TypeError(`Duplicate key ${JSON.stringify(key)} at ${side}[${index}]`);
    }
    indexed.set(key, { key, index, value });
  }
  return indexed;
}

/**
 * Compare two ordered row arrays by a caller-supplied `keyOf(row, index)`.
 * Keys are strings or finite numbers, scoped to each input array.
 * Added and updated rows follow later order, and removed rows follow earlier
 * order. If surviving keys change relative order, order is the full later key
 * list. Otherwise order is null. Row and edit payloads borrow input values.
 */
export function diffKeyedRows(before, after, keyOf) {
  const beforeRows = indexRows(before, keyOf, 'before');
  const afterRows = indexRows(after, keyOf, 'after');
  const added = [];
  const removed = [];
  const updated = [];
  let previousIndex = -1;
  let reordered = false;

  for (const [key, earlier] of beforeRows) {
    if (!afterRows.has(key)) removed.push(earlier);
  }
  for (const [key, later] of afterRows) {
    const earlier = beforeRows.get(key);
    if (!earlier) {
      added.push(later);
      continue;
    }
    if (earlier.index < previousIndex) reordered = true;
    previousIndex = earlier.index;
    const changes = diffValues(earlier.value, later.value);
    if (changes.length > 0) {
      updated.push({ key, beforeIndex: earlier.index, afterIndex: later.index, changes });
    }
  }
  return { added, removed, updated, order: reordered ? [...afterRows.keys()] : null };
}
