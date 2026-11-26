public enum StructuralEdit: Equatable, Sendable {
    case add(path: [String], after: JSONValue)
    case remove(path: [String], before: JSONValue)
    case replace(path: [String], before: JSONValue, after: JSONValue)
}

public struct IndexedRow<Key: Hashable>: Equatable {
    public let key: Key
    public let index: Int
    public let value: JSONValue
}

public struct KeyedRowUpdate<Key: Hashable>: Equatable {
    public let key: Key
    public let beforeIndex: Int
    public let afterIndex: Int
    public let changes: [StructuralEdit]
}

public struct KeyedRowDiff<Key: Hashable>: Equatable {
    public let added: [IndexedRow<Key>]
    public let removed: [IndexedRow<Key>]
    public let updated: [KeyedRowUpdate<Key>]
    /// The complete later key order when surviving rows change relative order.
    public let order: [Key]?
}

extension IndexedRow: Sendable where Key: Sendable {}
extension KeyedRowUpdate: Sendable where Key: Sendable {}
extension KeyedRowDiff: Sendable where Key: Sendable {}

public enum KeyedRowDiffError: Error, Equatable, Sendable {
    public enum Side: Equatable, Sendable {
        case before
        case after
    }

    case invalidKey(side: Side, index: Int)
    case duplicateKey(side: Side, firstIndex: Int, index: Int)
}

/// Descend through objects, walking prior fields and then newly added fields
/// in UTF-16 order. Arrays are compared by content and replaced as units.
/// Paths have one segment per field; an empty path refers to the root.
public func diffValues(_ before: JSONValue, _ after: JSONValue) -> [StructuralEdit] {
    var path: [String] = []
    var edits: [StructuralEdit] = []
    visit(before, after, path: &path, edits: &edits)
    return edits
}

private func visit(
    _ before: JSONValue, _ after: JSONValue, path: inout [String], edits: inout [StructuralEdit]
) {
    guard case .object(let old) = before, case .object(let new) = after else {
        if before != after {
            edits.append(.replace(path: path, before: before, after: after))
        }
        return
    }

    for (name, value) in old.sorted(by: { utf16Precedes($0.key, $1.key) }) {
        path.append(name)
        if let index = new.index(forKey: name), name.utf8.elementsEqual(new[index].key.utf8) {
            visit(value, new[index].value, path: &path, edits: &edits)
        } else {
            edits.append(.remove(path: path, before: value))
        }
        path.removeLast()
    }

    for (name, value) in new.sorted(by: { utf16Precedes($0.key, $1.key) }) {
        if let index = old.index(forKey: name), name.utf8.elementsEqual(old[index].key.utf8) { continue }
        edits.append(.add(path: path + [name], after: value))
    }
}

private func utf16Precedes(_ lhs: String, _ rhs: String) -> Bool {
    lhs.utf16.lexicographicallyPrecedes(rhs.utf16)
}

/// Align ordered rows by a caller-owned stable key. Return nil from keyOf when
/// continuity cannot be established. JSON keys must be strings or finite
/// numbers. Added and updated rows follow later order, removed rows prior order.
/// Mere index shifts need no reorder record.
public func diffKeyedRows<Key: Hashable>(
    _ before: [JSONValue], _ after: [JSONValue],
    keyOf: (JSONValue, Int) throws -> Key?
) throws -> KeyedRowDiff<Key> {
    let (priorKeys, priorIndices) = try indexRows(before, side: .before, keyOf: keyOf)
    let (laterKeys, laterIndices) = try indexRows(after, side: .after, keyOf: keyOf)
    let removed = priorKeys.enumerated().compactMap { index, key in
        laterIndices[key] == nil ? IndexedRow(key: key, index: index, value: before[index]) : nil
    }

    var added: [IndexedRow<Key>] = []
    var updated: [KeyedRowUpdate<Key>] = []
    var previousIndex = -1
    var reordered = false

    for (afterIndex, key) in laterKeys.enumerated() {
        guard let beforeIndex = priorIndices[key] else {
            added.append(IndexedRow(key: key, index: afterIndex, value: after[afterIndex]))
            continue
        }

        if beforeIndex < previousIndex { reordered = true }
        previousIndex = beforeIndex
        let changes = diffValues(before[beforeIndex], after[afterIndex])
        if !changes.isEmpty {
            updated.append(KeyedRowUpdate(
                key: key, beforeIndex: beforeIndex, afterIndex: afterIndex, changes: changes
            ))
        }
    }
    return KeyedRowDiff(
        added: added, removed: removed, updated: updated, order: reordered ? laterKeys : nil
    )
}

private func indexRows<Key: Hashable>(
    _ rows: [JSONValue], side: KeyedRowDiffError.Side, keyOf: (JSONValue, Int) throws -> Key?
) throws -> (keys: [Key], indices: [Key: Int]) {
    var keys: [Key] = []
    keys.reserveCapacity(rows.count)
    var indices: [Key: Int] = [:]
    indices.reserveCapacity(rows.count)
    for (index, value) in rows.enumerated() {
        guard let key = try keyOf(value, index), let identity = stableKey(key) else {
            throw KeyedRowDiffError.invalidKey(side: side, index: index)
        }
        if let firstIndex = indices.updateValue(index, forKey: identity) {
            throw KeyedRowDiffError.duplicateKey(side: side, firstIndex: firstIndex, index: index)
        }
        keys.append(identity)
    }
    return (keys, indices)
}

private func stableKey<Key: Hashable>(_ key: Key) -> Key? {
    if let json = key as? JSONValue {
        if json.stringValue != nil { return key }
        guard let number = json.numberValue, number.isFinite else { return nil }
        // Signed zero is useful in a value diff; both zeros address the same row.
        return number == 0 ? JSONValue.number(0) as? Key : key
    }
    if let number = key as? any BinaryFloatingPoint, !number.isFinite { return nil }
    return key == key ? key : nil
}
