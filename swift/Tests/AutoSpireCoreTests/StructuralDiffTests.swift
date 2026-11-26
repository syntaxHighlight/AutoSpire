import Testing
@testable import AutoSpireCore

@Test func fieldEditsDistinguishAbsentNullAndZero() {
    let unchanged = JSONValue.object(["value": .number(42)])
    let before = JSONValue.object([
        "a.b": .object(["current": .null, "deleted": .number(0), "unchanged": unchanged])
    ])
    let after = JSONValue.object([
        "a.b": .object(["current": .number(0), "inserted": .null, "unchanged": unchanged])
    ])

    #expect(diffValues(before, after) == [
        .replace(path: ["a.b", "current"], before: .null, after: .number(0)),
        .remove(path: ["a.b", "deleted"], before: .number(0)),
        .add(path: ["a.b", "inserted"], after: .null),
    ])
    #expect(diffValues(before, before).isEmpty)
}

@Test func arrayEditsRespectOrderAndReplaceAtTheRoot() {
    let entry = JSONValue.object(["first": .bool(false), "second": .number(1)])
    let sameEntry = JSONValue.object(["second": .number(1), "first": .bool(false)])
    let before = JSONValue.array([entry, .number(2)])
    #expect(diffValues(before, .array([sameEntry, .number(2)])).isEmpty)

    let after = JSONValue.array([.number(2), entry])
    #expect(diffValues(before, after) == [.replace(path: [], before: before, after: after)])
}

@Test func fieldNamesAreLiteralAndEditsUseUTF16Order() {
    #expect(diffValues(
        .object(["constructor": .bool(false), "__proto__": .number(0)]),
        .object(["\u{E000}": .null, "😀": .bool(true)])
    ) == [
        .remove(path: ["__proto__"], before: .number(0)),
        .remove(path: ["constructor"], before: .bool(false)),
        .add(path: ["😀"], after: .bool(true)),
        .add(path: ["\u{E000}"], after: .null),
    ])

    #expect(diffValues(.object(["é": .null]), .object(["e\u{301}": .null])) == [
        .remove(path: ["é"], before: .null),
        .add(path: ["e\u{301}"], after: .null),
    ])
}

@Test func keyedRowsSeparateMembershipChangesAndRelativeReordering() throws {
    let prior: [JSONValue] = [
        .object(["id": .string("a")]), .object(["id": .string("removed")]),
        .object(["id": .number(2), "count": .number(0)]), .object(["id": .string("2")]),
    ]
    let next: [JSONValue] = [
        .object(["id": .string("__proto__")]),
        .object(["id": .number(2), "count": .number(1)]), prior[0], prior[3],
    ]
    let diff = try diffKeyedRows(prior, next) { row, _ in row["id"] }

    #expect(diff.added == [IndexedRow(key: .string("__proto__"), index: 0, value: next[0])])
    #expect(diff.removed == [IndexedRow(key: .string("removed"), index: 1, value: prior[1])])
    #expect(diff.updated == [
        KeyedRowUpdate(
            key: .number(2), beforeIndex: 2, afterIndex: 1,
            changes: [.replace(path: ["count"], before: .number(0), after: .number(1))]
        )
    ])
    #expect(diff.order == [.string("__proto__"), .number(2), .string("a"), .string("2")])

    let shift = try diffKeyedRows(prior, [next[0], prior[0], prior[2], prior[3]]) { row, _ in row["id"] }
    #expect(shift.order == nil)
    #expect(shift.updated.isEmpty)
}

@Test func keyedRowsRejectInvalidAndDuplicateKeysOnTheCorrectSide() {
    #expect(throws: KeyedRowDiffError.duplicateKey(side: .before, firstIndex: 0, index: 1)) {
        try diffKeyedRows([.number(0), .number(-0.0)], []) { row, _ in row }
    }
    #expect(throws: KeyedRowDiffError.duplicateKey(side: .after, firstIndex: 0, index: 1)) {
        try diffKeyedRows([], [.string("x"), .string("x")]) { row, _ in row }
    }
    for value: JSONValue in [.null, .object([:]), .number(.nan), .number(.infinity), .bool(true)] {
        #expect(throws: KeyedRowDiffError.invalidKey(side: .after, index: 0)) {
            try diffKeyedRows([], [value]) { row, _ in row }
        }
    }
    #expect(throws: KeyedRowDiffError.invalidKey(side: .before, index: 0)) {
        try diffKeyedRows([.object([:])], []) { row, _ in row["id"]?.stringValue }
    }
}
