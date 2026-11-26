/// A named field in an ordered record layout. A reader returns nil for a missing value.
public struct RecordField<Record>: Sendable {
    fileprivate enum Reader: Sendable {
        case numeric(@Sendable (Record) throws -> Double?)
        case categorical(Int, @Sendable (Record) throws -> Int?)

        var cardinality: Int? {
            if case .categorical(let count, _) = self { return count }
            return nil
        }
    }

    public let name: String
    fileprivate let reader: Reader

    public static func numeric(
        _ name: String, read: @escaping @Sendable (Record) throws -> Double?
    ) -> Self {
        Self(name: name, reader: .numeric(read))
    }

    /// The reader returns a preassigned category ID in `0..<cardinality`.
    public static func categorical(
        _ name: String, cardinality: Int, read: @escaping @Sendable (Record) throws -> Int?
    ) -> Self {
        Self(name: name, reader: .categorical(cardinality, read))
    }

    public static func boolean(
        _ name: String, read: @escaping @Sendable (Record) throws -> Bool?
    ) -> Self {
        categorical(name, cardinality: 2) { try read($0).map { $0 ? 1 : 0 } }
    }
}

struct FieldLayout: Equatable, Sendable {
    let name: String
    let cardinality: Int?
}

/// Host columns prepared independently of MLX parameters and reusable across evaluations.
struct PreparedRecordColumns: Equatable, Sendable {
    struct RowKey: Hashable {
        let values: [UInt32]
        let present: ArraySlice<Bool>

        // A long-lived key must not keep its source batch's entire mask alive.
        var owned: Self { Self(values: values, present: ArraySlice(Array(present))) }
    }

    enum Column: Equatable, Sendable {
        case numeric([Float])
        case categorical([Int32])
    }

    let columns: [Column]
    let present: [Bool]
    let recordCount: Int
    let layout: [FieldLayout]

    var estimatedPackedBytes: Int {
        // All data columns use four-byte values, plus one byte per presence flag.
        recordCount * columns.count * (MemoryLayout<Int32>.stride + MemoryLayout<Bool>.stride)
    }

    /// Keeps rows in first-occurrence order and maps each original row to its projected row.
    func distinctRows(
        limit: Int, includeKeys: Bool = false
    ) -> (rows: Self, originalToDistinct: [Int32], keys: [RowKey])? {
        let bits = columns.map { column in
            switch column {
            case .numeric(let values): values.map(\.bitPattern)
            case .categorical(let indices): indices.map(UInt32.init(bitPattern:))
            }
        }
        let fieldCount = columns.count
        var positions: [RowKey: Int32] = [:]
        var firstOccurrences: [Int] = []
        var keys: [RowKey] = []
        var mapping: [Int32] = []
        mapping.reserveCapacity(recordCount)
        for row in 0..<recordCount {
            let start = row * fieldCount
            let key = RowKey(values: bits.map { $0[row] }, present: present[start..<start + fieldCount])
            let next = Int32(firstOccurrences.count)
            let position = positions[key, default: next]
            if position == next {
                guard firstOccurrences.count < limit else { return nil }
                firstOccurrences.append(row)
                positions[key] = position
                if includeKeys { keys.append(key) }
            }
            mapping.append(position)
        }
        return (selectingRows(firstOccurrences), mapping, keys)
    }

    func selectingRows(_ rows: [Int]) -> Self {
        let compact = columns.map { column -> Column in
            switch column {
            case .numeric(let values): .numeric(rows.map { values[$0] })
            case .categorical(let indices): .categorical(rows.map { indices[$0] })
            }
        }
        let fieldCount = columns.count
        let mask = rows.flatMap { present[$0 * fieldCount..<($0 + 1) * fieldCount] }
        return Self(columns: compact, present: mask, recordCount: rows.count, layout: layout)
    }

    static func concatenating(_ batches: [Self]) -> Self {
        precondition(!batches.isEmpty)
        let first = batches[0]
        precondition(batches.allSatisfy { $0.layout == first.layout })
        let columns = first.layout.indices.map { index -> Column in
            if first.layout[index].cardinality == nil {
                return .numeric(batches.flatMap { batch in
                    guard case .numeric(let values) = batch.columns[index] else {
                        preconditionFailure("Prepared numeric column differs from field layout")
                    }
                    return values
                })
            }
            return .categorical(batches.flatMap { batch in
                guard case .categorical(let indices) = batch.columns[index] else {
                    preconditionFailure("Prepared categorical column differs from field layout")
                }
                return indices
            })
        }
        return Self(columns: columns, present: batches.flatMap(\.present),
                    recordCount: batches.reduce(0) { $0 + $1.recordCount }, layout: first.layout)
    }
}

/// The validated field readers and layout required to pack records on the CPU.
struct RecordPreparation<Record>: Sendable {
    private let fields: [RecordField<Record>]
    let layout: [FieldLayout]

    init(fields: [RecordField<Record>]) throws {
        guard !fields.isEmpty else { throw RecordEmbeddingError.emptyLayout }
        var names: Set<String> = []
        for field in fields {
            guard names.insert(field.name).inserted else {
                throw RecordEmbeddingError.duplicateField(field.name)
            }
            if let cardinality = field.reader.cardinality,
                !(1...Int(Int32.max)).contains(cardinality)
            {
                throw RecordEmbeddingError.invalidCardinality(
                    field: field.name, cardinality: cardinality)
            }
        }
        self.fields = fields
        layout = fields.map { FieldLayout(name: $0.name, cardinality: $0.reader.cardinality) }
    }

    func prepare(_ records: [Record]) throws -> PreparedRecordColumns {
        var present = Array(repeating: false, count: records.count * fields.count)
        var columns: [PreparedRecordColumns.Column] = []
        columns.reserveCapacity(fields.count)
        for (fieldIndex, field) in fields.enumerated() {
            switch field.reader {
            case .numeric(let read):
                let values: [Float] = try records.enumerated().map { row, record in
                    guard let value = try read(record) else { return 0 }
                    guard abs(value) <= Double(Float.greatestFiniteMagnitude) else {
                        throw RecordEmbeddingError.invalidNumber(field: field.name, row: row)
                    }
                    present[row * fields.count + fieldIndex] = true
                    return Float(value)
                }
                columns.append(.numeric(values))
            case .categorical(let cardinality, let read):
                let values: [Int32] = try records.enumerated().map { row, record in
                    guard let id = try read(record) else { return 0 }
                    guard (0..<cardinality).contains(id) else {
                        throw RecordEmbeddingError.invalidCategory(
                            field: field.name, row: row, id: id, cardinality: cardinality)
                    }
                    present[row * fields.count + fieldIndex] = true
                    return Int32(id)
                }
                columns.append(.categorical(values))
            }
        }
        return PreparedRecordColumns(columns: columns, present: present, recordCount: records.count, layout: layout)
    }
}
