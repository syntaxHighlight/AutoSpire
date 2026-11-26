import MLX

/// A bounded table owned by one device actor and evaluated with one frozen set of weights.
final class FrozenFieldProjection {
    private let rowLimit: Int
    private var batchesToWarm: Int
    private var slots: [PreparedRecordColumns.RowKey: Int32] = [:]
    private var warmRows: [PreparedRecordColumns] = []
    private var table: MLXArray?

    init(rowLimit: Int = 4_096, warmBatches: Int = 8) {
        precondition((1...4_096).contains(rowLimit) && (1...8).contains(warmBatches))
        self.rowLimit = rowLimit
        self.batchesToWarm = warmBatches
    }

    func project(
        rows: PreparedRecordColumns, keys: [PreparedRecordColumns.RowKey], originalToDistinct: [Int32],
        using encode: (PreparedRecordColumns) -> MLXArray
    ) -> (vectors: MLXArray, indices: [Int32]) {
        guard let table else {
            warm(rows: rows, keys: keys, using: encode)
            return (encode(rows), originalToDistinct)
        }

        var hitSlots: [Int32] = []
        var missRows: [Int] = []
        var distinctPositions: [Int32] = []
        distinctPositions.reserveCapacity(keys.count)
        for (index, key) in keys.enumerated() {
            if let slot = slots[key] {
                distinctPositions.append(Int32(hitSlots.count))
                hitSlots.append(slot)
            } else {
                distinctPositions.append(-Int32(missRows.count) - 1)
                missRows.append(index)
            }
        }
        // Mostly cold batches can project the compact rows directly.
        guard hitSlots.count >= missRows.count else { return (encode(rows), originalToDistinct) }

        let hits = table.take(MLXArray(hitSlots), axis: 0)
        if missRows.isEmpty { return (hits, originalToDistinct) }

        let misses = encode(rows.selectingRows(missRows))
        let hitCount = Int32(hitSlots.count)
        let indices = originalToDistinct.map { index in
            let position = distinctPositions[Int(index)]
            return position >= 0 ? position : hitCount - position - 1
        }
        return (concatenated([hits, misses], axis: 0), indices)
    }

    private func warm(
        rows: PreparedRecordColumns, keys: [PreparedRecordColumns.RowKey],
        using encode: (PreparedRecordColumns) -> MLXArray
    ) {
        var inserted: [Int] = []
        for (index, key) in keys.enumerated() {
            guard slots.count < rowLimit else { break }
            if slots[key] == nil {
                slots[key.owned] = Int32(slots.count)
                inserted.append(index)
            }
        }
        if !inserted.isEmpty { warmRows.append(rows.selectingRows(inserted)) }
        batchesToWarm -= 1
        guard batchesToWarm == 0 || slots.count == rowLimit else { return }

        // Only host columns survive warmup. Materialize the table once so its
        // evaluated rows can outlive the graphs of the initial batches.
        let projected = encode(.concatenating(warmRows))
        eval(projected)
        table = projected
        warmRows.removeAll()
    }
}
