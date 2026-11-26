import MLX
import MLXNN

public final class EntityTokenEncoder: Module {
    private static let fieldProjectionRows = 16_384
    let preparation: EntityTokenPreparation
    private let fields: RecordEmbedding<PackedFeature>
    private let mechanismTags: Embedding
    private let width: Int
    private let computeDType: DType

    public convenience init(vocabulary: EntityVocabulary, width: Int, computeDType: DType = .float32) throws {
        try self.init(preparation: EntityTokenPreparation(vocabulary: vocabulary), width: width, computeDType: computeDType)
    }

    init(preparation: EntityTokenPreparation, width: Int, computeDType: DType) throws {
        self.preparation = preparation
        self.width = width
        self.computeDType = computeDType
        fields = try RecordEmbedding(preparation: preparation.fields, dimension: width, computeDType: computeDType)
        mechanismTags = Embedding(embeddingCount: preparation.vocabulary.mechanismTagNames.count + 1, dimensions: width)
    }

    public func callAsFunction(_ tokens: [ModelToken]) throws -> MLXArray {
        try encodePrepared(prepare(tokens))
    }

    func prepare(_ tokens: [ModelToken]) throws -> PreparedEntityTokens {
        try preparation.prepare(tokens)
    }

    func encodePrepared(
        _ prepared: PreparedEntityTokens, frozenProjection: FrozenFieldProjection? = nil
    ) -> MLXArray {
        precondition(prepared.vocabularyID == preparation.vocabularyID, "Prepared entities use a different vocabulary")
        if prepared.records.recordCount == 0 {
            return MLXArray.zeros([prepared.count, width], dtype: computeDType)
        }
        // Mix the field address and its value before reducing across fields.
        let base = encodeFields(prepared, frozenProjection: frozenProjection)
        guard !prepared.tagRows.isEmpty else { return base.asType(computeDType) }
        // A composite token receives the mean of each participating entity's own tags.
        let tags = poolRows(mechanismTags(MLXArray(prepared.tagRows)),
                            owners: prepared.tagComponents, counts: prepared.tagCounts)
        return base.at[MLXArray(prepared.taggedTokenPositions)].add(tags).asType(computeDType)
    }

    private func encodeFields(
        _ prepared: PreparedEntityTokens, frozenProjection: FrozenFieldProjection?
    ) -> MLXArray {
        let records = prepared.records
        let count = records.recordCount
        let rowBudget = Self.fieldProjectionRows
        let rows: (Range<Int>) -> MLXArray
        if computeDType == .bfloat16, count >= 256,
           let compact = records.distinctRows(
            limit: min(rowBudget, count / 2), includeKeys: frozenProjection != nil) {
            func project(_ input: PreparedRecordColumns) -> MLXArray {
                gelu(fields(input.materialized()).vectors)
            }
            let projection = frozenProjection?.project(
                rows: compact.rows, keys: compact.keys, originalToDistinct: compact.originalToDistinct, using: project)
                ?? (vectors: project(compact.rows), indices: compact.originalToDistinct)
            // Gather in FP32 so the VJP combines repeated-row gradients in FP32 too.
            let vectors = projection.vectors.asType(.float32)
            rows = { vectors.take(MLXArray(projection.indices[$0]), axis: 0) }
        } else if count <= rowBudget {
            let vectors = gelu(fields(records.materialized()).vectors)
            return poolRows(vectors, owners: prepared.fieldOwners, counts: prepared.fieldCounts)
        } else {
            rows = { gelu(self.fields(records.materialized(rows: $0)).vectors) }
        }
        if count <= rowBudget {
            return poolRows(rows(0..<count), owners: prepared.fieldOwners, counts: prepared.fieldCounts)
        }

        // Bound dense projection and gather while preserving one mean across a
        // token's complete set of fields, even when a token spans chunks.
        var sum = MLXArray.zeros([prepared.count, width], dtype: .float32)
        for start in stride(from: 0, to: count, by: rowBudget) {
            let range = start ..< min(start + rowBudget, count)
            sum = sum.at[MLXArray(prepared.fieldOwners[range])].add(rows(range).asType(.float32))
        }
        return sum / MLXArray(prepared.fieldCounts, [prepared.count, 1])
    }

    func prepareCombinedBatches(_ batches: [PreparedEntityTokens]) -> PreparedEntityGroups? {
        preparation.prepareCombinedBatches(batches)
    }

    func encodePreparedGroups(
        _ prepared: PreparedEntityGroups, frozenProjection: FrozenFieldProjection? = nil
    ) -> [MLXArray] {
        let embedded = encodePrepared(prepared.tokens, frozenProjection: frozenProjection)
        return prepared.groupCounts.count == 1 ? [embedded] : split(embedded, counts: prepared.groupCounts)
    }

    func encodePreparedBatches(
        _ batches: [PreparedEntityTokens], frozenProjection: FrozenFieldProjection? = nil
    ) -> [MLXArray] {
        guard let prepared = prepareCombinedBatches(batches) else { return [] }
        return encodePreparedGroups(prepared, frozenProjection: frozenProjection)
    }

    /// Flatten fresh requests before field traversal to assemble one batch directly.
    func encodeBatched(_ groups: [[ModelToken]]) throws -> [MLXArray] {
        guard !groups.isEmpty else { return [] }
        return split(try self(groups.flatMap { $0 }), counts: groups.map(\.count))
    }

    private func split(_ encoded: MLXArray, counts: [Int]) -> [MLXArray] {
        var start = 0
        return counts.map { count in
            defer { start += count }
            return encoded[start ..< (start + count)]
        }
    }
}

func poolRows(_ values: MLXArray, owners: [Int32], count: Int) -> MLXArray {
    var counts = Array(repeating: Float(0), count: count)
    for owner in owners { counts[Int(owner)] += 1 }
    return poolRows(values, owners: owners, counts: counts.map { max($0, 1) })
}

private func poolRows(_ values: MLXArray, owners: [Int32], counts: [Float]) -> MLXArray {
    // Accumulate means in FP32 so owners with more than 256 rows still count every row.
    let sum = MLXArray.zeros([counts.count, values.dim(-1)], dtype: .float32)
        .at[MLXArray(owners)].add(values.asType(.float32))
    return sum / MLXArray(counts, [counts.count, 1])
}
