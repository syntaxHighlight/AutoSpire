import MLX
import MLXNN

public enum RecordEmbeddingError: Error, Equatable {
    case emptyLayout
    case duplicateField(String)
    case invalidDimension(Int)
    case invalidComputeDType(DType)
    case invalidCardinality(field: String, cardinality: Int)
    case invalidNumber(field: String, row: Int)
    case invalidCategory(field: String, row: Int, id: Int, cardinality: Int)
}

/// Packed columns can be reused by encoders with the same ordered layout.
public struct RecordBatch {
    /// One Float32 or Int32 vector per field.
    public let columns: [MLXArray]
    /// Boolean array with shape `[records, fields]`.
    public let present: MLXArray
    public let recordCount: Int
    fileprivate let layout: [FieldLayout]
}

private extension PreparedRecordColumns.Column {
    var array: MLXArray {
        switch self {
        case .numeric(let values): MLXArray(values)
        case .categorical(let indices): MLXArray(indices)
        }
    }

    func array(rows: Range<Int>) -> MLXArray {
        switch self {
        case .numeric(let values): MLXArray(values[rows])
        case .categorical(let indices): MLXArray(indices[rows])
        }
    }
}

extension PreparedRecordColumns {
    func materialized() -> RecordBatch {
        RecordBatch(
            columns: columns.map(\.array),
            present: MLXArray(present, [recordCount, layout.count]),
            recordCount: recordCount,
            layout: layout)
    }

    func materialized(rows: Range<Int>) -> RecordBatch {
        let fields = layout.count
        return RecordBatch(
            columns: columns.map { $0.array(rows: rows) },
            present: MLXArray(present[(rows.lowerBound * fields) ..< (rows.upperBound * fields)], [rows.count, fields]),
            recordCount: rows.count,
            layout: layout)
    }
}

public struct EmbeddedRecords {
    /// Shape `[records, dimension]`.
    public let vectors: MLXArray
    /// Shape `[records, fields, dimension]`. Missing field embeddings are zero.
    public let fields: MLXArray
    /// Shape `[records, fields]`.
    public let present: MLXArray
}

/// Trainable scalar field encoders and a projection from ordered fields to a record vector.
public final class RecordEmbedding<Record>: Module {
    public let dimension: Int
    private let computeDType: DType
    private let preparation: RecordPreparation<Record>
    private var layout: [FieldLayout] { preparation.layout }
    private let encoders: [any UnaryLayer]
    private let projection: Linear

    public convenience init(fields: [RecordField<Record>], dimension: Int, computeDType: DType = .float32) throws {
        try self.init(preparation: RecordPreparation(fields: fields), dimension: dimension, computeDType: computeDType)
    }

    init(preparation: RecordPreparation<Record>, dimension: Int, computeDType: DType) throws {
        let layout = preparation.layout
        guard dimension > 0 else { throw RecordEmbeddingError.invalidDimension(dimension) }
        guard computeDType == .float32 || computeDType == .bfloat16 else {
            throw RecordEmbeddingError.invalidComputeDType(computeDType)
        }
        let (width, overflow) = dimension.addingReportingOverflow(1)
        let (projectionWidth, projectionOverflow) = layout.count.multipliedReportingOverflow(
            by: width)
        guard !overflow, !projectionOverflow, projectionWidth <= Int32.max else {
            throw RecordEmbeddingError.invalidDimension(dimension)
        }

        self.dimension = dimension
        self.computeDType = computeDType
        self.preparation = preparation
        self.encoders = layout.map { field -> any UnaryLayer in
            if let cardinality = field.cardinality {
                return Embedding(embeddingCount: cardinality, dimensions: dimension)
            }
            return Linear(1, dimension)
        }
        self.projection = Linear(projectionWidth, dimension)
        super.init()
    }

    /// Read and validate the host records without evaluating any trainable layer.
    public func pack(_ records: [Record]) throws -> RecordBatch {
        try preparation.prepare(records).materialized()
    }

    public func callAsFunction(_ batch: RecordBatch) -> EmbeddedRecords {
        precondition(batch.layout == layout, "prepacked record layout does not match the encoder")
        // Cast each block before allocating the wider record tensor.
        let encoded = encoders.enumerated().map { fieldIndex, encoder in
            let column = batch.columns[fieldIndex]
            let input = layout[fieldIndex].cardinality == nil ? column.expandedDimensions(axis: 1) : column
            return encoder(input).asType(computeDType)
        }
        let fields = stacked(encoded, axis: 1)
        let masked = which(batch.present.expandedDimensions(axis: -1), fields, MLXArray.zeros([], dtype: computeDType))
        let dense = masked.reshaped(batch.recordCount, layout.count * dimension)
        let vectors = policyLinear(projection, concatenated([dense, batch.present.asType(computeDType)], axis: 1))
        return EmbeddedRecords(vectors: vectors, fields: masked, present: batch.present)
    }
}
