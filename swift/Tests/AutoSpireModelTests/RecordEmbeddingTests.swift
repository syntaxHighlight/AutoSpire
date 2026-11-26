import AutoSpireModel
import MLX
import MLXNN
import Testing

@Suite(.serialized)
struct RecordEmbeddingTests {
    private struct Counter {
        let count: Double?
        let enabled: Bool?
        let kind: Int?
    }

    @Test(arguments: [DType.float32, .bfloat16])
    func orderedFieldsAndSparseRecords(computeDType: DType) throws {
        try Device.withDefaultDevice(.cpu) {
            let encoder = try RecordEmbedding<Counter>(
                fields: [
                    .numeric("count") { $0.count },
                    .boolean("enabled") { $0.enabled },
                    .numeric("derived") { $0.count.map { $0 * 2 } },
                ],
                dimension: 4, computeDType: computeDType)
            let batch = try encoder.pack([
                Counter(count: 3, enabled: true, kind: nil),
                Counter(count: 0, enabled: false, kind: nil),
                Counter(count: nil, enabled: nil, kind: nil),
            ])
            #expect(batch.columns.map(\.dtype) == [.float32, .int32, .float32])
            #expect(batch.columns[0].asArray(Float.self) == [3, 0, 0])
            #expect(batch.columns[1].asArray(Int32.self) == [1, 0, 0])
            #expect(batch.columns[2].asArray(Float.self) == [6, 0, 0])
            #expect(
                batch.present.asArray(Bool.self) == [
                    true, true, true, true, true, true, false, false, false,
                ])

            let embedded = encoder(batch)
            #expect(embedded.vectors.shape == [3, 4])
            #expect(embedded.fields.shape == [3, 3, 4])
            #expect(embedded.present.shape == [3, 3])
            #expect(embedded.vectors.dtype == computeDType)
            #expect(embedded.fields.dtype == computeDType)
            #expect(embedded.present.dtype == .bool)
            #expect(embedded.fields.asArray(Float.self).suffix(12).allSatisfy { $0 == 0 })

            let empty = encoder(try encoder.pack([]))
            eval(empty.vectors, empty.fields)
            #expect(empty.vectors.shape == [0, 4])
            #expect(empty.vectors.dtype == computeDType)
            #expect(empty.fields.shape == [0, 3, 4])
            #expect(empty.present.shape == [0, 3])
        }
    }

    @Test(arguments: [DType.float32, .bfloat16])
    func maskedPlaceholdersHaveNoGradient(computeDType: DType) throws {
        try Device.withDefaultDevice(.cpu) {
            let encoder = try RecordEmbedding<Counter>(
                fields: [
                    .categorical("kind", cardinality: 3) { $0.kind },
                    .numeric("count") { $0.count },
                ],
                dimension: 2, computeDType: computeDType)
            encoder.update(parameters: .unflattened(["projection.weight": MLXArray.ones([2, 6])]))
            let batch = try encoder.pack([
                Counter(count: 2, enabled: nil, kind: 1),
                Counter(count: nil, enabled: nil, kind: nil),
                Counter(count: nil, enabled: nil, kind: 1),
            ])
            let calculate = valueAndGrad(model: encoder) { (model, arguments: RecordBatch) in
                [model(arguments).vectors.sum()]
            }

            let (_, gradients) = calculate(encoder, batch)
            let parameters = Dictionary(uniqueKeysWithValues: gradients.flattened())
            #expect(encoder.parameters().flattened().allSatisfy { $0.1.dtype == .float32 })
            #expect(parameters.values.allSatisfy { $0.dtype == .float32 })
            let embedding = try #require(parameters["encoders.0.weight"])
            let linear = try #require(parameters["encoders.1.weight"])
            let bias = try #require(parameters["encoders.1.bias"])
            #expect(embedding.asArray(Float.self) == [0, 0, 4, 4, 0, 0])
            #expect(linear.asArray(Float.self) == [4, 4])
            #expect(bias.asArray(Float.self) == [2, 2])
        }
    }

    @Test func invalidNumericAndCategoricalInputsFailAtTheirField() throws {
        try Device.withDefaultDevice(.cpu) {
            let encoder = try RecordEmbedding<Counter>(
                fields: [
                    .numeric("count") { $0.count },
                    .categorical("kind", cardinality: 2) { $0.kind },
                ],
                dimension: 4)
            for value in [Double.nan, .infinity, Double(Float.greatestFiniteMagnitude).nextUp] {
                #expect(throws: RecordEmbeddingError.invalidNumber(field: "count", row: 0)) {
                    _ = try encoder.pack([Counter(count: value, enabled: nil, kind: 0)])
                }
            }
            for id in [-1, 2] {
                #expect(
                    throws: RecordEmbeddingError.invalidCategory(
                        field: "kind", row: 1, id: id, cardinality: 2)
                ) {
                    _ = try encoder.pack([
                        Counter(count: 0, enabled: nil, kind: 0),
                        Counter(count: 0, enabled: nil, kind: id),
                    ])
                }
            }
        }
    }
}
