import AutoSpireCore
@testable import AutoSpireModel
import Foundation
import MLX
import MLXNN
import Testing

@Suite struct EntityTokenEncoderTests {
    @Test func declaredScalarStatesUseOneFieldAddress() throws {
        let examples: [(JSONValue, String?, Double?)] = [
            (known(.number(0)), nil, 0),
            (known(.bool(false)), "false", nil),
            (known(.null), "null", nil),
            (state("unknown"), "state:unknown", nil),
            (state("not_applicable"), "state:not_applicable", nil),
            (state("not_provided"), "state:not_provided", nil),
            (known(.object(["kind": .string("integer"), "value": .number(7)])),
             "number:integer", Foundation.asinh(7.0)),
            (known(.object(["kind": .string("decimal"), "value": .string("-0.125")])),
             "number:decimal", Foundation.asinh(-0.125)),
        ]
        for (value, category, number) in examples {
            let encoded = features(in: token("creature", ["field": value])).filter { !$0.field.path.isEmpty }
            #expect(encoded.count == 1)
            let feature = try #require(encoded.first)
            #expect(feature.field.path == ["field"])
            #expect(feature.category == category)
            #expect(feature.number == number)
        }
        #expect(features(in: token("creature", [:])).allSatisfy { $0.field.path.isEmpty })
    }

    @Test func availabilityCategoriesRemainDistinctOutsideTheFittedSample() throws {
        try Device.withDefaultDevice(.cpu) {
            let training = [
                token("creature", ["hp": known(.number(0)), "block": known(.number(16))]),
                token("creature", ["hp": known(.number(16)), "block": known(.number(0))]),
            ]
            let encoder = try EntityTokenEncoder(vocabulary: EntityVocabulary(tokens: training), width: 12)
            let observed = [
                token("creature", [:]),
                token("creature", ["hp": known(.number(0))]),
                token("creature", ["hp": known(.bool(false))]),
                token("creature", ["hp": known(.null)]),
                token("creature", ["hp": state("unknown")]),
                token("creature", ["hp": state("not_applicable")]),
                token("creature", ["hp": state("not_provided")]),
            ]
            let vectors = try encoder(observed + training)
            for index in 0..<observed.count {
                for earlier in 0..<index {
                    #expect(max(abs(vectors[index] - vectors[earlier])).item(Float.self) > 1e-6)
                }
            }
            #expect(max(abs(vectors[observed.count] - vectors[observed.count + 1])).item(Float.self) > 1e-6)
        }
    }

    @Test func compoundFieldStructureAndBaseFieldsSurviveRoleAttachment() {
        let record = EntityRecord(kind: "card", fields: [
            "effects": known(.array([.object(["amount": known(.number(9))]), .object(["amount": known(.number(2))])])),
            "source": .object(["state": .string("unknown"), "name": .string("ordinary record")]),
        ])
        let base = features(in: ModelToken(record))
        let attached = features(in: ModelToken(components: [TokenComponent(record, role: "target")]))
        #expect(base.map(\.field) == attached.map(\.field))
        #expect(base.map(\.category) == attached.map(\.category))
        #expect(base.map(\.number) == attached.map(\.number))
        #expect(attached.allSatisfy { $0.role == "target" })
        #expect(base.contains { $0.field.path == ["source", "name"] })
        #expect(base.contains { $0.field.path == ["effects", "value", "0", "amount"] })
        #expect(base.contains { $0.field.path == ["effects", "value", "1", "amount"] })
    }

    @Test func packedFieldsUseExactAddressesBeforeDeclaredFallbacks() throws {
        let vocabulary = try JSONDecoder().decode(EntityVocabulary.self, from: Data("""
        {
          "fields": [
            {"kind": "", "path": ["[]"]},
            {"kind": "", "path": ["effects"]},
            {"kind": "", "path": ["amount"]},
            {"kind": "card", "path": []},
            {"kind": "card", "path": ["effects", "value", "0", "amount"]}
          ],
          "categories": [], "definitions": [], "mechanismTagNames": [], "tagIDsByDefinition": {}
        }
        """.utf8))
        let effects: JSONValue = .array([
            .object(["amount": known(.object(["kind": .string("decimal"), "value": .string("-0")]))]),
            .object(["amount": .number(3)]),
        ])
        let preparer = try EntityTokenPreparation(vocabulary: vocabulary)
        let columns = try preparer.prepare([token("card", ["effects": known(effects)])]).records.columns
        #expect(columns[0] == .categorical([4, 2, 0, 0, 1, 5, 1, 3]))
        #expect(columns[2] == .categorical([0, 0, 2, 2, 2, 2, 2, 2]))
        let position = Float(Foundation.asinh(1.0))
        #expect(columns[3] == .numeric([0, 0, 0, 0, 0, 0, position, position]))
        guard case .numeric(let values) = columns[7] else {
            Issue.record("Expected packed numeric values")
            return
        }
        #expect(values[5].bitPattern == Float(-0.0).bitPattern)
    }

    @Test func publishedDefinitionsHaveStableTrainableRowsBeforeFirstObservation() throws {
        try Device.withDefaultDevice(.cpu) {
            let vocabulary = EntityVocabulary(
                definitionCatalogID: String(repeating: "a", count: 64),
                definitionIDs: ["CARD.UNPLAYED", "CARD.STARTER"], catalogCategories: [])
            #expect(vocabulary.definitions == ["CARD.STARTER": 1, "CARD.UNPLAYED": 2])
            let restored = try JSONDecoder().decode(EntityVocabulary.self, from: JSONEncoder().encode(vocabulary))
            #expect(restored == vocabulary)
            let encoder = try EntityTokenEncoder(vocabulary: restored, width: 12)
            func card(_ definition: String, key: String) -> ModelToken {
                token("card", [
                    "key": .string(key),
                    "description": .object(["definition": known(.string(definition))]),
                    "zone": .string("hand"),
                ])
            }

            let card1 = card("CARD.UNPLAYED", key: "hand-1")
            let card2 = card("CARD.UNPLAYED", key: "hand-2")
            let other = card("CARD.STARTER", key: "hand-1")
            #expect(features(in: card1).compactMap(\.definitionID) == ["CARD.UNPLAYED"])
            #expect(features(in: card1).allSatisfy { $0.field.path != ["key"] })
            let output = try encoder([card1, card2, other])
            #expect(output[0].asArray(Float.self) == output[1].asArray(Float.self))
            #expect(max(abs(output[0] - output[2])).item(Float.self) > 1e-6)

            let prompt = token("selection", ["source": known(.string("CARD.UNPLAYED"))])
            var encodingError: (any Error)?
            let gradient = valueAndGrad(model: encoder) { (model, _: [MLXArray]) -> [MLXArray] in
                do {
                    return [try model([prompt]).sum()]
                } catch {
                    encodingError = error
                    return [MLXArray(Float(0))]
                }
            }
            let (_, gradients) = gradient(encoder, [])
            if let encodingError { throw encodingError }
            let table = try #require(gradients.flattened().first { $0.1.shape == [3, 12] }?.1)
            #expect(abs(table[2]).sum().item(Float.self) > 0)
            #expect(abs(table[1]).sum().item(Float.self) == 0)
        }
    }

    @Test(arguments: [DType.float32, .bfloat16])
    func mechanismTagRowsAverageUniqueTagsAndTrain(computeDType: DType) throws {
        try Device.withDefaultDevice(.cpu) {
            let vocabulary = EntityVocabulary(
                definitionCatalogID: String(repeating: "a", count: 64),
                definitionIDs: ["CARD.TAGGED", "CARD.PERMUTED", "CARD.UNTAGGED"], catalogCategories: [],
                acceptedTags: ["attack", "defend"], tagsByDefinition: [
                    "CARD.TAGGED": ["attack", "defend"],
                    "CARD.PERMUTED": ["defend", "attack", "defend"],
                ])
            let restored = try JSONDecoder().decode(EntityVocabulary.self, from: JSONEncoder().encode(vocabulary))
            #expect(restored == vocabulary)
            let encoder = try EntityTokenEncoder(vocabulary: restored, width: 4, computeDType: computeDType)
            let cards = ["CARD.TAGGED", "CARD.PERMUTED", "CARD.UNTAGGED", "CARD.UNKNOWN"].map {
                ModelToken(cardRecord(definition: $0))
            }
            let offsets = try tagOffsets(encoder, tokens: cards, weights: mechanismWeights())
            #expect(offsets.dtype == computeDType)
            #expect(try encoder([]).dtype == computeDType)
            let expected = MLXArray([Float(6), 8, 10, 12])
            let tolerance: Float = computeDType == .bfloat16 ? 0.0625 : 1e-5
            #expect(max(abs(offsets[0] - expected)).item(Float.self) <= tolerance)
            #expect(max(abs(offsets[1] - expected)).item(Float.self) <= tolerance)
            #expect(offsets[2].asArray(Float.self) == [0, 0, 0, 0])
            #expect(offsets[3].asArray(Float.self) == [0, 0, 0, 0])

            var encodingError: (any Error)?
            let gradient = valueAndGrad(model: encoder) { (model, _: [MLXArray]) -> [MLXArray] in
                do {
                    return [try model([cards[1], cards[2], cards[3]]).sum()]
                } catch {
                    encodingError = error
                    return [MLXArray(Float(0))]
                }
            }
            let (_, gradients) = gradient(encoder, [])
            if let encodingError { throw encodingError }
            let table = try #require(gradients.flattened().first { $0.0 == "mechanismTags.weight" }?.1)
            #expect(table.dtype == .float32)
            #expect(table[0].asArray(Float.self) == [0, 0, 0, 0])
            #expect(table[1].asArray(Float.self) == [0.5, 0.5, 0.5, 0.5])
            #expect(table[2].asArray(Float.self) == [0.5, 0.5, 0.5, 0.5])
        }
    }

    @Test func bf16PoolingCountsEveryOwnedRow() {
        Device.withDefaultDevice(.cpu) {
            let values = Array(repeating: Float(1), count: 256) + Array(repeating: Float(0), count: 44)
            let rows = MLXArray(values, [300, 1]).asType(.bfloat16)
            let pooled = poolRows(rows, owners: Array(repeating: 0, count: 300), count: 2)
            #expect(pooled.asArray(Float.self) == [Float(256) / 300, 0])
        }
    }

    @Test func distinctFieldRowsPreserveMissingValuesAndNumericBits() throws {
        let packed = PreparedRecordColumns(
            columns: [.numeric([0, 0, 0, -0.0, 0]), .categorical([0, 0, 0, 0, 1])],
            present: [true, true, false, true, true, true, true, true, true, true],
            recordCount: 5, layout: [.init(name: "number", cardinality: nil), .init(name: "category", cardinality: 2)])
        #expect(packed.distinctRows(limit: 3) == nil)
        let compact = try #require(packed.distinctRows(limit: 4))
        #expect(compact.rows.recordCount == 4)
        #expect(compact.originalToDistinct == [0, 1, 0, 2, 3])
        #expect(compact.rows.present == [true, true, false, true, true, true, true, true])
        guard case .numeric(let numbers) = compact.rows.columns[0] else {
            Issue.record("Expected compact numeric column")
            return
        }
        #expect(numbers.map(\.bitPattern) == [Float(0).bitPattern, Float(0).bitPattern, Float(-0.0).bitPattern, Float(0).bitPattern])
    }

    @Test func bf16DistinctRowsPreserveFieldGradients() throws {
        try Device.withDefaultDevice(.cpu) {
            let inputs = [
                token("creature", ["hp": known(.number(0)), "block": known(.number(16))]),
                token("creature", ["hp": state("unknown"), "block": known(.number(8))]),
            ]
            let encoder = try EntityTokenEncoder(
                vocabulary: EntityVocabulary(tokens: inputs), width: 8, computeDType: .bfloat16)
            let small = try encoder.prepare(inputs)
            let batch = try #require(encoder.prepareCombinedBatches(Array(repeating: small, count: 128))).tokens
            #expect(batch.recordCount >= 256)
            #expect(batch.records.distinctRows(limit: batch.recordCount / 2)?.rows == small.records.distinctRows(limit: 32)?.rows)

            func differentiate(_ input: PreparedEntityTokens) -> ModuleParameters {
                let transform = valueAndGrad(model: encoder) { (model, _: [MLXArray]) in
                    [mean(model.encodePrepared(input).asType(.float32))]
                }
                return transform(encoder, []).1
            }
            let reference = try #require(differentiate(small)["fields"])
            let optimized = try #require(differentiate(batch)["fields"])
            let gradients = Dictionary(uniqueKeysWithValues: optimized.flattened())
            #expect(gradients.count == reference.flattened().count)
            #expect(gradients.values.contains { abs($0).sum().item(Float.self) > 0 })
            for (name, expected) in reference.flattened() {
                let actual = try #require(gradients[name])
                #expect(allClose(actual, expected, rtol: 0.04, atol: 0.005).item(Bool.self))
            }
        }
    }

    @Test(arguments: [DType.float32, .bfloat16])
    func preparedGroupsPreserveOffsetsAndReadCurrentWeights(computeDType: DType) throws {
        try Device.withDefaultDevice(.cpu) {
            let vocabulary = EntityVocabulary(
                definitionCatalogID: String(repeating: "a", count: 64),
                definitionIDs: ["CARD.FIRST", "CARD.SECOND"], catalogCategories: [],
                acceptedTags: ["attack", "defend"], tagsByDefinition: [
                    "CARD.FIRST": ["attack", "defend"],
                    "CARD.SECOND": ["defend"],
                ])
            let encoder = try EntityTokenEncoder(vocabulary: vocabulary, width: 4, computeDType: computeDType)
            let first = cardRecord(definition: "CARD.FIRST")
            let second = cardRecord(definition: "CARD.SECOND")
            let compound = ModelToken(components: [
                TokenComponent(first, role: "source"), TokenComponent(second, role: "target"),
            ])
            let groups: [[ModelToken]] = [
                [], [ModelToken(first), token("creature", ["hp": state("unknown")])],
                [], [compound, ModelToken(second)], [],
            ]
            let prepared = try groups.map { try encoder.prepare($0) }
            #expect(prepared.map(\.count) == groups.map(\.count))
            let sameVocabulary = try EntityTokenEncoder(vocabulary: vocabulary, width: 4, computeDType: computeDType)
            sameVocabulary.update(parameters: encoder.parameters())

            let separate = try groups.map { try encoder($0) }
            let assembled = encoder.encodePreparedBatches(prepared)
            let fresh = try encoder.encodeBatched(groups)
            let equivalent = sameVocabulary.encodePreparedBatches(prepared)
            for index in groups.indices {
                #expect(assembled[index].shape == [groups[index].count, 4])
                #expect(assembled[index].dtype == computeDType)
                for output in [assembled[index], fresh[index], equivalent[index]] {
                    #expect(allClose(output, separate[index], rtol: 0.01, atol: 0.005).item(Bool.self))
                }
            }

            let old = assembled[3]
            eval(old)
            let weights = try #require(encoder.parameters().flattened().first { $0.0 == "mechanismTags.weight" }?.1)
            encoder.update(parameters: .unflattened([
                "mechanismTags.weight": weights + 3,
            ]))
            let current = encoder.encodePreparedBatches(prepared)[3]
            // The two tagged components contribute two independently averaged offsets.
            #expect(allClose(current[0] - old[0], MLXArray.ones([4]) * 6, rtol: 0.015, atol: 0.02).item(Bool.self))
        }
    }

    @Test func projectionChunksKeepOneMeanAcrossEachToken() throws {
        try Device.withDefaultDevice(.cpu) {
            let vocabulary = EntityVocabulary(
                definitionCatalogID: String(repeating: "a", count: 64), definitionIDs: [], catalogCategories: [])
            let encoder = try EntityTokenEncoder(vocabulary: vocabulary, width: 4)
            let values: [JSONValue] = (0 ..< 8_300).map { .number(Double($0 % 13)) }
            let first = token("history", ["values": .array(values)])
            let second = token("history", ["values": .array(values.reversed())])
            let expected = try [encoder([first]), encoder([second])]
            let actual = try encoder.encodeBatched([[first], [second]])
            for index in expected.indices {
                #expect(allClose(actual[index], expected[index], rtol: 1e-4, atol: 1e-5).item(Bool.self))
            }
        }
    }

    @Test func mechanismTagsFollowOwningEntityThroughActionAndHistoryRoles() throws {
        try Device.withDefaultDevice(.cpu) {
            let vocabulary = EntityVocabulary(
                definitionCatalogID: String(repeating: "a", count: 64),
                definitionIDs: ["CARD.TAGGED", "POTION.TAGGED"], catalogCategories: [],
                acceptedTags: ["attack", "defend"], tagsByDefinition: [
                    "CARD.TAGGED": ["attack"], "POTION.TAGGED": ["defend"],
                ])
            let encoder = try EntityTokenEncoder(vocabulary: vocabulary, width: 4)
            let location: JSONValue = .object([
                "entity_type": .string("card"), "collection": .string("scene.cards"),
                "definition": known(.string("CARD.TAGGED")),
            ])
            let reference = token("scene_entry", [
                "kind": .string("card"), "card": .object(["kind": .string("reference"), "location": location]),
            ])
            let potion = token("potion_slot", [
                "definition": known(.string("POTION.TAGGED")), "location": location,
            ])
            let card = cardRecord(definition: "CARD.TAGGED")
            let action = ModelToken(components: [
                TokenComponent(EntityRecord(kind: "action_token", fields: [
                    "kind": .string("object"), "role": .string("source"),
                ])), TokenComponent(card, role: "source"),
            ])
            let history = ModelToken(components: [
                TokenComponent(EntityRecord(kind: "difference.replace", fields: ["collection": .string("hand")])),
                TokenComponent(card, role: "after"),
            ])
            let offsets = try tagOffsets(
                encoder, tokens: [reference, potion, ModelToken(card), action, history], weights: mechanismWeights())
            #expect(offsets[0].asArray(Float.self) == [0, 0, 0, 0])
            #expect(max(abs(offsets[1] - MLXArray([Float(10), 12, 14, 16]))).item(Float.self) < 1e-5)
            let expected = MLXArray([Float(2), 4, 6, 8])
            for index in 2..<5 {
                #expect(max(abs(offsets[index] - expected)).item(Float.self) < 1e-5)
            }
        }
    }

    private func cardRecord(definition: String) -> EntityRecord {
        EntityRecord(kind: "card", fields: [
            "description": .object(["definition": known(.string(definition))]),
            "zone": .string("hand"),
        ])
    }

    private func mechanismWeights() -> MLXArray {
        // A nonzero fallback row makes accidental use of an unavailable tag visible.
        MLXArray([Float(30), 40, 50, 60, 2, 4, 6, 8, 10, 12, 14, 16], [3, 4])
    }

    private func tagOffsets(_ encoder: EntityTokenEncoder, tokens: [ModelToken], weights: MLXArray) throws -> MLXArray {
        encoder.update(parameters: .unflattened(["mechanismTags.weight": MLXArray.zeros(weights.shape)]))
        let baseline = try encoder(tokens)
        eval(baseline)
        encoder.update(parameters: .unflattened(["mechanismTags.weight": weights]))
        return try encoder(tokens) - baseline
    }

    private func token(_ kind: String, _ fields: [String: JSONValue]) -> ModelToken {
        ModelToken(EntityRecord(kind: kind, fields: fields))
    }

    private func state(_ name: String) -> JSONValue {
        .object(["state": .string(name)])
    }
}
