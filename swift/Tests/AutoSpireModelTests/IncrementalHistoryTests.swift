import AutoSpireCore
import Foundation
import MLX
import XCTest

@testable import AutoSpireBridge
@testable import AutoSpireModel

final class IncrementalHistoryTests: XCTestCase {
    func testFloat32PositionsAndCausalMaskAcrossExtensions() throws {
        try Device.withDefaultDevice(.cpu) {
            let history = withRandomState(MLXRandom.RandomState(seed: 173)) {
                HistoryTransformer(width: 15, heads: 3, layers: 2, slots: 2)
            }
            try comparePrefixes(history, dtype: .float32, tolerance: 2e-5)
        }
    }

    func testBF16MetalHistoryAgreesWithFullPrefixes() throws {
        try Device.withDefaultDevice(.gpu) {
            let history = withRandomState(MLXRandom.RandomState(seed: 174)) {
                HistoryTransformer(width: 512, heads: 8, layers: 2, slots: 4, feedForwardWidth: 256)
            }
            try comparePrefixes(history, dtype: .bfloat16, tolerance: 0.008)
        }
    }

    func testGRUHistoryFP32CausalityGradientAndIncrementalParity() throws {
        try Device.withDefaultDevice(.cpu) {
            try compareGRUPrefixes(dtype: .float32, tolerance: 2e-5)
        }
    }

    func testGRUHistoryBF16CausalityGradientAndIncrementalParity() throws {
        try Device.withDefaultDevice(.gpu) {
            try compareGRUPrefixes(dtype: .bfloat16, tolerance: 0.008)
        }
    }

    func testFrozenProjectionWarmsWithinItsCapacityAndKeepsPolicyResultsSeparate() throws {
        try Device.withDefaultDevice(.cpu) {
            let preparation = try RecordPreparation<Float>(fields: [.numeric("value") { Double($0) }])
            let first = FrozenFieldProjection(rowLimit: 3, warmBatches: 2)
            let second = FrozenFieldProjection(rowLimit: 1, warmBatches: 1)
            var projected: [[Float]] = []

            func encode(_ values: [Float], with cache: FrozenFieldProjection, scale: Float = 1) throws -> [Float] {
                let rows = try XCTUnwrap(preparation.prepare(values).distinctRows(limit: values.count, includeKeys: true))
                let result = cache.project(rows: rows.rows, keys: rows.keys, originalToDistinct: rows.originalToDistinct) {
                    guard case let .numeric(fields) = $0.columns[0] else { fatalError("Expected numeric test columns") }
                    projected.append(fields)
                    return MLXArray(fields.map { $0 * scale }, [fields.count, 1])
                }
                return result.vectors.take(MLXArray(result.indices), axis: 0).asArray(Float.self)
            }

            XCTAssertEqual(try encode([1, 1, 2], with: first), [1, 1, 2])
            XCTAssertEqual(projected, [[1, 2]])
            XCTAssertEqual(try encode([2, 3, 4], with: first), [2, 3, 4])
            XCTAssertEqual(projected, [[1, 2], [1, 2, 3], [2, 3, 4]])
            XCTAssertEqual(try encode([3, 1, 3], with: first), [3, 1, 3])
            XCTAssertEqual(projected.count, 3)
            XCTAssertEqual(try encode([4, 2, 4], with: first), [4, 2, 4])
            XCTAssertEqual(projected.last, [4])
            XCTAssertEqual(try encode([9, 2, 8, 8], with: first), [9, 2, 8, 8])
            XCTAssertEqual(projected.last, [9, 2, 8])

            XCTAssertEqual(try encode([1], with: second, scale: 10), [10])
            XCTAssertEqual(try encode([1, 1], with: second, scale: 10), [10, 10])
            XCTAssertEqual(try encode([1, 1], with: first), [1, 1])
        }
    }

    func testEvictionFallbackAndSeparateFrozenPoliciesPreserveActionDistributions() throws {
        try Device.withDefaultDevice(.gpu) {
            let space = try ActionSpace(
                roots: [.finite(.endTurn), .composition(.pendingCards)],
                selections: [.pendingCards: CardSelection(
                    candidates: ["a", "b"], minimum: 0, maximum: 2, ordered: false, cancelable: true)])
            let choices: [CompleteAction] = [
                .endTurn, .cancel, .choose(selected: [], cards: nil), .choose(selected: ["a"], cards: nil),
                .choose(selected: ["b"], cards: nil), .choose(selected: ["a", "b"], cards: nil),
            ]
            let scenes = try (0...8).map { try selectionScene(hp: 36 - $0 * 2, block: $0 % 3) }
            let steps = try (0..<8).map { index in
                try PolicyTrainingStep(scene: scenes[index], after: scenes[index + 1], space: space,
                                       action: choices[index % choices.count])
            }
            let configuration = try SceneModelConfiguration(
                width: 64, heads: 1, historySlots: 2, historyLayers: 2, sceneLayers: 2, decoderLayers: 1,
                precision: .bfloat16)
            let vocabulary = EntityVocabulary(tokens: steps.flatMap(\.vocabularyTokens))
            let policy = try configuration.makePolicy(vocabulary: vocabulary, seed: 176)
            let memory = PolicyMemory(policy: policy)
            let otherRun = PolicyMemory(policy: policy)
            XCTAssertEqual(memory.cachedBytes, 0)
            XCTAssertEqual(try sum(abs(memory.read())).item(Float.self), 0)

            let prepared = try steps.map { try policy.encoder.prepare($0.historyTokens) }
            try memory.record(preparedHistory: Array(prepared[0..<3]))
            try otherRun.record(steps[0])
            let earlier = try memory.read()
            XCTAssertTrue(try memory.read() === earlier)
            XCTAssertEqual(memory.cachedBytes, memory.cacheBytesIfRead)
            try memory.record(preparedHistory: Array(prepared[3...]))
            XCTAssertEqual(memory.settledCount, 8)
            XCTAssertLessThan(memory.cachedBytes, memory.cacheBytesIfRead)

            let invalid = try policy.encoder.prepare([])
            XCTAssertThrowsError(try memory.record(preparedHistory: [prepared[0], invalid]))
            XCTAssertEqual(memory.settledCount, 8)

            func distribution(_ model: ScenePolicy, history: MLXArray) throws -> [Float] {
                let decision = try model.prepare(scene: scenes[8], space: space, history: history)
                return try choices.map { try model.logProbability(of: $0, in: decision).item(Float.self) }
            }
            func reference(_ model: ScenePolicy, count: Int) throws -> MLXArray {
                let steps = try model.historySteps(steps.prefix(count).map(\.historyTokens))
                return try model.history.read(steps)
            }
            let baseline = try distribution(policy, history: reference(policy, count: 8))
            let warm = try distribution(policy, history: memory.read())
            XCTAssertEqual(memory.cachedBytes, memory.cacheBytesIfRead)
            XCTAssertEqual(otherRun.settledCount, 1)
            assertNear(try otherRun.read(), try reference(policy, count: 1), tolerance: 0.008)
            memory.evictCache()
            XCTAssertEqual(memory.cachedBytes, 0)
            let fallback = try distribution(policy, history: memory.read(incremental: false))
            XCTAssertEqual(memory.cachedBytes, 0)
            let cold = try distribution(policy, history: memory.read())
            for measured in [warm, fallback, cold] {
                XCTAssertEqual(measured.map { exp(Double($0)) }.reduce(0, +), 1, accuracy: 1e-5)
                for (actual, expected) in zip(measured, baseline) {
                    XCTAssertEqual(actual, expected, accuracy: 0.005)
                }
            }

            let nextFrozen = try configuration.makePolicy(vocabulary: vocabulary, seed: 177)
            let nextMemory = PolicyMemory(policy: nextFrozen)
            XCTAssertEqual(nextMemory.cachedBytes, 0)
            try nextMemory.record(preparedHistory: prepared)
            let nextDistribution = try distribution(nextFrozen, history: nextMemory.read())
            let nextReference = try distribution(nextFrozen, history: reference(nextFrozen, count: 8))
            for (actual, expected) in zip(nextDistribution, nextReference) {
                XCTAssertEqual(actual, expected, accuracy: 0.005)
            }
            XCTAssertTrue(zip(nextDistribution, cold).contains { abs($0 - $1) > 0.005 })
        }
    }

    func testOnlineFieldBatchKeepsUnevenHistoryBoundToEachRequest() async throws {
        try await compareOnlineBatch(architecture: .transformer)
    }

    func testOnlineGRURecurrentCacheMatchesNoCacheWithUnevenPrefixes() async throws {
        try await compareOnlineBatch(architecture: .gru)
    }

    func testOnlineBF16GRURecurrentCacheMatchesNoCache() async throws {
        try await compareOnlineBatch(architecture: .gru, precision: .bfloat16)
    }

    private func compareOnlineBatch(
        architecture: HistoryArchitecture, precision: PolicyPrecision = .float32
    ) async throws {
        try await Device.withDefaultDevice(precision == .bfloat16 ? .gpu : .cpu) {
            let space = try ActionSpace(
                roots: [.finite(.endTurn), .composition(.pendingCards)],
                selections: [.pendingCards: CardSelection(
                    candidates: ["a", "b"], minimum: 0, maximum: 2, ordered: false, cancelable: true)])
            let evidence = ExecutionEvidence(archiveProgress: .unknown, disclosures: [], disclosureCoverage: .notProvided)
            func input(_ id: String, health: [Int]) throws -> PolicyInput {
                let snapshots = health.enumerated().map { revision, hp in
                    DecisionSnapshot(ref: DecisionRef(runID: id, revision: revision), nativeRevision: "\(id)-\(revision)",
                        catalogID: "catalog", publicationID: "publication", observation: selectionObservation(hp: hp, block: revision),
                        actions: space, cardRefScope: "combat_decision_v1")
                }
                var history = try PolicyHistory(initial: snapshots[0])
                for (before, after) in zip(snapshots, snapshots.dropFirst()) {
                    try history.apply(SessionResult(
                        submission: ActionSubmission(before: before.ref, requestID: after.nativeRevision, action: .endTurn),
                        status: .advanced, previousNativeRevision: before.nativeRevision,
                        next: after, evidence: evidence, substantive: true))
                }
                return try XCTUnwrap(history.policyInput())
            }
            let left = try input("left", health: [60, 39, 33])
            let recorded = try input("recorded", health: [20, 13])
            let cold = try input("cold", health: [44])
            let configuration = try SceneModelConfiguration(
                width: 16, heads: 2, historySlots: 2, historyLayers: 1, sceneLayers: 1, decoderLayers: 1,
                precision: precision, historyArchitecture: architecture)
            let model = try configuration.makePolicy(vocabulary: EntityVocabulary(tokens: []), seed: 178)
            let online = OnlineScenePolicy(model: model)
            let batch = try XCTUnwrap(online.collectorPolicy(id: "mixed", scheduling: .init(historyCacheBytes: 4096)).chooseBatch)
            let requests = [OnlinePolicyRequest(input: left, randomSeed: 29),
                            OnlinePolicyRequest(input: recorded, evaluating: .endTurn),
                            OnlinePolicyRequest(input: cold, randomSeed: 47)]
            let batched = try await batch(requests).map { try $0.get() }
            XCTAssertEqual(batched[1].action, .endTurn)
            let tolerance = precision == .bfloat16 ? 0.005 : 1e-5
            for (input, result) in zip([left, recorded, cold], batched) {
                let separate = try await online.logProbability(of: result.action, in: input)
                XCTAssertEqual(result.logProbability, Double(separate), accuracy: tolerance)
            }
            let cached = try await batch(Array(requests.reversed())).map { try $0.get() }
            for (first, second) in zip(batched, cached.reversed()) {
                XCTAssertEqual(first.action, second.action)
                XCTAssertEqual(first.logProbability, second.logProbability, accuracy: tolerance)
            }

            // Both rows add one settled step; only the left run already has temporal state.
            let next = [try input("left", health: [60, 39, 33, 24]), try input("cold", health: [44, 29])]
            let continued = try await batch(next.map { OnlinePolicyRequest(input: $0, evaluating: .endTurn) })
                .map { try $0.get() }
            for (input, result) in zip(next, continued) {
                let recomputed = try await online.logProbability(of: .endTurn, in: input)
                XCTAssertEqual(result.logProbability, Double(recomputed), accuracy: tolerance)
            }
        }
    }

    private func comparePrefixes(_ history: HistoryTransformer, dtype: DType, tolerance: Float) throws {
        let values: [Float] = (0 ..< 67 * history.width).map { index in
            sin(Float(index) * 0.073) + cos(Float(index) * 0.031)
        }
        let matrix = MLXArray(values, [67, history.width]).asType(dtype)
        let rows = unstacked(matrix, axis: 0)
        let positions = [1, 4, 5, 14, 65, 67]
        var cache: HistoryTransformer.CausalCache?
        var start = 0
        for end in positions {
            let advanced = history.extendCache(cache, with: rows[start..<end])
            XCTAssertEqual(advanced.count, end)
            XCTAssertEqual(advanced.latest.dtype, dtype)
            XCTAssertEqual(advanced.bytes, history.cacheBytes(count: end, dtype: dtype))
            guard case .transformer(let layers) = advanced.state else { return XCTFail("Expected Transformer cache") }
            XCTAssertTrue(layers.allSatisfy { $0.count == end })
            assertNear(advanced.latest, try history.read(matrix[0..<end]), tolerance: tolerance)
            cache = advanced
            start = end
        }
        let rebuilt = history.extendCache(nil, with: rows[...])
        assertNear(rebuilt.latest, try XCTUnwrap(cache).latest, tolerance: tolerance)
        assertNear(rebuilt.latest, try history.read(matrix), tolerance: tolerance)
    }

    private func compareGRUPrefixes(dtype: DType, tolerance: Float) throws {
        let width = 32
        let history = withRandomState(MLXRandom.RandomState(seed: 178)) {
            HistoryTransformer(width: width, heads: 2, layers: 2, slots: 2, architecture: .gru)
        }
        let parameterNames = Set(history.parameters().flattened().map(\.0))
        XCTAssertTrue(parameterNames.contains("gru.layers.0.Wx"))
        XCTAssertTrue(parameterNames.contains("gru.layers.1.Wh"))
        XCTAssertFalse(parameterNames.contains(where: { $0.hasPrefix("temporal.") }))
        let length = 8
        let input = MLXArray((0 ..< length * width).map { sin(Float($0) * 0.11) }, [length, width]).asType(dtype)
        let independent = 0.6 - input
        let prefix = 3
        let changedSuffix = concatenated([input[0 ..< prefix], independent[prefix...]], axis: 0)
        let empty = MLXArray.zeros([0, width], dtype: dtype)
        let packed = try history.readPacked([independent[0 ..< prefix], input, empty, changedSuffix])
        let dense = try history.readAll(input)
        XCTAssertEqual(dense.shape, [length + 1, 2, width])
        XCTAssertEqual(dense.dtype, dtype)
        assertNear(packed[0], try history.readAll(independent[0 ..< prefix]), tolerance: tolerance)
        assertNear(packed[1], dense, tolerance: tolerance)
        assertNear(packed[2][0], history.emptyHistory(dtype: dtype), tolerance: 0)
        assertNear(packed[3][0 ... prefix], dense[0 ... prefix], tolerance: tolerance)
        XCTAssertGreaterThan(max(abs(packed[3][length] - dense[length])).item(Float.self), 1e-3)

        let steps = unstacked(input, axis: 0)
        var cache: HistoryTransformer.CausalCache?
        var start = 0
        for end in [1, prefix, length] {
            let updated = history.extendCache(cache, with: steps[start ..< end])
            XCTAssertEqual(updated.count, end)
            XCTAssertEqual(updated.bytes, history.cacheBytes(count: 1, dtype: dtype))
            XCTAssertEqual(updated.bytes, history.cacheBytes(count: end, dtype: dtype))
            guard case .gru(let states) = updated.state else { return XCTFail("Expected GRU states") }
            XCTAssertEqual(states.map(\.shape), [[1, width], [1, width]])
            XCTAssertTrue(states.allSatisfy { $0.dtype == .float32 })
            assertNear(updated.latest, dense[end], tolerance: tolerance)
            assertNear(updated.latest, try history.read(input[0 ..< end]), tolerance: tolerance)
            cache = updated
            start = end
        }
        let gradient = grad { value in
            sum(try! history.read(value).asType(.float32))
        }(input)
        XCTAssertTrue(all(isFinite(gradient)).item(Bool.self))
        XCTAssertGreaterThan(max(abs(gradient[0])).item(Float.self), 1e-4)
    }

    private func assertNear(
        _ actual: MLXArray, _ expected: MLXArray, tolerance: Float, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, file: file, line: line)
        let error = max(abs(actual.asType(.float32) - expected.asType(.float32))).item(Float.self)
        XCTAssertLessThanOrEqual(error, tolerance, file: file, line: line)
    }

    private func selectionScene(hp: Int, block: Int) throws -> SceneRecords {
        try SceneRecords(observation: selectionObservation(hp: hp, block: block))
    }

    private func selectionObservation(hp: Int, block: Int) -> JSONValue {
        let hand: [JSONValue] = ["a", "b"].map { key in
            .object(["key": .string(key), "zone": .string("hand"), "definition": .string("CARD.\(key)")])
        }
        return .object([
            "player": .object(["hp": known(.number(Double(hp))), "block": known(.number(Double(block))),
                               "combat": known(.object(["hand": known(.array(hand))]))]),
            "scene": .object(["type": .string("card_select")]),
        ])
    }
}
