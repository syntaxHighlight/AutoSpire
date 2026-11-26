@testable import AutoSpireModel
import AutoSpireCore
import MLX
import MLXNN
import XCTest

final class TransformerTests: XCTestCase {
    private let width = 8
    private let slots = 3

    func testHistoryPoolsActionOnlyAndUnequalRecordCounts() throws {
        try Device.withDefaultDevice(.cpu) {
            let history = HistoryTransformer(width: width, heads: 2, layers: 1, slots: slots)
            let actionOnly = tokens(rows: 1, offset: 0.5)
            let changes = tokens(rows: 4, offset: 1.5)
            let batch = try history.encodeSteps([actionOnly, changes])

            XCTAssertEqual(batch.shape, [2, width])
            assertClose(batch[0], try history.encodeStep(actionOnly))
            assertClose(batch[1], try history.encodeStep(changes))
            XCTAssertEqual(try history.encodeSteps([]).shape, [0, width])
            XCTAssertThrowsError(try history.encodeStep(MLXArray.zeros([0, width])))
        }
    }

    func testHistoryCausalPrefixAndOpeningReadout() throws {
        try Device.withDefaultDevice(.cpu) {
            let history = HistoryTransformer(width: width, heads: 2, layers: 2, slots: slots)
            let steps = try history.encodeSteps([
                tokens(rows: 1, offset: 0.25), tokens(rows: 5, offset: 1.25),
                tokens(rows: 3, offset: 2.25), tokens(rows: 4, offset: 3.25),
            ])
            let readouts = try history.readAll(steps)
            XCTAssertEqual(readouts.shape, [5, slots, width])
            assertClose(readouts[0], MLXArray.zeros([slots, width]))
            for settledCount in 0 ... steps.dim(0) {
                let prefix = steps[0 ..< settledCount]
                assertClose(readouts[settledCount], try history.read(prefix))
            }

            // Replacing the future changes its readout, and cannot change an
            // earlier decision's full-trajectory readout.
            let changed = concatenated([steps[0 ..< 2], tokens(rows: 2, offset: 10)], axis: 0)
            let changedReadouts = try history.readAll(changed)
            assertClose(readouts[0 ..< 3], changedReadouts[0 ..< 3])
            XCTAssertFalse(allClose(readouts[4], changedReadouts[4]).item(Bool.self))
        }
    }

    func testHistoryBucketsPreserveIndependentStepsAndGradients() throws {
        try Device.withDefaultDevice(.cpu) {
            let history = HistoryTransformer(width: width, heads: 2, layers: 1, slots: slots)
            let lengths = [4, 1, 3, 33, 4, 2, 5, 8, 33]
            let inputs = lengths.enumerated().map { index, count in
                tokens(rows: count, offset: Float(index) / 4).asType(.bfloat16)
            }
            let baseline = history.poolingMetrics(lengths: lengths, dtype: .bfloat16, strategy: .baseline)
            let bucketed = history.poolingMetrics(lengths: lengths, dtype: .bfloat16, strategy: .bucketed)
            XCTAssertEqual(baseline.groups, 7)
            XCTAssertEqual(bucketed.groups, 5)
            XCTAssertEqual(bucketed.paddedRecords, 97)
            XCTAssertEqual(bucketed.projectedRecords, 93)
            let longTail = history.poolingMetrics(lengths: [4_097, 5, 4_098, 7, 128],
                                                   dtype: .bfloat16, strategy: .bucketed)
            XCTAssertEqual(longTail.groups, 4)
            XCTAssertEqual(longTail.maxBucketLength, 4_098)

            let reference = try history.encodeSteps(inputs)
            let candidate = try history.encodeSteps(inputs, strategy: .bucketed)
            XCTAssertEqual(candidate.shape, [inputs.count, width])
            XCTAssertTrue(allClose(candidate, reference, rtol: 0.02, atol: 0.004).item(Bool.self))

            func gradients(_ strategy: HistoryPoolingStrategy) throws -> [String: MLXArray] {
                var encodingError: (any Error)?
                let transform = valueAndGrad(model: history) { (model, values: [MLXArray]) -> [MLXArray] in
                    do {
                        let encoded = try model.encodeSteps(values, strategy: strategy).asType(.float32)
                        return [square(encoded).mean()]
                    } catch {
                        encodingError = error
                        return [MLXArray(Float(0))]
                    }
                }
                let (_, gradients) = transform(history, inputs)
                if let encodingError { throw encodingError }
                return Dictionary(uniqueKeysWithValues: gradients.flattened())
            }
            let expectedGradients = try gradients(.baseline)
            let actualGradients = try gradients(.bucketed)
            for (name, expected) in expectedGradients {
                let actual = try XCTUnwrap(actualGradients[name])
                XCTAssertTrue(allClose(actual, expected, rtol: 0.04, atol: 0.004).item(Bool.self), name)
            }
        }
    }

    func testHistoryPackedEpisodesDoNotSharePositionsOrPadding() throws {
        try Device.withDefaultDevice(.cpu) {
            let history = HistoryTransformer(width: width, heads: 2, layers: 2, slots: slots)
            let short = tokens(rows: 2, offset: 0.25)
            let long = tokens(rows: 7, offset: 2.5)
            let empty = MLXArray.zeros([0, width])
            let packed = try history.readPacked([long, empty, short])
            XCTAssertEqual(packed.map(\.shape), [[8, slots, width], [1, slots, width], [3, slots, width]])
            assertClose(packed[0], try history.readAll(long))
            assertClose(packed[1], try history.readAll(empty))
            assertClose(packed[2], try history.readAll(short))
        }
    }

    func testSceneUsesBoundActionOnlyInActionConditionedForward() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = SceneTransformer(width: width, heads: 2, layers: 2)
            let scene = tokens(rows: 5, offset: 0.25)
            let history = tokens(rows: slots, offset: 2)
            let action = tokens(rows: 3, offset: -2)
            let alternateAction = tokens(rows: 3, offset: 10)

            let actionForward = try model(scene: scene, history: history)
            let differenceForward = try model(scene: scene, history: history, action: action)
            let alternateDifference = try model(scene: scene, history: history, action: alternateAction)
            XCTAssertEqual(actionForward.shape, [5, width])
            XCTAssertEqual(differenceForward.shape, actionForward.shape)
            XCTAssertFalse(allClose(differenceForward, alternateDifference).item(Bool.self))
            assertClose(actionForward, try model(scene: scene, history: history))
        }
    }

    func testSceneActionReadoutUsesThreeLearnedRowsAndReadingOnlySceneAndHistory() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = SceneTransformer(width: width, heads: 2, layers: 2)
            let history = tokens(rows: slots, offset: 2)
            let scene = tokens(rows: 5, offset: 0.25)
            let relations: [SceneRelation] = [.init(source: 0, target: 2, kind: .ownerToEffect)]
            let readout = try model.actionReadout(scene: scene, history: history, sceneRelations: relations)
            let other = try model.actionReadout(scene: scene + tokens(rows: 5, offset: 1), history: history,
                                                sceneRelations: relations)
            XCTAssertEqual(readout.scene.shape, [5, width])
            XCTAssertEqual(readout.queries.shape, [3, width])
            XCTAssertFalse(allClose(readout.queries, other.queries).item(Bool.self))
            XCTAssertFalse(allClose(readout.queries[0], readout.queries[1]).item(Bool.self))
        }
    }

    func testRelationBiasRoutesToExactTypesAndSegmentPositions() throws {
        try Device.withDefaultDevice(.cpu) {
            let weights = MLXArray((0 ..< sceneAttentionRelationCount).flatMap { index in
                [Float(index + 1), -Float(index + 1)]
            }, [sceneAttentionRelationCount, 2])
            let owns = SceneRelation(source: 1, target: 2, kind: .ownerToEffect)
            let ownedBy = SceneRelation(source: 2, target: 1, kind: .effectToOwner)
            let selected = ActionSceneRelation(actionPosition: 1, scenePosition: 0, role: .target)
            let bias = try XCTUnwrap(sceneAttentionBias(
                historyCount: 2, sceneCount: 3, actionCount: 2,
                sceneRelations: [owns, ownedBy, owns], actionRelations: [selected, selected], weights: weights))
            var expected = Array(repeating: Float(0), count: 7 * 7)
            expected[3 * 7 + 4] = 1
            expected[4 * 7 + 3] = 2
            expected[6 * 7 + 2] = 5
            expected[2 * 7 + 6] = 6
            XCTAssertEqual(bias.shape, [2, 7, 7])
            XCTAssertEqual(bias[0].asArray(Float.self), expected)
            XCTAssertEqual(bias[1].asArray(Float.self), expected.map { -$0 })

            let crossed = SceneRelation(source: 1, target: 3, kind: .ownerToEffect)
            XCTAssertThrowsError(try sceneAttentionBias(
                historyCount: 5, sceneCount: 3, actionCount: 2,
                sceneRelations: [crossed], actionRelations: [], weights: weights)) { error in
                    XCTAssertEqual(error as? TransformerInputError, .invalidSceneRelation(crossed))
                }
            XCTAssertThrowsError(try sceneAttentionBias(
                historyCount: 2, sceneCount: 3, actionCount: 1,
                sceneRelations: [], actionRelations: [selected], weights: weights)) { error in
                    XCTAssertEqual(error as? TransformerInputError, .invalidActionRelation(selected))
                }
        }
    }

    func testDifferenceRoutesAnActionBetweenIdenticalSceneRows() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = SceneTransformer(width: width, heads: 2, layers: 2)
            let same = tokens(rows: 1, offset: 0.25)
            let scene = concatenated([same, same, tokens(rows: 1, offset: 4)])
            let history = tokens(rows: 3, offset: 2)
            let action = tokens(rows: 3, offset: -3)
            let first = ActionSceneRelation(actionPosition: 2, scenePosition: 0, role: .target)
            let second = ActionSceneRelation(actionPosition: 2, scenePosition: 1, role: .target)
            let firstResult = try model(scene: scene, history: history, action: action, actionRelations: [first])
            let secondResult = try model(scene: scene, history: history, action: action, actionRelations: [second])
            XCTAssertFalse(allClose(firstResult[0], firstResult[1]).item(Bool.self))
            assertClose(firstResult[0], secondResult[1])
            assertClose(firstResult[1], secondResult[0])
            assertClose(firstResult[2], secondResult[2])
        }
    }

    func testEffectDenseSceneRoutesEachPowerToItsOwner() throws {
        try Device.withDefaultDevice(.cpu) {
            let effectCount = 96
            let powers = (0 ..< effectCount).map { amount -> JSONValue in
                .object(["amount": .number(Double(amount))])
            }
            let scene = try SceneRecords(observation: .object([
                "player": .object(["powers": .array(powers)]),
                "scene": .object(["type": .string("combat")]),
            ]))
            let model = SceneTransformer(width: width, heads: 2, layers: 1)
            let readout = try model.actionReadout(
                scene: tokens(rows: scene.entities.count, offset: 0.25),
                history: tokens(rows: slots, offset: 2), sceneRelations: scene.attentionRelations)
            XCTAssertEqual(scene.entities.count, effectCount + 2)
            XCTAssertEqual(scene.attentionRelations.count, effectCount * 2)
            XCTAssertEqual(readout.scene.shape, [effectCount + 2, width])
            XCTAssertTrue(all(isFinite(readout.scene)).item(Bool.self))
            XCTAssertTrue(all(isFinite(readout.queries)).item(Bool.self))
        }
    }

    func testDifferenceForwardSendsGradientThroughSharedSceneLayers() {
        Device.withDefaultDevice(.cpu) {
            let model = SceneTransformer(width: width, heads: 2, layers: 2)
            let history = tokens(rows: slots, offset: 2)
            let target = tokens(rows: 5, offset: -1.25)
            let lossAndGradient = valueAndGrad(model: model) { current, scene, action in
                do {
                    let changed = try current(
                        scene: scene, history: history, action: action,
                        sceneRelations: [.init(source: 0, target: 3, kind: .ownerToEffect)],
                        actionRelations: [.init(actionPosition: 2, scenePosition: 1, role: .target)])
                    return mean(square(changed - target))
                } catch {
                    XCTFail("Known-width scene inputs failed: \(error)")
                    return MLXArray(Float.nan)
                }
            }
            let (loss, gradient) = lossAndGradient(
                model, tokens(rows: 5, offset: 0.25), tokens(rows: 3, offset: -2))
            XCTAssertTrue(isFinite(loss).item(Bool.self))
            let backboneGradients = gradient.flattened().filter { $0.0.hasPrefix("layers.blocks.") }
            XCTAssertFalse(backboneGradients.isEmpty)
            XCTAssertTrue(backboneGradients.allSatisfy { all(isFinite($0.1)).item(Bool.self) })
            XCTAssertTrue(backboneGradients.contains { max(abs($0.1)).item(Float.self) > 0 })
            let biasGradient = gradient.flattened().first { $0.0 == "relation_weights" }?.1
            XCTAssertNotNil(biasGradient)
            if let biasGradient {
                XCTAssertTrue(all(isFinite(biasGradient)).item(Bool.self))
                XCTAssertGreaterThan(max(abs(biasGradient)).item(Float.self), 0)
            }
        }
    }

    func testActionPrefixDecodingReadsSceneWithCausalSelfAttention() throws {
        try Device.withDefaultDevice(.cpu) {
            let decoder = ActionDecoderTransformer(width: width, heads: 2, layers: 2)
            let scene = tokens(rows: 5, offset: 0.1)
            let prefix = tokens(rows: 4, offset: 0.2)
            let full = try decoder(prefix: prefix, scene: scene)
            let short = try decoder(prefix: prefix[0 ..< 2], scene: scene)
            let otherScene = try decoder(prefix: prefix, scene: tokens(rows: 5, offset: 2))

            XCTAssertEqual(full.shape, prefix.shape)
            assertClose(full[0 ..< 2], short)
            XCTAssertFalse(allClose(full, otherScene).item(Bool.self))
            XCTAssertTrue(
                decoder.trainableParameters().flattened().contains {
                    $0.0.contains(".memoryAttention.")
                })
        }
    }

    private func tokens(rows: Int, offset: Float) -> MLXArray {
        let values = (0 ..< rows * width).map { index in
            sin(Float(index) * 0.37 + offset) + cos(Float(index * index) * 0.12 * offset)
        }
        return MLXArray(values, [rows, width])
    }

    private func assertClose(
        _ lhs: MLXArray, _ rhs: MLXArray, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(lhs.shape, rhs.shape, file: file, line: line)
        XCTAssertTrue(allClose(lhs, rhs, rtol: 1e-4, atol: 1e-5).item(Bool.self), file: file, line: line)
    }
}
