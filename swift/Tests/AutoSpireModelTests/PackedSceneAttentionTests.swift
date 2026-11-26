@testable import AutoSpireModel
import MLX
import Metal
import XCTest

final class PackedSceneAttentionTests: XCTestCase {
    func testPackedBF16AttentionAndSparseRelationGradients() throws {
        try XCTSkipUnless(MTLCreateSystemDefaultDevice() != nil)
        try Device.withDefaultDevice(.gpu) {
            // Include a partial second tile and a zero-length segment. Different relation
            // kinds sharing a pair both receive its cotangent.
            let lengths = [33, 0, 5]
            let edges: [PackedSceneEdge] = [
                .init(segment: 0, source: 32, target: 1, kind: 0),
                .init(segment: 0, source: 32, target: 1, kind: 1),
                .init(segment: 2, source: 0, target: 4, kind: 0),
            ]
            let layout = try PackedSceneAttentionLayout(lengths: lengths, edges: edges)
            let shape = [layout.tokenCount, 2, 64]
            XCTAssertEqual(layout.pairCount, 33 * 33 + 5 * 5)
            let weights = MLXArray([Float(0.25), -0.4, 0.5, 0.15, 0.2, 0.2], [3, 2])
            let input = [
                pattern(shape: shape, offset: 7), pattern(shape: shape, offset: 41),
                pattern(shape: shape, offset: 83), weights,
            ]
            let seed = pattern(shape: shape, offset: 23)
            let (actual, gradients) = vjp({ arrays in
                [layout.attention(queries: arrays[0], keys: arrays[1], values: arrays[2], relationWeights: arrays[3])]
            }, primals: input, cotangents: [seed])
            let (reference, expectedGradients) = vjp({ arrays in
                [Self.reference(arrays, lengths: lengths, edges: edges)]
            }, primals: input, cotangents: [seed])

            XCTAssertEqual(actual[0].dtype, .bfloat16)
            assertClose(actual[0], reference[0], tolerance: 0.002)
            for (gradient, expected) in zip(gradients.prefix(3), expectedGradients.prefix(3)) {
                XCTAssertEqual(gradient.dtype, .bfloat16)
                assertClose(gradient, expected, tolerance: 0.004)
            }
            XCTAssertEqual(gradients[3].dtype, .float32)
            assertClose(gradients[3], expectedGradients[3], tolerance: 0.0001)
            XCTAssertEqual(gradients[3][2].asArray(Float.self), [0, 0])

            let changed = concatenated(
                [input[2][0..<33], (input[2][33..<38] * Float(2)).asType(.bfloat16)], axis: 0)
            let other = layout.attention(
                queries: input[0], keys: input[1], values: changed, relationWeights: weights)
            assertClose(other[0..<33], actual[0][0..<33], tolerance: 0)
            XCTAssertGreaterThan(max(abs(other[33..<38].asType(.float32) - actual[0][33..<38].asType(.float32)))
                .item(Float.self), 0.01)

            let otherLengths = [3, 35]
            let noRelations = try PackedSceneAttentionLayout(lengths: otherLengths, edges: [])
            let plain = noRelations.attention(
                queries: input[0], keys: input[1], values: input[2], relationWeights: weights)
            assertClose(plain, Self.reference(input, lengths: otherLengths, edges: []), tolerance: 0.002)
        }
    }

    func testRejectsInvalidLocalEdgesAndShapeOverflow() {
        XCTAssertThrowsError(try PackedSceneAttentionLayout(lengths: [-1], edges: []))
        XCTAssertThrowsError(try PackedSceneAttentionLayout(lengths: [Int.max], edges: []))
        XCTAssertThrowsError(try PackedSceneAttentionLayout(
            lengths: [2, 0, 2], edges: [.init(segment: 0, source: 0, target: 2, kind: 0)]))
    }

    private static func reference(_ arrays: [MLXArray], lengths: [Int], edges: [PackedSceneEdge]) -> MLXArray {
        let q = arrays[0].asType(.float32)
        let k = arrays[1].asType(.float32)
        let v = arrays[2].asType(.float32)
        let weights = arrays[3]
        var start = 0
        var results: [MLXArray] = []
        for (segment, length) in lengths.enumerated() where length > 0 {
            let range = start..<(start + length)
            let relations = edges.filter { $0.segment == segment }
            var bias = MLXArray.zeros([length * length, q.dim(1)], dtype: .float32)
            if !relations.isEmpty {
                let pairs = MLXArray(relations.map { Int32($0.source * length + $0.target) })
                let kinds = MLXArray(relations.map { Int32($0.kind) })
                bias = bias.at[pairs].add(weights.take(kinds, axis: 0))
            }
            let scores = matmul(q[range].transposed(1, 0, 2), k[range].transposed(1, 2, 0))
                / Float(q.dim(2)).squareRoot()
            let probabilities = softmax(scores + bias.reshaped(length, length, q.dim(1)).transposed(2, 0, 1),
                                        axis: -1, precise: true)
            results.append(matmul(probabilities, v[range].transposed(1, 0, 2)).transposed(1, 0, 2))
            start += length
        }
        return concatenated(results, axis: 0).asType(.bfloat16)
    }

    private func pattern(shape: [Int], offset: Int) -> MLXArray {
        let count = shape.reduce(1, *)
        return MLXArray((0..<count).map { Float(($0 * offset + 17) % 97 - 48) / 64 }, shape).asType(.bfloat16)
    }

    private func assertClose(_ actual: MLXArray, _ expected: MLXArray, tolerance: Float) {
        let difference = max(abs(actual.asType(.float32) - expected.asType(.float32))).item(Float.self)
        XCTAssertLessThanOrEqual(difference, tolerance)
    }
}
