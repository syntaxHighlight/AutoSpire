import Foundation
import MLX

struct PackedSceneEdge: Sendable {
    let segment: Int
    let source: Int
    let target: Int
    let kind: Int
}

enum PackedSceneAttentionError: Error, Equatable {
    case invalidLengths
    case invalidEdge
}

/// CPU routing for a flattened list of independent scenes. Edges use local coordinates.
struct PackedSceneAttentionLayout: Sendable {
    let tokenCount: Int
    let pairCount: Int
    private let offsets: [Int32]
    private let biasOffsets: [Int32]
    private let tiles: [Int32]
    private let positions: [Int32]
    private let segments: [Int32]
    private let kinds: [Int32]

    init(lengths: [Int], edges: [PackedSceneEdge]) throws {
        // The shader uses Int32 shape metadata, including compact pair offsets.
        let limit = Int(Int32.max)
        var offsets: [Int32] = [0]
        var biasOffsets: [Int32] = [0]
        var tiles: [Int32] = [0]
        var tokenCount = 0
        var pairCount = 0
        var tileCount = 0
        for length in lengths {
            let (pairs, overflow) = length.multipliedReportingOverflow(by: length)
            guard length >= 0, !overflow, length <= limit - tokenCount, pairs <= limit - pairCount else {
                throw PackedSceneAttentionError.invalidLengths
            }
            tokenCount += length
            pairCount += pairs
            tileCount += (length + 31) / 32
            offsets.append(Int32(tokenCount))
            biasOffsets.append(Int32(pairCount))
            tiles.append(Int32(tileCount))
        }
        // The Metal layout includes a capacity-tail segment after the last scene.
        // Swift packs exactly tokenCount rows, so that segment occupies no tiles.
        tiles.append(Int32(tileCount))
        guard (tokenCount + 31) / 32 + lengths.count <= limit / 128, edges.count <= limit / 32 else {
            throw PackedSceneAttentionError.invalidLengths
        }

        var positions: [Int32] = []
        var segments: [Int32] = []
        var kinds: [Int32] = []
        for edge in edges {
            guard lengths.indices.contains(edge.segment), (0...limit).contains(edge.kind),
                  (0..<lengths[edge.segment]).contains(edge.source),
                  (0..<lengths[edge.segment]).contains(edge.target) else {
                throw PackedSceneAttentionError.invalidEdge
            }
            let position = Int(biasOffsets[edge.segment]) + edge.source * lengths[edge.segment] + edge.target
            positions.append(Int32(position))
            segments.append(Int32(edge.segment))
            kinds.append(Int32(edge.kind))
        }
        self.tokenCount = tokenCount
        self.pairCount = pairCount
        self.offsets = offsets
        self.biasOffsets = biasOffsets
        self.tiles = tiles
        self.positions = positions
        self.segments = segments
        self.kinds = kinds
    }

    /// Construct the differentiable edge values and their FP32 forward bias once for the stack.
    func bind(relationWeights: MLXArray) -> BoundPackedSceneAttention {
        precondition(relationWeights.ndim == 2 && relationWeights.dtype == .float32)
        precondition(kinds.allSatisfy { Int($0) < relationWeights.dim(0) })
        let heads = relationWeights.dim(1)
        let positions = MLXArray(positions)
        let values = relationWeights.take(MLXArray(kinds), axis: 0)
        let bias = MLXArray.zeros([pairCount, heads], dtype: .float32)
        return BoundPackedSceneAttention(
            tokenCount: tokenCount, heads: heads,
            inputs: [
                MLXArray(offsets),
                // The custom VJP returns relation gradients only through `values`.
                stopGradient(kinds.isEmpty ? bias : bias.at[positions].add(values)),
                MLXArray(biasOffsets), MLXArray(tiles), values, positions,
                MLXArray(segments), MLXArray(Array(repeating: true, count: kinds.count)),
            ])
    }

    func attention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, relationWeights: MLXArray
    ) -> MLXArray {
        bind(relationWeights: relationWeights).attention(queries: queries, keys: keys, values: values)
    }
}

struct BoundPackedSceneAttention {
    fileprivate let tokenCount: Int
    fileprivate let heads: Int
    fileprivate let inputs: [MLXArray]

    func attention(queries: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let shape = queries.shape
        precondition(shape.count == 3 && shape[0] == tokenCount && shape[1] == heads && heads > 0)
        precondition(shape == keys.shape && shape == values.shape)
        precondition((8...64).contains(shape[2]) && shape[2].isMultiple(of: 8))
        precondition(queries.dtype == keys.dtype && queries.dtype == values.dtype)
        precondition(queries.dtype == .bfloat16 || queries.dtype == .float16 || queries.dtype == .float32)
        if tokenCount == 0 { return queries }
        return PackedSceneMetal.attention([queries, keys, values] + inputs)[0].asType(queries.dtype)
    }
}

private enum PackedSceneMetal {
    private static let forwardNames = ["q", "k", "v", "offsets", "bias", "bias_offsets", "tiles"]
    private static let common = read("Common", extension: "h")
    private static let forward = MLXFast.metalKernel(
        name: "scene_tiled_attention_forward",
        inputNames: forwardNames, outputNames: ["out", "lse"], source: read("Forward"), header: common)
    private static let backward = MLXFast.metalKernel(
        name: "scene_tiled_attention_backward",
        inputNames: forwardNames + ["lse", "dout", "delta"],
        outputNames: ["grad1", "grad2", "dbias"], source: read("Backward"), header: common)
    private static let edgeBackward = MLXFast.metalKernel(
        name: "scene_relation_edge_backward",
        inputNames: [
            "q", "k", "v", "offsets", "bias", "bias_offsets", "lse", "dout", "delta",
            "edge_positions", "edge_scenes", "edge_valid",
        ],
        outputNames: ["dedge"], source: read("EdgeBackward"))

    static let attention = CustomFunction {
        Forward { inputs in
            let q = inputs[0]
            return forward(
                Array(inputs.prefix(7)), template: parameters(q), grid: grid(q, offsets: inputs[3]),
                threadGroup: (128, 1, 1), outputShapes: [q.shape, [q.dim(0), q.dim(1)]],
                outputDTypes: [.float32, .float32])
        }
        VJP { primals, cotangents, result in
            let q = primals[0]
            let dout = cotangents[0].asType(.float32)
            let delta = sum(result[0] * dout, axis: -1)
            let inputs = Array(primals.prefix(7)) + [result[1], dout, delta]
            let template = parameters(q) + [("SPARSE", true)]
            let grid = grid(q, offsets: primals[3])
            let dq = backward(
                inputs, template: template + [("KV", false)], grid: grid, threadGroup: (128, 1, 1),
                outputShapes: [q.shape, [1], [1]], outputDTypes: [q.dtype, .float32, .float32])[0]
            let kv = backward(
                inputs, template: template + [("KV", true)], grid: grid, threadGroup: (128, 1, 1),
                outputShapes: [q.shape, q.shape, [1]], outputDTypes: [q.dtype, q.dtype, .float32])
            let edges = primals[7]
            var dEdges = zeros(like: edges)
            if edges.dim(0) > 0 {
                let inputs = Array(primals.prefix(6)) + [result[1], dout, delta] + Array(primals.suffix(3))
                dEdges = edgeBackward(
                    inputs, template: [("H", q.dim(1)), ("D", q.dim(2)), ("Bias", DType.float32), ("Edge", DType.float32)],
                    grid: (edges.dim(0) * 32, q.dim(1), 1), threadGroup: (128, 1, 1),
                    outputShapes: [edges.shape], outputDTypes: [.float32])[0]
            }
            return [dq, kv[0], kv[1]] + primals[3..<7].map { zeros(like: $0) }
                + [dEdges] + primals.suffix(3).map { zeros(like: $0) }
        }
    }

    private static func parameters(_ q: MLXArray) -> [(String, any KernelTemplateArg)] {
        [("H", q.dim(1)), ("D", q.dim(2)), ("Grad", q.dtype)]
    }

    private static func grid(_ q: MLXArray, offsets: MLXArray) -> (Int, Int, Int) {
        // An upper bound on sum(ceil(segment length / 32)), derived from shapes without a host sync.
        (128 * ((q.dim(0) + 31) / 32 + offsets.size - 1), q.dim(1), 1)
    }

    private static func read(_ name: String, extension ext: String = "metal") -> String {
        guard let url = Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "SceneAttentionMetal") else {
            preconditionFailure("Missing scene attention resource \(name).\(ext)")
        }
        do {
            return try String(contentsOf: url, encoding: .utf8)
        } catch {
            preconditionFailure("Could not load scene attention resource \(url.lastPathComponent): \(error)")
        }
    }
}
