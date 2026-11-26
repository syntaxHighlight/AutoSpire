import Foundation
import MLX
import MLXNN

/// Shape errors at the boundary between structured inputs and the model.
public enum TransformerInputError: Error, Equatable {
    case invalidShape(input: String, actual: [Int], width: Int, allowsEmpty: Bool)
    case invalidDataType(input: String, actual: DType)
    case invalidSceneRelation(SceneRelation)
    case invalidActionRelation(ActionSceneRelation)
}

@discardableResult
func requireTokenMatrix(
    _ tokens: MLXArray,
    named name: String,
    width: Int,
    allowsEmpty: Bool = false
) throws -> Int {
    let shape = tokens.shape
    guard shape.count == 2 && shape[1] == width && (allowsEmpty || shape[0] > 0) else {
        throw TransformerInputError.invalidShape(
            input: name, actual: shape, width: width, allowsEmpty: allowsEmpty)
    }
    guard tokens.dtype.isFloatingPoint && !tokens.dtype.isComplex else {
        throw TransformerInputError.invalidDataType(input: name, actual: tokens.dtype)
    }
    return shape[0]
}

func transformerFeedForwardWidth(width: Int, heads: Int, layers: Int, requested: Int?) -> Int {
    precondition(width > 0 && heads > 0 && width % heads == 0 && layers > 0)
    let result = requested ?? 4 * width
    precondition(result > 0)
    return result
}

/// The leading time dimension uses a fixed sinusoidal position encoding. This
/// also handles odd/single feature widths and keeps full and prefix calls aligned.
func transformerPositions(length: Int, width: Int, dtype: DType, offset: Int = 0) -> MLXArray {
    let pairs = (width + 1) / 2
    let positions = MLXArray(offset ..< offset + length).asType(.float32).expandedDimensions(axis: 1)
    let frequencies = exp(MLXArray(0 ..< pairs).asType(.float32) * (-2 * log(Float(10_000)) / Float(width)))
    let angles = positions * frequencies
    let encoded = stacked([sin(angles), cos(angles)], axis: -1).reshaped(length, 2 * pairs)
    return encoded[0..., 0 ..< width].asType(dtype)
}

func transformerPad(_ tokens: MLXArray, to length: Int, width: Int) -> MLXArray {
    let missing = length - tokens.dim(0)
    guard missing > 0 else { return tokens }
    return concatenated([tokens, MLXArray.zeros([missing, width], dtype: tokens.dtype)], axis: 0)
}

/// Frozen, projected history in [batch, heads, positions, head width] layout.
/// BF16 projections are promoted once to the dtype used by attention arithmetic.
struct HistoryAttentionCache {
    let keys: MLXArray
    let values: MLXArray

    var bytes: Int { keys.nbytes + values.nbytes }
    var count: Int { keys.dim(2) }
}

/// Pre-normalized self-attention with an optional memory-attention stage.
/// History and scene stacks use the same block as the action decoder.
final class PolicyTransformerLayer: Module {
    private let selfNorm: LayerNorm
    private let selfAttention: MultiHeadAttention
    private let memoryAttention: TransformerMemoryAttention?
    private let feedForwardNorm: LayerNorm
    private let feedForwardIn: Linear
    private let feedForwardOut: Linear

    init(width: Int, heads: Int, feedForwardWidth: Int, attendsToMemory: Bool) {
        selfNorm = LayerNorm(dimensions: width)
        selfAttention = MultiHeadAttention(dimensions: width, numHeads: heads)
        memoryAttention = attendsToMemory ? TransformerMemoryAttention(width: width, heads: heads) : nil
        feedForwardNorm = LayerNorm(dimensions: width)
        feedForwardIn = Linear(width, feedForwardWidth)
        feedForwardOut = Linear(feedForwardWidth, width)
        super.init()
    }

    func callAsFunction(
        _ tokens: MLXArray, causal: Bool, relationBias: MLXArray?, memory: MLXArray?
    ) -> MLXArray {
        let normalized = policyNorm(selfNorm, tokens)
        let attended: MLXArray
        if let relationBias {
            // The fused Metal SDPA backward path does not differentiate its additive mask.
            let bias = causal
                ? relationBias + MultiHeadAttention.createAdditiveCausalMask(tokens.dim(1), dtype: tokens.dtype)
                : relationBias
            attended = selfAttention.relationAttention(normalized, bias: bias)
        } else {
            attended = selfAttention.compute(normalized, keys: normalized, values: normalized, causal: causal)
        }
        var result = tokens + attended
        if let memoryAttention, let memory {
            result = memoryAttention(result, memory: memory)
        }
        return feedForward(result)
    }

    func extendCausal(
        _ tokens: MLXArray, prefix: HistoryAttentionCache?
    ) -> (output: MLXArray, cache: HistoryAttentionCache) {
        let normalized = policyNorm(selfNorm, tokens)
        let (attended, cache) = selfAttention.extendCausal(normalized, prefix: prefix)
        return (feedForward(tokens + attended), cache)
    }

    func packedProjection(dtype: DType) -> MLXArray {
        let projections = [
            selfAttention.queryProjection, selfAttention.keyProjection, selfAttention.valueProjection,
        ]
        let weights = projections.map { projection in
            let linear = projection as! Linear
            precondition(linear.bias == nil)
            return linear.weight.asType(dtype)
        }
        return concatenated(weights, axis: 0).T
    }

    func packed(
        _ tokens: MLXArray, attention: BoundPackedSceneAttention, qkvProjection: MLXArray
    ) -> MLXArray {
        let normalized = policyNorm(selfNorm, tokens)
        let heads = selfAttention.numHeads
        let length = tokens.dim(0)
        let qkv = split(matmul(normalized, qkvProjection), parts: 3, axis: -1)
        let attended = attention.attention(
            queries: qkv[0].reshaped(length, heads, -1),
            keys: qkv[1].reshaped(length, heads, -1),
            values: qkv[2].reshaped(length, heads, -1))
        return feedForward(tokens + attentionLinear(
            selfAttention.outProjection, attended.reshaped(length, tokens.dim(1))))
    }

    private func feedForward(_ tokens: MLXArray) -> MLXArray {
        let normalized = policyNorm(feedForwardNorm, tokens)
        return tokens + policyLinear(feedForwardOut, gelu(policyLinear(feedForwardIn, normalized)))
    }
}

func attentionLinear(_ layer: UnaryLayer, _ input: MLXArray) -> MLXArray {
    if let linear = layer as? Linear { return policyLinear(linear, input) }
    return layer(input)
}

extension MultiHeadAttention {
    func compute(
        _ queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray? = nil, causal: Bool = false
    ) -> MLXArray {
        if queries.dtype == .float32 {
            let nativeMask = causal ? Self.createAdditiveCausalMask(queries.dim(1), dtype: queries.dtype) : mask
            return self(queries, keys: keys, values: values, mask: nativeMask)
        }
        return computeProjected(
            attentionLinear(queryProjection, queries), keys: attentionLinear(keyProjection, keys),
            values: attentionLinear(valueProjection, values), mask: mask, causal: causal)
    }

    func computeProjected(
        _ queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray? = nil, causal: Bool = false
    ) -> MLXArray {
        let q = splitHeads(queries).asType(.float32)
        let k = splitHeads(keys).asType(.float32)
        let v = splitHeads(values).asType(.float32)
        let bias = causal ? Self.createAdditiveCausalMask(q.dim(2), dtype: .float32) : mask
        let output = explicitAttention(q, keys: k, values: v, mask: bias)
        return projectOutput(output, dtype: queries.dtype)
    }

    fileprivate func extendCausal(
        _ tokens: MLXArray, prefix: HistoryAttentionCache?
    ) -> (MLXArray, HistoryAttentionCache) {
        let q = splitHeads(attentionLinear(queryProjection, tokens)).asType(.float32)
        let k = splitHeads(attentionLinear(keyProjection, tokens)).asType(.float32)
        let v = splitHeads(attentionLinear(valueProjection, tokens)).asType(.float32)
        let cache = if let prefix {
            HistoryAttentionCache(keys: concatenated([prefix.keys, k], axis: 2),
                                  values: concatenated([prefix.values, v], axis: 2))
        } else {
            HistoryAttentionCache(keys: k, values: v)
        }

        let mask: MLXArray?
        if q.dim(2) == 1 {
            mask = nil
        } else {
            let queries = MLXArray((prefix?.count ?? 0) ..< cache.count).expandedDimensions(axis: 1)
            let keys = MLXArray(0 ..< cache.count).expandedDimensions(axis: 0)
            mask = (queries .< keys).asType(.float32) * -Float.greatestFiniteMagnitude
        }

        let output: MLXArray
        if tokens.dtype == .float32 {
            output = MLXFast.scaledDotProductAttention(
                queries: q, keys: cache.keys, values: cache.values, scale: sqrt(1 / Float(q.dim(-1))),
                mask: mask.map { .array($0) } ?? .none)
        } else {
            output = explicitAttention(q, keys: cache.keys, values: cache.values, mask: mask)
        }
        return (projectOutput(output, dtype: tokens.dtype), cache)
    }

    private func explicitAttention(
        _ queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray?
    ) -> MLXArray {
        // Pooling and prefix decoding can have just a few queries. MLX's Metal
        // vector attention has no log-sum-exp output for the training VJP.
        // Keep the same differentiable path for sampling and teacher forcing.
        var scores = matmul(queries, keys.transposed(0, 1, 3, 2)) / sqrt(Float(queries.dim(-1)))
        if let mask {
            scores = scores + mask.asType(.float32)
        }
        return matmul(softmax(scores, axis: -1, precise: true), values)
    }

    private func projectOutput(_ output: MLXArray, dtype: DType) -> MLXArray {
        return attentionLinear(
            outProjection, output.transposed(0, 2, 1, 3).flattened(start: -2).asType(dtype))
    }

    private func splitHeads(_ projection: MLXArray) -> MLXArray {
        projection.reshaped(projection.dim(0), projection.dim(1), numHeads, -1)
            .transposed(0, 2, 1, 3)
    }

    fileprivate func relationAttention(_ tokens: MLXArray, bias: MLXArray) -> MLXArray {
        let queries = splitHeads(queryProjection(tokens))
        let keys = splitHeads(keyProjection(tokens))
        let values = splitHeads(valueProjection(tokens))
        let scores = matmul(queries, keys.transposed(0, 1, 3, 2)) / sqrt(Float(queries.dim(-1)))
        let probabilities = softmax(scores + bias.asType(scores.dtype), axis: -1, precise: true)
        let attended = matmul(probabilities, values).transposed(0, 2, 1, 3).flattened(start: -2)
        return outProjection(attended)
    }
}

private final class TransformerMemoryAttention: Module {
    private let queryNorm: LayerNorm
    private let attention: MultiHeadAttention

    init(width: Int, heads: Int) {
        queryNorm = LayerNorm(dimensions: width)
        attention = MultiHeadAttention(dimensions: width, numHeads: heads)
        super.init()
    }

    func callAsFunction(_ queries: MLXArray, memory: MLXArray) -> MLXArray {
        queries + attention.compute(policyNorm(queryNorm, queries), keys: memory, values: memory)
    }
}

final class PolicyTransformerStack: Module {
    private let blocks: [PolicyTransformerLayer]
    private let finalNorm: LayerNorm
    private let causal: Bool

    var layerCount: Int { blocks.count }

    init(
        width: Int, heads: Int, layers: Int, feedForwardWidth: Int, causal: Bool,
        attendsToMemory: Bool = false
    ) {
        blocks = (0 ..< layers).map { _ in
            PolicyTransformerLayer(
                width: width, heads: heads, feedForwardWidth: feedForwardWidth,
                attendsToMemory: attendsToMemory)
        }
        finalNorm = LayerNorm(dimensions: width)
        self.causal = causal
        super.init()
    }

    /// `tokens` and optional `memory` each have shape [batch, positions, width].
    func callAsFunction(
        _ tokens: MLXArray, memory: MLXArray? = nil, relationBias: MLXArray? = nil
    ) -> MLXArray {
        var output = tokens
        for block in blocks {
            output = block(output, causal: causal, relationBias: relationBias, memory: memory)
        }
        return policyNorm(finalNorm, output)
    }

    func packedProjections(dtype: DType) -> [MLXArray] {
        blocks.map { $0.packedProjection(dtype: dtype) }
    }

    func packed(
        _ tokens: MLXArray, attention: BoundPackedSceneAttention, qkvProjections: [MLXArray]
    ) -> MLXArray {
        var encoded = tokens
        for (index, block) in blocks.enumerated() {
            encoded = block.packed(encoded, attention: attention, qkvProjection: qkvProjections[index])
        }
        return policyNorm(finalNorm, encoded)
    }

    func extendCausal(
        _ tokens: MLXArray, prefix: [HistoryAttentionCache]?
    ) -> (latest: MLXArray, cache: [HistoryAttentionCache]) {
        precondition(causal)
        var output = tokens
        var layers: [HistoryAttentionCache] = []
        layers.reserveCapacity(blocks.count)
        for (index, block) in blocks.enumerated() {
            let next = block.extendCausal(output, prefix: prefix?[index])
            output = next.output
            layers.append(next.cache)
        }
        // Keep the appended query batch intact through the last block. Slicing
        // before attention changes BF16 Metal's matrix shape and rounding.
        return (policyNorm(finalNorm, output)[0, output.dim(1) - 1], layers)
    }
}
