import Foundation
import MLX
import MLXNN

public enum HistoryPoolingStrategy: String, Codable, Sendable {
    case baseline
    case bucketed
}

public struct HistoryPoolingMetrics: Codable, Sendable {
    public let groups: Int
    public let records: Int
    public let paddedRecords: Int
    public let projectedRecords: Int
    public let maxBucketLength: Int
    public let batchWidths: [Int]
    public let projectionBatches: Int
}

private struct HistoryPoolingGroup {
    let indices: [Int]
    let length: Int
}

/// Pools each settled action and observed delta into one temporal token.
/// The scene reads K projected embeddings from the most recent settled token.
public final class HistoryTransformer: Module {
    public let width: Int
    public let slots: Int

    struct CausalCache {
        enum State {
            case transformer([HistoryAttentionCache])
            case gru([MLXArray])
        }

        let count: Int
        let state: State
        let latest: MLXArray

        var bytes: Int {
            switch state {
            case .transformer(let layers): layers.reduce(latest.nbytes) { $0 + $1.bytes }
            case .gru(let layers): layers.reduce(latest.nbytes) { $0 + $1.nbytes }
            }
        }
    }

    struct RecurrentPrefix {
        let cache: CausalCache?
        let steps: ArraySlice<MLXArray>
    }

    @ParameterInfo(key: "pooling_queries") private var poolingQueries: MLXArray
    private let poolingAttention: MultiHeadAttention
    private let poolIn: Linear
    private let poolOut: Linear
    private let temporal: PolicyTransformerStack?
    private let gru: HistoryGRU?
    private let readout: Linear

    public init(
        width: Int, heads: Int, layers: Int, slots: Int, feedForwardWidth: Int? = nil,
        architecture: HistoryArchitecture = .transformer
    ) {
        let hidden = transformerFeedForwardWidth(
            width: width, heads: heads, layers: layers, requested: feedForwardWidth)
        precondition(slots > 0)

        self.width = width
        self.slots = slots
        _poolingQueries.wrappedValue = MLXRandom.normal([slots, width], scale: 1 / sqrt(Float(width)))
        poolingAttention = MultiHeadAttention(dimensions: width, numHeads: heads)
        poolIn = Linear(slots * width, hidden)
        poolOut = Linear(hidden, width)
        switch architecture {
        case .transformer:
            temporal = PolicyTransformerStack(
                width: width, heads: heads, layers: layers, feedForwardWidth: hidden, causal: true)
            gru = nil
        case .gru:
            temporal = nil
            gru = HistoryGRU(width: width, layers: layers)
        }
        readout = Linear(width, slots * width)
        super.init()
    }

    /// Encodes one settled decision's [action and difference tokens, width] matrix.
    /// The action token is present even if the observed difference is empty.
    public func encodeStep(_ tokens: MLXArray) throws -> MLXArray {
        try encodeSteps([tokens])[0]
    }

    /// Encodes several independent settled decisions in one pooling batch.
    /// Key masking removes the padding used to batch different record counts.
    public func encodeSteps(
        _ steps: [MLXArray], strategy: HistoryPoolingStrategy = .baseline
    ) throws -> MLXArray {
        let counts = try steps.enumerated().map {
            try requireTokenMatrix($0.element, named: "steps[\($0.offset)]", width: width)
        }
        guard let first = steps.first else { return MLXArray.zeros([0, width]) }
        let groups = poolingGroups(counts, dtype: first.dtype, strategy: strategy)
        let outputs: [MLXArray]
        let usesFlatProjection = strategy == .bucketed && first.dtype == .bfloat16 && steps.count > 1
        if usesFlatProjection {
            outputs = poolProjected(steps, counts: counts, groups: groups)
        } else {
            outputs = groups.map { group in
                let tokens = stacked(group.indices.map { transformerPad(steps[$0], to: group.length, width: width) })
                let mask = poolingMask(group.indices.map { counts[$0] }, length: group.length, dtype: tokens.dtype)
                return readPooled(pool(tokens, mask: mask))
            }
        }

        let ordered: MLXArray
        if outputs.count == 1 {
            ordered = outputs[0]
        } else {
            var positions = Array(repeating: Int32(0), count: steps.count)
            var next = 0
            for group in groups {
                for index in group.indices {
                    positions[index] = Int32(next)
                    next += 1
                }
            }
            ordered = concatenated(outputs, axis: 0).take(MLXArray(positions), axis: 0)
        }
        return usesFlatProjection ? readPooled(ordered) : ordered
    }

    public func poolingMetrics(
        lengths: [Int], dtype: DType, strategy: HistoryPoolingStrategy
    ) -> HistoryPoolingMetrics {
        precondition(lengths.allSatisfy { $0 > 0 })
        let groups = poolingGroups(lengths, dtype: dtype, strategy: strategy)
        let records = lengths.reduce(0, +)
        let padded = groups.reduce(0) { $0 + $1.length * $1.indices.count }
        let usesFlatProjection = strategy == .bucketed && dtype == .bfloat16 && lengths.count > 1
        return HistoryPoolingMetrics(
            groups: groups.count, records: records, paddedRecords: padded,
            projectedRecords: usesFlatProjection ? records : padded,
            maxBucketLength: groups.map(\.length).max() ?? 0,
            batchWidths: groups.map { $0.indices.count }, projectionBatches: usesFlatProjection ? 1 : groups.count)
    }

    private func poolingGroups(
        _ lengths: [Int], dtype: DType, strategy: HistoryPoolingStrategy
    ) -> [HistoryPoolingGroup] {
        guard let longest = lengths.max() else { return [] }
        if strategy == .baseline {
            if dtype != .bfloat16 || lengths.allSatisfy({ $0 == longest }) {
                return [HistoryPoolingGroup(indices: Array(lengths.indices), length: longest)]
            }
            let byLength = Dictionary(grouping: lengths.indices) { lengths[$0] }
            return byLength.sorted { $0.key < $1.key }.map { HistoryPoolingGroup(indices: $0.value, length: $0.key) }
        }

        // Lengths in a band differ by less than 2x. A long singleton can take
        // its own group even when it exceeds the nominal padded row budget.
        let byBand = Dictionary(grouping: lengths.indices) {
            Int.bitWidth - (lengths[$0] - 1).leadingZeroBitCount
        }
        let rowBudget = 4_096
        var groups: [HistoryPoolingGroup] = []
        for band in byBand.sorted(by: { $0.key < $1.key }) {
            var indices: [Int] = []
            var longest = 0
            for index in band.value {
                let length = lengths[index]
                if !indices.isEmpty && max(longest, length) > rowBudget / (indices.count + 1) {
                    groups.append(HistoryPoolingGroup(indices: indices, length: longest))
                    indices = []
                    longest = 0
                }
                indices.append(index)
                longest = max(longest, length)
            }
            groups.append(HistoryPoolingGroup(indices: indices, length: longest))
        }
        return groups
    }

    private func poolingMask(_ counts: [Int], length: Int, dtype: DType) -> MLXArray? {
        guard counts.contains(where: { $0 != length }) else { return nil }
        let positions = MLXArray(0 ..< length).expandedDimensions(axis: 0)
        let maskedKeys = positions .>= MLXArray(counts).expandedDimensions(axis: 1)
        return (maskedKeys.asType(dtype) * (dtype.finfo?.min ?? -1e9)).expandedDimensions(axes: [1, 2])
    }

    private func pool(_ tokens: MLXArray, mask: MLXArray?) -> MLXArray {
        let count = tokens.dim(0)
        let queries = broadcast(poolingQueries.asType(tokens.dtype).expandedDimensions(axis: 0),
                                to: [count, slots, width])
        return queries + poolingAttention.compute(queries, keys: tokens, values: tokens, mask: mask)
    }

    private func poolProjected(
        _ steps: [MLXArray], counts: [Int], groups: [HistoryPoolingGroup]
    ) -> [MLXArray] {
        let tokens = concatenated(steps, axis: 0)
        let queries = poolingQueries.asType(tokens.dtype).expandedDimensions(axis: 0)
        let q = attentionLinear(poolingAttention.queryProjection, queries)
        let k = attentionLinear(poolingAttention.keyProjection, tokens)
        let v = attentionLinear(poolingAttention.valueProjection, tokens)
        var end = 0
        let starts = counts.map { count in
            defer { end += count }
            return end
        }
        return groups.map { group in
            // Masked columns may gather any valid key. Reusing row zero avoids
            // constructing a padded set of inputs for the K/V projections.
            let positions = group.indices.flatMap { index in
                let start = starts[index]
                return (start ..< start + counts[index]).map(Int32.init)
                    + Array(repeating: Int32(0), count: group.length - counts[index])
            }
            let indices = MLXArray(positions, [group.indices.count, group.length])
            let mask = poolingMask(group.indices.map { counts[$0] }, length: group.length, dtype: tokens.dtype)
            return queries + poolingAttention.computeProjected(
                q, keys: k.take(indices, axis: 0), values: v.take(indices, axis: 0), mask: mask)
        }
    }

    private func readPooled(_ pooled: MLXArray) -> MLXArray {
        policyLinear(poolOut, gelu(policyLinear(poolIn, pooled.reshaped(pooled.dim(0), slots * width))))
    }

    /// Returns [slots, width] for a single episode's complete settled prefix.
    public func read(_ stepVectors: MLXArray) throws -> MLXArray {
        let length = try requireTokenMatrix(
            stepVectors, named: "stepVectors", width: width, allowsEmpty: true)
        guard length > 0 else { return emptyHistory(dtype: stepVectors.dtype) }
        if let gru {
            let state = gru(stepVectors.expandedDimensions(axis: 0)).states.last!
            return policyLinear(readout, state.asType(stepVectors.dtype)).reshaped(slots, width)
        }
        let latest = encodePrefixBatch(stepVectors.expandedDimensions(axis: 0))[0, length - 1]
        return policyLinear(readout, latest).reshaped(slots, width)
    }

    func cacheBytes(count: Int, dtype: DType) -> Int {
        guard count > 0 else { return 0 }
        let temporalBytes = if let gru {
            gru.layerCount * width * DType.float32.size
        } else {
            count * temporal!.layerCount * 2 * width * DType.float32.size
        }
        return temporalBytes + slots * width * dtype.size
    }

    /// A wide catch-up still limits the number of queries in each attention matrix.
    func extendCache(_ cache: CausalCache?, with steps: ArraySlice<MLXArray>) -> CausalCache {
        precondition(!steps.isEmpty)
        if let gru {
            return advanceGRU(gru, prefixes: [RecurrentPrefix(cache: cache, steps: steps)])[0]
        }
        let blockSize = 32
        func extend(_ prefix: CausalCache?, _ block: ArraySlice<MLXArray>) -> CausalCache {
            let offset = prefix?.count ?? 0
            let prior: [HistoryAttentionCache]?
            if let prefix {
                guard case .transformer(let layers) = prefix.state else {
                    preconditionFailure("History cache uses a different temporal architecture")
                }
                prior = layers
            } else {
                prior = nil
            }
            let tokens = stacked(block)
            let positions = transformerPositions(length: block.count, width: width, dtype: tokens.dtype, offset: offset)
            let (output, layers) = temporal!.extendCausal(
                (tokens + positions).expandedDimensions(axis: 0), prefix: prior)
            let latest = policyLinear(readout, output).reshaped(slots, width)
            return CausalCache(count: offset + block.count, state: .transformer(layers), latest: latest)
        }

        let firstEnd = min(steps.startIndex + blockSize, steps.endIndex)
        var result = extend(cache, steps[steps.startIndex ..< firstEnd])
        for start in stride(from: firstEnd, to: steps.endIndex, by: blockSize) {
            result = extend(result, steps[start ..< min(start + blockSize, steps.endIndex)])
        }
        return result
    }

    /// Batch equal-length suffixes together so a long cold prefix does not pad other active episodes.
    func extendRecurrentCaches(_ prefixes: [RecurrentPrefix]) -> [CausalCache] {
        let byLength = Dictionary(grouping: prefixes.indices) { prefixes[$0].steps.count }
        var caches = Array<CausalCache?>(repeating: nil, count: prefixes.count)
        for length in byLength.keys.sorted() {
            let indices = byLength[length]!
            let advanced = advanceGRU(gru!, prefixes: indices.map { prefixes[$0] })
            for (index, cache) in zip(indices, advanced) { caches[index] = cache }
        }
        return caches.map { $0! }
    }

    private func advanceGRU(_ model: HistoryGRU, prefixes: [RecurrentPrefix]) -> [CausalCache] {
        let input = stacked(prefixes.map { stacked($0.steps) })
        let existing = prefixes.map { prefix -> [MLXArray]? in
            guard let cache = prefix.cache else { return nil }
            guard case .gru(let states) = cache.state else {
                preconditionFailure("History cache uses a different temporal architecture")
            }
            return states
        }
        let prior: [MLXArray]?
        if existing.allSatisfy({ $0 == nil }) {
            prior = nil
        } else if prefixes.count == 1 {
            prior = existing[0]
        } else {
            let zero = MLXArray.zeros([1, width], dtype: .float32)
            prior = (0 ..< model.layerCount).map { layer in
                concatenated(existing.map { $0?[layer] ?? zero }, axis: 0)
            }
        }
        let states = model(input, initialStates: prior).states
        let readouts = policyLinear(readout, states.last!.asType(input.dtype))
        if let prefix = prefixes.first, prefixes.count == 1 {
            return [CausalCache(count: (prefix.cache?.count ?? 0) + prefix.steps.count,
                state: .gru(states), latest: readouts.reshaped(slots, width))]
        }
        return prefixes.enumerated().map { index, prefix in
            // Gather one row per cache so a long-lived run never pins the other runs' state allocation.
            let row = MLXArray([Int32(index)])
            return CausalCache(count: (prefix.cache?.count ?? 0) + prefix.steps.count,
                state: .gru(states.map { $0.take(row, axis: 0) }),
                latest: readouts.take(row, axis: 0).reshaped(slots, width))
        }
    }

    /// Returns [steps + 1, slots, width]. Output t reads settled steps 0..<t.
    public func readAll(_ stepVectors: MLXArray) throws -> MLXArray {
        try readPacked([stepVectors])[0]
    }

    /// Batches independent episodes, each shaped [settled steps, width].
    /// Right padding never contributes to a retained prefix readout.
    public func readPacked(_ episodes: [MLXArray]) throws -> [MLXArray] {
        let lengths = try episodes.enumerated().map {
            try requireTokenMatrix(
                $0.element, named: "episodes[\($0.offset)]", width: width, allowsEmpty: true)
        }
        guard let longest = lengths.max(), longest > 0 else {
            return episodes.map { emptyHistory(dtype: $0.dtype).expandedDimensions(axis: 0) }
        }

        let batch = stacked(episodes.map { transformerPad($0, to: longest, width: width) })
        let encoded = policyLinear(readout, encodePrefixBatch(batch)).reshaped(episodes.count, longest, slots, width)
        let start = emptyHistory(dtype: encoded.dtype).expandedDimensions(axis: 0)
        return lengths.enumerated().map { index, length in
            if length == 0 { return start }
            return concatenated([start, encoded[index, 0 ..< length]], axis: 0)
        }
    }

    private func encodePrefixBatch(_ steps: MLXArray) -> MLXArray {
        if let gru { return gru(steps).outputs }
        let positions = transformerPositions(length: steps.dim(1), width: width, dtype: steps.dtype)
        return temporal!(steps + positions)
    }

    func emptyHistory(dtype: DType) -> MLXArray {
        .zeros([slots, width], dtype: dtype)
    }
}
