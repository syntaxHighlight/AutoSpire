import Foundation
import MLX
import MLXNN

struct SceneForwardInput {
    let scene: MLXArray
    let history: MLXArray
    let tail: MLXArray?
    let sceneRelations: [SceneRelation]
    let actionRelations: [ActionSceneRelation]
}

/// The shared scene backbone. An action forward omits the selected action.
/// A difference forward supplies it so scene positions can attend to all of its tokens.
public final class SceneTransformer: Module {
    public let width: Int

    @ParameterInfo(key: "segment_embeddings") private var segmentEmbeddings: MLXArray
    @ParameterInfo(key: "action_queries") private var actionQueries: MLXArray
    @ParameterInfo(key: "relation_weights") private var relationWeights: MLXArray
    private let layers: PolicyTransformerStack
    private let precision: PolicyPrecision

    public init(
        width: Int, heads: Int, layers: Int, feedForwardWidth: Int? = nil, precision: PolicyPrecision = .float32
    ) {
        let hidden = transformerFeedForwardWidth(
            width: width, heads: heads, layers: layers, requested: feedForwardWidth)
        self.width = width
        self.precision = precision
        _segmentEmbeddings.wrappedValue = MLXRandom.normal([3, width], scale: 1 / sqrt(Float(width)))
        _actionQueries.wrappedValue = MLXRandom.normal(
            [ScenePolicyHostPreparer.actionReadoutSlots, width], scale: 1 / sqrt(Float(width)))
        _relationWeights.wrappedValue = MLXRandom.normal([sceneAttentionRelationCount, heads], scale: 0.1)
        self.layers = PolicyTransformerStack(
            width: width, heads: heads, layers: layers, feedForwardWidth: hidden, causal: false)
        super.init()
    }

    /// Returns only the final-layer scene positions in their original order.
    /// Callers include any declared container or additional output positions in `scene`.
    public func callAsFunction(
        scene: MLXArray, history: MLXArray, action: MLXArray? = nil,
        sceneRelations: [SceneRelation] = [], actionRelations: [ActionSceneRelation] = []
    ) throws -> MLXArray {
        try forward([SceneForwardInput(
            scene: scene, history: history, tail: action, sceneRelations: sceneRelations,
            actionRelations: actionRelations)])[0].scene
    }

    /// The operation and two parameter queries share one forward with the scene rows.
    public func actionReadout(
        scene: MLXArray, history: MLXArray, sceneRelations: [SceneRelation] = []
    ) throws -> (scene: MLXArray, queries: MLXArray) {
        let output = try forward([actionView(scene: scene, history: history, sceneRelations: sceneRelations)])[0]
        return (output.scene, output.tail)
    }

    func actionView(scene: MLXArray, history: MLXArray, sceneRelations: [SceneRelation]) -> SceneForwardInput {
        SceneForwardInput(scene: scene, history: history, tail: actionQueries,
                          sceneRelations: sceneRelations, actionRelations: [])
    }

    var actionSlotCount: Int { actionQueries.dim(0) }

    func validateActionLayout(sceneCount: Int, history: MLXArray) throws {
        let historyCount = try requireTokenMatrix(history, named: "history", width: width, allowsEmpty: true)
        _ = try scenePairCount(historyCount + sceneCount + actionSlotCount)
    }

    private struct Segment {
        let tokens: MLXArray
        let historyLength: Int
        let sceneLength: Int
        let tailLength: Int
        let edges: [PackedSceneEdge]

        var length: Int { historyLength + sceneLength + tailLength }

        func output(in encoded: MLXArray, start: Int) -> (scene: MLXArray, tail: MLXArray) {
            let sceneStart = start + historyLength
            let sceneEnd = sceneStart + sceneLength
            return (encoded[sceneStart ..< sceneEnd], encoded[sceneEnd ..< (sceneEnd + tailLength)])
        }
    }

    private func assemble(_ input: SceneForwardInput) throws -> Segment {
        let sceneLength = try requireTokenMatrix(input.scene, named: "scene", width: width)
        let historyLength = try requireTokenMatrix(
            input.history, named: "history", width: width, allowsEmpty: true)
        let tailLength = try input.tail.map { try requireTokenMatrix($0, named: "action", width: width) } ?? 0
        _ = try scenePairCount(historyLength + sceneLength + tailLength)

        let dtype = precision == .bfloat16 ? .bfloat16 : input.scene.dtype
        let embeddings = segmentEmbeddings.asType(dtype)
        var tokens = [
            input.history.asType(dtype) + embeddings[0],
            input.scene.asType(dtype) + embeddings[1],
        ]
        if let tail = input.tail {
            tokens.append(tail.asType(dtype) + embeddings[2])
        }
        let edges = try sceneAttentionEdges(historyCount: historyLength, sceneCount: sceneLength,
                                           actionCount: tailLength, sceneRelations: input.sceneRelations,
                                           actionRelations: input.actionRelations)
        return Segment(tokens: concatenated(tokens, axis: 0), historyLength: historyLength,
                       sceneLength: sceneLength, tailLength: tailLength, edges: edges)
    }

    func forward(_ inputs: [SceneForwardInput]) throws -> [(scene: MLXArray, tail: MLXArray)] {
        let segments = try inputs.map(assemble)
        // The tiled route retains a compact forward bias for each segment.
        // Use both budgets so a few large scenes cannot overfill the same pack.
        let tokenBudget = 2_048
        let pairBudget = 262_144
        if precision == .float32 {
            return runDense(segments, tokenBudget: tokenBudget, pairBudget: pairBudget)
        }
        let qkvProjections = layers.packedProjections(dtype: .bfloat16)
        var results: [(scene: MLXArray, tail: MLXArray)] = []
        var start = 0
        while start < segments.count {
            var end = start + 1
            var tokens = segments[start].length
            var pairs = tokens * tokens
            while end < segments.count {
                let next = segments[end].length
                guard tokens + next <= tokenBudget, pairs + next * next <= pairBudget else { break }
                tokens += next
                pairs += next * next
                end += 1
            }
            results += try runPack(segments[start..<end], qkvProjections: qkvProjections)
            start = end
        }
        return results
    }

    private func runDense(
        _ segments: [Segment], tokenBudget: Int, pairBudget: Int
    ) -> [(scene: MLXArray, tail: MLXArray)] {
        var results = Array<(scene: MLXArray, tail: MLXArray)?>(repeating: nil, count: segments.count)
        let byLength = Dictionary(grouping: segments.indices) { segments[$0].length }
        for length in byLength.keys.sorted() {
            let indices = byLength[length, default: []]
            let limit = max(1, min(tokenBudget / length, pairBudget / (length * length)))
            for start in stride(from: 0, to: indices.count, by: limit) {
                let batch = indices[start ..< min(start + limit, indices.count)]
                let inputs = stacked(batch.map { segments[$0].tokens })
                let biases = batch.map { denseSceneBias(edges: segments[$0].edges, length: length, weights: relationWeights) }
                let relationBias: MLXArray?
                if biases.contains(where: { $0 != nil }) {
                    let zero = MLXArray.zeros([relationWeights.dim(1), length, length], dtype: relationWeights.dtype)
                    relationBias = stacked(biases.map { $0 ?? zero })
                } else {
                    relationBias = nil
                }
                let encoded = layers(inputs, relationBias: relationBias)
                for (row, index) in batch.enumerated() {
                    results[index] = segments[index].output(in: encoded[row], start: 0)
                }
            }
        }
        return results.map { $0! }
    }

    private func runPack(
        _ segments: ArraySlice<Segment>, qkvProjections: [MLXArray]
    ) throws -> [(scene: MLXArray, tail: MLXArray)] {
        let edges = segments.enumerated().flatMap { segment, input in
            input.edges.map { PackedSceneEdge(segment: segment, source: $0.source, target: $0.target, kind: $0.kind) }
        }
        let layout = try PackedSceneAttentionLayout(lengths: segments.map(\.length), edges: edges)
        let encoded = layers.packed(concatenated(segments.map(\.tokens), axis: 0),
                                    attention: layout.bind(relationWeights: relationWeights),
                                    qkvProjections: qkvProjections)
        var position = 0
        return segments.map { segment in
            defer { position += segment.length }
            return segment.output(in: encoded, start: position)
        }
    }
}

func scenePairCount(_ length: Int) throws -> Int {
    let (pairs, overflow) = length.multipliedReportingOverflow(by: length)
    guard !overflow, pairs <= Int(Int32.max) else { throw PackedSceneAttentionError.invalidLengths }
    return pairs
}

private let powerRelationCount = SceneRelation.Kind.allCases.count
let sceneAttentionRelationCount = powerRelationCount + 2 * ActionReferenceRole.allCases.count

/// Build a shared per-head bias for one `[history, scene, action]` forward.
/// Published positions are local to their original segment.
func sceneAttentionBias(
    historyCount: Int, sceneCount: Int, actionCount: Int,
    sceneRelations: [SceneRelation], actionRelations: [ActionSceneRelation], weights: MLXArray
) throws -> MLXArray? {
    let edges = try sceneAttentionEdges(historyCount: historyCount, sceneCount: sceneCount, actionCount: actionCount,
                                       sceneRelations: sceneRelations, actionRelations: actionRelations)
    return denseSceneBias(edges: edges, length: historyCount + sceneCount + actionCount, weights: weights)
}

private func sceneAttentionEdges(
    historyCount: Int, sceneCount: Int, actionCount: Int,
    sceneRelations: [SceneRelation], actionRelations: [ActionSceneRelation]
) throws -> [PackedSceneEdge] {
    let actionStart = historyCount + sceneCount
    var edges: [PackedSceneEdge] = []
    func append(_ source: Int, _ target: Int, _ type: Int) {
        edges.append(PackedSceneEdge(segment: 0, source: source, target: target, kind: type))
    }

    var seenScene: Set<SceneRelation> = []
    for edge in sceneRelations where seenScene.insert(edge).inserted {
        guard (0 ..< sceneCount).contains(edge.source), (0 ..< sceneCount).contains(edge.target) else {
            throw TransformerInputError.invalidSceneRelation(edge)
        }
        append(historyCount + edge.source, historyCount + edge.target, edge.kind.rawValue)
    }
    var seenAction: Set<ActionSceneRelation> = []
    for edge in actionRelations where seenAction.insert(edge).inserted {
        guard (0 ..< actionCount).contains(edge.actionPosition), (0 ..< sceneCount).contains(edge.scenePosition) else {
            throw TransformerInputError.invalidActionRelation(edge)
        }
        let action = actionStart + edge.actionPosition
        let scene = historyCount + edge.scenePosition
        let forward = powerRelationCount + 2 * edge.role.rawValue
        append(action, scene, forward)
        append(scene, action, forward + 1)
    }
    return edges
}

private func denseSceneBias(edges: [PackedSceneEdge], length: Int, weights: MLXArray) -> MLXArray? {
    guard !edges.isEmpty else { return nil }
    let heads = weights.dim(1)
    let offsets = MLXArray(edges.map { Int32($0.source * length + $0.target) })
    let values = weights.take(MLXArray(edges.map { Int32($0.kind) }), axis: 0)
    return MLXArray.zeros([length * length, heads], dtype: weights.dtype)
        .at[offsets].add(values).reshaped(length, length, heads).transposed(2, 0, 1)
}

/// Contextualizes an action prefix in its own causal stack while reusing the
/// already-computed scene positions. The caller supplies and scores legal candidates.
public final class ActionDecoderTransformer: Module {
    public let width: Int

    private let layers: PolicyTransformerStack

    public init(width: Int, heads: Int, layers: Int, feedForwardWidth: Int? = nil) {
        let hidden = transformerFeedForwardWidth(
            width: width, heads: heads, layers: layers, requested: feedForwardWidth)
        self.width = width
        self.layers = PolicyTransformerStack(
            width: width, heads: heads, layers: layers, feedForwardWidth: hidden, causal: true,
            attendsToMemory: true)
        super.init()
    }

    public func callAsFunction(prefix: MLXArray, scene: MLXArray) throws -> MLXArray {
        let length = try requireTokenMatrix(prefix, named: "prefix", width: width)
        try requireTokenMatrix(scene, named: "scene", width: width)
        let positions = transformerPositions(length: length, width: width, dtype: prefix.dtype)
        return layers(
            (prefix + positions).expandedDimensions(axis: 0),
            memory: scene.expandedDimensions(axis: 0))[0]
    }
}
