import AutoSpireBridge
import AutoSpireCore
import Foundation
import MLX
import MLXNN

public struct PolicyDecision {
    public let scene: SceneRecords
    public let space: ActionSpace
    public let sceneVectors: MLXArray
    let rootLogProbabilities: MLXArray
    let domain: PolicyActionDomain
}

public struct SampledAction: Equatable, Sendable {
    public let action: CompleteAction
    public let logProbability: Double
}

struct PreparedPolicyActionInput {
    let host: PreparedPolicyHostActionInput
    let history: MLXArray
}

struct EncodedPolicyActionInput {
    let input: PreparedPolicyActionInput
    let scene: MLXArray
    let rootFeatures: MLXArray
}

struct PolicyDecisionBatch {
    let decisions: [PolicyDecision]
    let rootLogProbabilities: MLXArray
}

/// Shares the scene backbone across action scoring and action-conditioned entity targets.
public final class ScenePolicy: Module {
    public let encoder: EntityTokenEncoder
    public let hostPreparer: ScenePolicyHostPreparer
    public let history: HistoryTransformer
    let checkpointConfiguration: SceneModelConfiguration
    let checkpointVocabulary: EntityVocabulary
    private let backbone: SceneTransformer
    private let actionDecoder: ActionDecoderTransformer
    private let rootCandidate: Linear
    private let rootEnergy: Linear
    private let objectContext: Linear
    private let suffixQuery: Linear
    private let suffixCandidate: Linear
    private let width: Int

    public convenience init(
        vocabulary: EntityVocabulary, width: Int, heads: Int, historySlots: Int,
        historyLayers: Int, sceneLayers: Int, decoderLayers: Int
    ) throws {
        try self.init(vocabulary: vocabulary, configuration: SceneModelConfiguration(
            width: width, heads: heads, historySlots: historySlots,
            historyLayers: historyLayers, sceneLayers: sceneLayers, decoderLayers: decoderLayers))
    }

    init(vocabulary: EntityVocabulary, configuration: SceneModelConfiguration) throws {
        checkpointConfiguration = configuration
        checkpointVocabulary = vocabulary
        let width = configuration.width
        let heads = configuration.heads
        self.width = width
        let entityPreparation = try EntityTokenPreparation(vocabulary: vocabulary)
        hostPreparer = ScenePolicyHostPreparer(entities: entityPreparation, historySlots: configuration.historySlots)
        encoder = try EntityTokenEncoder(preparation: entityPreparation, width: width,
                                         computeDType: configuration.precision.dtype)
        history = HistoryTransformer(
            width: width, heads: heads, layers: configuration.historyLayers, slots: configuration.historySlots,
            architecture: configuration.historyArchitecture)
        backbone = SceneTransformer(width: width, heads: heads, layers: configuration.sceneLayers,
                                    precision: configuration.precision)
        actionDecoder = ActionDecoderTransformer(width: width, heads: heads, layers: configuration.decoderLayers)
        rootCandidate = Linear(6 * width, width)
        rootEnergy = Linear(width, 1)
        objectContext = Linear(width, width, bias: false)
        suffixQuery = Linear(width, width, bias: false)
        suffixCandidate = Linear(width, width, bias: false)
    }

    public func historyStep(_ tokens: [ModelToken]) throws -> MLXArray {
        try history.encodeStep(encoder(tokens))
    }

    func historySteps(_ steps: [[ModelToken]]) throws -> MLXArray {
        try history.encodeSteps(encoder.encodeBatched(steps))
    }

    public func prepare(scene: SceneRecords, space: ActionSpace, history readout: MLXArray) throws -> PolicyDecision {
        try prepareActions([prepareActionInput(scene: scene, space: space, history: readout)]).decisions[0]
    }

    func prepareActionInput(scene: SceneRecords, space: ActionSpace, history: MLXArray) throws -> PreparedPolicyActionInput {
        try backbone.validateActionLayout(sceneCount: scene.entities.count, history: history)
        let host = try hostPreparer.prepareActionInputForHistoryReadout(scene: scene, space: space)
        return PreparedPolicyActionInput(host: host, history: history)
    }

    func prepareActionInput(_ input: PreparedPolicyHostActionInput, history: MLXArray) throws -> PreparedPolicyActionInput {
        try backbone.validateActionLayout(sceneCount: input.sceneRecords.count, history: history)
        return PreparedPolicyActionInput(host: input, history: history)
    }

    func prepareActions(_ inputs: [PreparedPolicyActionInput]) throws -> PolicyDecisionBatch {
        let records = encoder.encodePreparedBatches(inputs.map(\.host.sceneRecords) + inputs.map(\.host.roots.features))
        return try prepareActions(encoded: inputs.enumerated().map { index, input in
            EncodedPolicyActionInput(input: input, scene: records[index], rootFeatures: records[inputs.count + index])
        })
    }

    func prepareActions(encoded inputs: [EncodedPolicyActionInput]) throws -> PolicyDecisionBatch {
        let views = inputs.map { encoded in
            backbone.actionView(scene: encoded.scene, history: encoded.input.history,
                                sceneRelations: encoded.input.host.sceneRelations)
        }
        let outputs = try backbone.forward(views)
        return actionDecisions(zip(inputs, outputs).map { encoded, output in
            let host = encoded.input.host
            return ActionReadout(scene: host.scene, space: host.space, sceneVectors: output.scene,
                                 queries: output.tail, roots: host.roots, features: encoded.rootFeatures)
        })
    }

    private struct ActionReadout {
        let scene: SceneRecords
        let space: ActionSpace
        let sceneVectors: MLXArray
        let queries: MLXArray
        let roots: PreparedPolicyRoots
        let features: MLXArray
    }

    private func actionDecisions(_ requests: [ActionReadout]) -> PolicyDecisionBatch {
        guard let first = requests.first else {
            return PolicyDecisionBatch(decisions: [], rootLogProbabilities: MLXArray.zeros([0], dtype: .float32))
        }
        let dtype = first.features.dtype
        let empty = MLXArray.zeros([1, width], dtype: dtype)
        let scene = concatenated([empty] + requests.map(\.sceneVectors), axis: 0)
        var sceneOffset = 1
        var featureOffset: Int32 = 0
        var sceneIndices: [Int32] = []
        var featureIndices: [Int32] = []
        var queryIndices: [Int32] = []
        let rootCounts = requests.map { $0.roots.domain.roots.count }
        for (index, request) in requests.enumerated() {
            sceneIndices += request.roots.scenePositions.map { position in
                position.map { Int32(sceneOffset + $0) } ?? 0
            }
            featureIndices += request.roots.slots.map { $0 == 0 ? 0 : featureOffset + $0 }
            queryIndices += Array(repeating: Int32(index), count: rootCounts[index])
            sceneOffset += request.sceneVectors.dim(0)
            featureOffset += Int32(request.features.dim(0))
        }
        let structural = concatenated(requests.map(\.features), axis: 0)
        let context = structural + policyLinear(objectContext, scene.take(MLXArray(sceneIndices), axis: 0))
        let slots = first.queries.dim(0)
        let candidates = concatenated([empty, context], axis: 0).take(MLXArray(featureIndices), axis: 0)
            .reshaped(queryIndices.count, slots, width)
        let owners = MLXArray(queryIndices)
        let queries = stacked(requests.map(\.queries)).take(owners, axis: 0)
        let logits = rootScores(candidates: candidates, queries: queries).asType(.float32)
        let probabilities: MLXArray
        if requests.count == 1 {
            probabilities = logSoftmax(logits)
        } else {
            let maxima = stopGradient(MLXArray.full([requests.count], values: MLXArray(-Float.infinity))
                .at[owners].maximum(logits))
            let centered = logits - maxima.take(owners, axis: 0)
            let totals = MLXArray.zeros([requests.count], dtype: .float32).at[owners].add(exp(centered))
            probabilities = centered - log(totals).take(owners, axis: 0)
        }
        var start = 0
        let decisions = requests.enumerated().map { index, request in
            let end = start + rootCounts[index]
            defer { start = end }
            return PolicyDecision(scene: request.scene, space: request.space, sceneVectors: request.sceneVectors,
                                  rootLogProbabilities: probabilities[start ..< end], domain: request.roots.domain)
        }
        return PolicyDecisionBatch(decisions: decisions, rootLogProbabilities: probabilities)
    }

    func rootScores(candidates: MLXArray, queries: MLXArray) -> MLXArray {
        let conditioned = candidates * queries
        let joint = concatenated([candidates, conditioned], axis: -1).reshaped(candidates.dim(0), 6 * width)
        return rootEnergy(gelu(policyLinear(rootCandidate, joint)).asType(.float32)).squeezed(axis: -1)
    }

    public func sample(_ decision: PolicyDecision, uniform: () -> Double) throws -> SampledAction {
        let initial = decision.rootLogProbabilities.asArray(Float.self)
        var cursor = try startSample(decision, logProbabilities: initial[...], uniform: uniform)
        while true {
            switch try cursor.advance() {
            case let .complete(action):
                return action
            case let .branch(choices):
                let probabilities = try suffixLogProbabilities(choices, prefix: cursor.prefix, decision: decision)
                    .asArray(Float.self)
                try select(choices, from: probabilities[...], cursor: &cursor, uniform: uniform)
            }
        }
    }

    func sample(
        _ batch: PolicyDecisionBatch, randomSeeds: [UInt64], didReadBack: (Duration) -> Void = { _ in }
    ) -> [Result<SampledAction, any Error>] {
        precondition(batch.decisions.count == randomSeeds.count)
        guard !batch.decisions.isEmpty else { return [] }
        var results = Array<Result<SampledAction, any Error>?>(repeating: nil, count: batch.decisions.count)
        typealias Pending = (position: Int, cursor: SamplingCursor, random: PolicyRandom)
        var pending: [Pending] = []
        var started = ContinuousClock.now
        let rootProbabilities = batch.rootLogProbabilities.asArray(Float.self)
        didReadBack(started.duration(to: .now))
        var start = 0
        for (index, decision) in batch.decisions.enumerated() {
            let end = start + decision.domain.roots.count
            defer { start = end }
            do {
                var random = PolicyRandom(seed: randomSeeds[index])
                let cursor = try startSample(decision, logProbabilities: rootProbabilities[start ..< end]) {
                    Double.random(in: 0..<1, using: &random)
                }
                pending.append((index, cursor, random))
            } catch {
                results[index] = .failure(error)
            }
        }
        while !pending.isEmpty {
            var wave: [(row: Pending, choices: [ActionToken], logProbabilities: MLXArray)] = []
            for var row in pending {
                do {
                    switch try row.cursor.advance() {
                    case let .complete(action):
                        results[row.position] = .success(action)
                    case let .branch(choices):
                        let logProbabilities = try suffixLogProbabilities(
                            choices, prefix: row.cursor.prefix, decision: row.cursor.decision)
                        wave.append((row, choices, logProbabilities))
                    }
                } catch {
                    results[row.position] = .failure(error)
                }
            }
            pending.removeAll(keepingCapacity: true)
            guard !wave.isEmpty else { break }
            // All requests at a branching prefix can be evaluated before the next draw.
            let distributions = wave.map(\.logProbabilities)
            started = .now
            let logProbabilities = (distributions.count == 1 ? distributions[0] : concatenated(distributions, axis: 0))
                .asArray(Float.self)
            didReadBack(started.duration(to: .now))
            start = 0
            for (row, choices, _) in wave {
                let end = start + choices.count
                defer { start = end }
                var row = row
                var random = row.random
                do {
                    try select(choices, from: logProbabilities[start ..< end], cursor: &row.cursor) {
                        Double.random(in: 0..<1, using: &random)
                    }
                    row.random = random
                    pending.append(row)
                } catch {
                    results[row.position] = .failure(error)
                }
            }
        }
        return results.map { $0! }
    }

    private enum SamplingProgress {
        case complete(SampledAction)
        case branch([ActionToken])
    }

    private struct SamplingCursor {
        let decision: PolicyDecision
        let root: PolicyActionRoot
        var prefix: [ActionToken]
        var logProbability: Double

        mutating func advance() throws -> SamplingProgress {
            switch root {
            case let .finite(action, _):
                return .complete(SampledAction(action: action, logProbability: logProbability))
            case let .composition(root):
                while true {
                    switch decision.space.inspect(root: root, prefix: prefix) {
                    case let .complete(action):
                        return .complete(SampledAction(action: action, logProbability: logProbability))
                    case .invalid:
                        throw ModelInputError.invalidAction("Decoder reached an invalid legal prefix")
                    case let .branch(choices):
                        guard choices.count == 1 else { return .branch(choices) }
                        prefix.append(choices[0])
                    }
                }
            }
        }
    }

    private func startSample(
        _ decision: PolicyDecision, logProbabilities: ArraySlice<Float>, uniform: () -> Double
    ) throws -> SamplingCursor {
        let index = try choose(logProbabilities, uniform: uniform)
        let root = decision.domain.roots[index]
        return SamplingCursor(decision: decision, root: root, prefix: root.prefix,
                              logProbability: Double(logProbabilities[logProbabilities.startIndex + index]))
    }

    private func select(
        _ choices: [ActionToken], from logProbabilities: ArraySlice<Float>, cursor: inout SamplingCursor,
        uniform: () -> Double
    ) throws {
        let index = try choose(logProbabilities, uniform: uniform)
        cursor.prefix.append(choices[index])
        cursor.logProbability += Double(logProbabilities[logProbabilities.startIndex + index])
    }

    /// Differentiable teacher-forced probability of the exact same full action sampled online.
    public func logProbability(of action: CompleteAction, in decision: PolicyDecision) throws -> MLXArray {
        guard let index = decision.domain.index(of: action) else {
            throw ModelInputError.invalidAction("Action has no unique legal root")
        }
        var probability = decision.rootLogProbabilities[index]
        guard case .composition(let root) = decision.domain.roots[index] else { return probability }
        guard let sequence = decision.space.tokens(for: action) else {
            throw ModelInputError.invalidAction("Recorded action has no canonical continuation")
        }
        var prefix = root.prefix
        for token in sequence.dropFirst(prefix.count) {
            guard case .branch(let options) = decision.space.inspect(root: root, prefix: prefix),
                  let index = options.firstIndex(of: token) else {
                throw ModelInputError.invalidAction("Recorded action is outside its legal continuation")
            }
            if options.count > 1 {
                probability = probability + (try suffixLogProbabilities(options, prefix: prefix, decision: decision))[index]
            }
            prefix.append(token)
        }
        guard decision.space.inspect(root: root, prefix: prefix) == .complete(action) else {
            throw ModelInputError.invalidAction("Recorded action lacks its terminal parameter")
        }
        return probability
    }

    public func predictDifference(
        scene: SceneRecords, history readout: MLXArray, action: [ModelActionToken]
    ) throws -> MLXArray {
        guard !action.isEmpty else { throw ModelInputError.invalidAction("Difference prediction requires a complete action") }
        let view = try differenceView(scene: scene, encoded: sceneInput(scene), history: readout, action: action)
        return try backbone.forward([view])[0].scene
    }

    /// Missing targets are masked by gathering only slots backed by evidence.
    public func differenceLoss(
        scene: SceneRecords, history readout: MLXArray, action: [ModelActionToken],
        targets: [EntityAddress: ModelToken]
    ) throws -> MLXArray {
        guard !targets.isEmpty else { return MLXArray(Float(0)) }
        let predicted = try predictDifference(scene: scene, history: readout, action: action)
        let (positions, records) = try hostPreparer.prepareDifferenceTargets(scene: scene, targets: targets)
        return differenceLosses([DifferenceReadout(
            predicted: predicted, positions: positions, target: encoder.encodePrepared(records))])[0]
    }

    private struct DifferenceReadout {
        let predicted: MLXArray
        let positions: [Int32]
        let target: MLXArray
    }

    private func differenceLosses(_ requests: [DifferenceReadout]) -> [MLXArray] {
        guard !requests.isEmpty else { return [] }
        var offset: Int32 = 0
        var positions: [Int32] = []
        var owners: [Int32] = []
        let counts = requests.map { $0.positions.count }
        for (index, request) in requests.enumerated() {
            positions += request.positions.map { $0 + offset }
            owners += Array(repeating: Int32(index), count: counts[index])
            offset += Int32(request.predicted.dim(0))
        }
        let selected = concatenated(requests.map(\.predicted), axis: 0)
            .take(MLXArray(positions), axis: 0).asType(.float32)
        // Each decision receives its own mean over the evidenced positions, with a fixed label-side encoder.
        let target = stopGradient(concatenated(requests.map(\.target), axis: 0).asType(.float32))
        let squared = mean(square(selected - target), axis: -1)
        let totals = MLXArray.zeros([requests.count], dtype: .float32).at[MLXArray(owners)].add(squared)
        let losses = totals / MLXArray(counts.map(Float.init))
        return requests.indices.map { losses[$0] }
    }

    private func differenceView(
        scene: SceneRecords, encoded: MLXArray, history: MLXArray, action: [ModelActionToken]
    ) throws -> SceneForwardInput {
        SceneForwardInput(scene: encoded, history: history, tail: try encoder(action.map(\.token)),
                          sceneRelations: scene.attentionRelations,
                          actionRelations: ActionRecords.attentionRelations(action))
    }

    func trainingOutputs(
        for steps: [PolicyTrainingStep], history: [MLXArray], includePolicy: [Bool], includeDifference: Bool
    ) throws -> (policy: [MLXArray?], difference: [MLXArray?]) {
        precondition(steps.count == history.count && steps.count == includePolicy.count)
        let prepared = try steps.indices.map {
            try prepareTrainingStep(steps[$0], includePolicy: includePolicy[$0], includeDifference: includeDifference)
        }
        return try trainingOutputs(
            for: prepared, history: history, includePolicy: includePolicy, includeDifference: includeDifference)
    }

    func prepareTrainingStep(
        _ step: PolicyTrainingStep, includePolicy: Bool = true, includeDifference: Bool = true
    ) throws -> PreparedPolicyTrainingStep {
        try hostPreparer.prepareTrainingStep(step, includePolicy: includePolicy, includeDifference: includeDifference)
    }

    func trainingOutputs(
        for steps: [PreparedPolicyTrainingStep], history: [MLXArray], includePolicy: [Bool], includeDifference: Bool,
        profile: ((String, [MLXArray]) -> Void)? = nil
    ) throws -> (policy: [MLXArray?], difference: [MLXArray?]) {
        precondition(steps.count == history.count && steps.count == includePolicy.count)
        typealias PolicyRequest = (step: Int, view: Int, roots: PreparedPolicyRoots, features: Int)
        typealias DifferenceRequest = (step: Int, view: Int, positions: [Int32], target: Int)
        var records: [PreparedEntityTokens] = []
        func append(_ input: PreparedEntityTokens) -> Int {
            defer { records.append(input) }
            return records.count
        }
        var requests: [(index: Int, scene: Int, action: Int?)] = []
        var policyRequests: [PolicyRequest] = []
        var differenceRequests: [DifferenceRequest] = []
        var viewCount = 0
        for (index, step) in steps.enumerated() {
            let roots = includePolicy[index] ? step.roots : nil
            let difference = includeDifference ? step.difference : nil
            precondition(!includePolicy[index] || roots != nil)
            precondition(!includeDifference || step.step.targets.isEmpty || difference != nil)
            guard roots != nil || difference != nil else { continue }
            let scene = append(step.scene)
            if let roots {
                policyRequests.append((index, viewCount, roots, append(roots.features)))
                viewCount += 1
            }
            let action = difference.map { difference in
                differenceRequests.append((index, viewCount, difference.positions, append(difference.targets)))
                viewCount += 1
                return append(difference.action)
            }
            requests.append((index, scene, action))
        }
        let encoded = encoder.encodePreparedBatches(records)
        profile?("entity_encoding", encoded)
        var views: [SceneForwardInput] = []
        for (index, scene, action) in requests {
            let item = steps[index]
            let sceneRelations = item.sceneRelations
            if includePolicy[index] {
                views.append(backbone.actionView(
                    scene: encoded[scene], history: history[index], sceneRelations: sceneRelations))
            }
            if let action, let difference = item.difference {
                views.append(SceneForwardInput(scene: encoded[scene], history: history[index], tail: encoded[action],
                                              sceneRelations: sceneRelations, actionRelations: difference.relations))
            }
        }
        let outputs = try backbone.forward(views)
        profile?("scene_backbone", outputs.flatMap { [$0.scene, $0.tail] })
        var policy = Array<MLXArray?>(repeating: nil, count: steps.count)
        var difference = policy
        let decisions = actionDecisions(policyRequests.map { request in
            let step = steps[request.step].step
            let output = outputs[request.view]
            return ActionReadout(scene: step.scene, space: step.space, sceneVectors: output.scene,
                                 queries: output.tail, roots: request.roots, features: encoded[request.features])
        })
        for (request, decision) in zip(policyRequests, decisions.decisions) {
            policy[request.step] = try logProbability(of: steps[request.step].step.action, in: decision)
        }
        profile?("action_heads", policy.compactMap { $0 })
        let losses = differenceLosses(differenceRequests.map { request in
            DifferenceReadout(predicted: outputs[request.view].scene, positions: request.positions,
                              target: encoded[request.target])
        })
        for (request, loss) in zip(differenceRequests, losses) {
            difference[request.step] = loss
        }
        profile?("difference_heads", losses)
        return (policy, difference)
    }

    private func sceneInput(_ scene: SceneRecords) throws -> MLXArray {
        try encoder.encodePrepared(hostPreparer.prepareScene(scene))
    }

    private func contextualFeatures(_ features: [ModelActionToken], sceneVectors: MLXArray) throws -> MLXArray {
        let structural = try encoder(features.map(\.token))
        let missing = sceneVectors.dim(0)
        let table = concatenated([sceneVectors, MLXArray.zeros([1, width], dtype: sceneVectors.dtype)])
        let indices = MLXArray(features.map { Int32($0.scenePosition ?? missing) })
        return structural + policyLinear(objectContext, table.take(indices, axis: 0))
    }

    private func suffixLogProbabilities(
        _ options: [ActionToken], prefix: [ActionToken], decision: PolicyDecision
    ) throws -> MLXArray {
        let prefixFeatures = try prefix.map { try ActionRecords.feature($0, scene: decision.scene) }
        let candidateFeatures = try options.map { try ActionRecords.feature($0, scene: decision.scene) }
        let contextual = try contextualFeatures(prefixFeatures + candidateFeatures, sceneVectors: decision.sceneVectors)
        let state = try actionDecoder(prefix: contextual[0 ..< prefix.count], scene: decision.sceneVectors)
        let query = policyLinear(suffixQuery, state[prefix.count - 1]).asType(.float32)
        let candidates = policyLinear(suffixCandidate, contextual[prefix.count...]).asType(.float32)
        return logSoftmax(sum(candidates * query, axis: -1) / Float(width).squareRoot())
    }

    private func choose(_ probabilities: ArraySlice<Float>, uniform: () -> Double) throws -> Int {
        guard !probabilities.isEmpty, probabilities.allSatisfy(\.isFinite) else {
            throw ModelInputError.invalidAction("Expected a nonempty finite legal probability distribution")
        }
        if probabilities.count == 1 { return 0 }
        let draw = uniform()
        guard draw >= 0, draw < 1 else {
            throw ModelInputError.invalidAction("Expected a uniform draw in [0, 1)")
        }
        let weights = probabilities.map { Foundation.exp(Double($0)) }
        var remaining = draw * weights.reduce(0, +)
        for (index, weight) in weights.enumerated() {
            remaining -= weight
            if remaining < 0 { return index }
        }
        return weights.count - 1
    }
}
