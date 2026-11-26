import AutoSpireBridge
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct GRPORollout: Sendable {
    public let steps: [PolicyTrainingStep]
    public let reward: Double
    /// Indexed by settled step. Only decisions with a choice contribute to the objective.
    public let behaviorLogProbabilities: [Double]
    public let referenceLogProbabilities: [Double]?

    public init(
        steps: [PolicyTrainingStep], reward: Double, behaviorLogProbabilities: [Double],
        referenceLogProbabilities: [Double]? = nil
    ) {
        self.steps = steps
        self.reward = reward
        self.behaviorLogProbabilities = behaviorLogProbabilities
        self.referenceLogProbabilities = referenceLogProbabilities
    }
}

/// Immutable host columns for one verified trajectory, independent of group advantages and model weights.
public struct GRPOPreparedEpisode: Sendable {
    public let steps: [PolicyTrainingStep]
    fileprivate let inputs: [PreparedPolicyTrainingStep]
    fileprivate let history: [PreparedEntityTokens]
    fileprivate let layout: GRPOHostLayout
}

public struct GRPOPreparedRollout: Sendable {
    public let episode: GRPOPreparedEpisode
    public let reward: Double
    public let behaviorLogProbabilities: [Double]
    public let referenceLogProbabilities: [Double]?

    public init(
        episode: GRPOPreparedEpisode, reward: Double, behaviorLogProbabilities: [Double],
        referenceLogProbabilities: [Double]? = nil
    ) {
        self.episode = episode
        self.reward = reward
        self.behaviorLogProbabilities = behaviorLogProbabilities
        self.referenceLogProbabilities = referenceLogProbabilities
    }
}

struct GRPOHostLayout: Equatable, Sendable {
    let vocabularyID: String
    let historySlots: Int
    let actionSlots: Int

    init(_ preparer: ScenePolicyHostPreparer) {
        vocabularyID = preparer.vocabularyID
        historySlots = preparer.historySlots
        actionSlots = preparer.actionSlotCount
    }
}

extension ScenePolicyHostPreparer {
    func prepareVerifiedGRPOEpisode(_ run: VerifiedLiveRun, cached: GRPOCachedRun?, includeDifference: Bool,
                                    use: inout GRPOHostColumnUse) throws -> GRPOPreparedEpisode {
        let layout = GRPOHostLayout(self)
        let matched = cached?.layout == layout ? cached : nil
        if cached != nil && matched == nil { use.mismatches += 1 }
        var steps: [PolicyTrainingStep] = []
        var inputs: [PreparedPolicyTrainingStep] = []
        var history: [PreparedEntityTokens] = []
        let count = run.settledHistory.count
        steps.reserveCapacity(count)
        inputs.reserveCapacity(count)
        history.reserveCapacity(max(0, count - 1))
        try visitVerifiedHistory(run, cachedScene: { ref, observation in
            guard let decision = matched?.decisions[ref.revision], decision.snapshot.ref == ref,
                  decision.snapshot.observation == observation else { return nil }
            return decision.input.scene
        }) { entry, before, after, isLast in
            let revision = entry.before.revision
            let decision = matched?.decisions[revision]
            let transition = matched?.transitions[revision]
            let online = decision?.matches(entry) == true ? decision?.input : nil
            let settled = transition?.matches(entry) == true ? transition : nil
            if decision != nil && online == nil { use.mismatches += 1 }
            if transition != nil && settled == nil { use.mismatches += 1 }
            if online != nil { use.decisions += 1 } else { use.rebuiltDecisions += 1 }
            if settled != nil { use.transitions += 1 } else { use.rebuiltTransitions += 1 }
            let step = try PolicyTrainingStep(entry: entry, before: before, after: after, history: settled?.history)
            steps.append(step)
            inputs.append(try prepareTrainingStep(step, includePolicy: step.space.hasChoice,
                                                  includeDifference: includeDifference, reusing: online))
            if !isLast { history.append(try settled?.columns ?? prepareHistoryStep(step.historyTokens)) }
        }
        return GRPOPreparedEpisode(steps: steps, inputs: inputs, history: history, layout: layout)
    }
}

public extension ScenePolicyHostPreparer {
    func prepareGRPOEpisode(
        steps: [PolicyTrainingStep], includePolicy: Bool = true, includeDifference: Bool = true
    ) throws -> GRPOPreparedEpisode {
        let inputs = try steps.map { step in
            try prepareTrainingStep(
                step, includePolicy: includePolicy && step.space.hasChoice,
                includeDifference: includeDifference && !step.targets.isEmpty)
        }
        let history = try steps.dropLast().map { try prepareHistoryStep($0.historyTokens) }
        return GRPOPreparedEpisode(steps: steps, inputs: inputs, history: history, layout: GRPOHostLayout(self))
    }
}

public struct GRPOOptions: Sendable {
    public let clipEpsilon: Float
    public let differenceWeight: Float
    public let klWeight: Float
    public let behaviorLogProbabilityTolerance: Float
    public let decisionsPerGradientBlock: Int

    public init(
        clipEpsilon: Float = 0.2, differenceWeight: Float = 0.5, klWeight: Float = 0,
        behaviorLogProbabilityTolerance: Float = 1e-4, decisionsPerGradientBlock: Int = 16
    ) {
        self.clipEpsilon = clipEpsilon
        self.differenceWeight = differenceWeight
        self.klWeight = klWeight
        self.behaviorLogProbabilityTolerance = behaviorLogProbabilityTolerance
        self.decisionsPerGradientBlock = decisionsPerGradientBlock
    }
}

public enum GRPOHistoryGradientStrategy: String, Encodable, Sendable {
    case blockRecompute
    case episodeAdjoint
}

/// Optional limits for gradient batches that span independent episodes.
public struct GRPODeviceBatchBudget: Codable, Sendable {
    public let maximumEpisodes: Int
    public let maximumSceneTokens: Int
    public let maximumSceneAttentionPairs: Int
    public let maximumHistorySteps: Int
    public let maximumHistoryFieldRows: Int
    public let maximumHistoryAttentionPairs: Int
    /// Estimated live activation budget for a recurrent policy's scene gradient batch.
    public let maximumSceneActivationBytes: Int?
    /// Maximum number of padded episode-by-step cells in a recurrent history batch.
    public let maximumHistoryRecurrentCells: Int?

    public init(
        maximumEpisodes: Int = 4, maximumSceneTokens: Int = 16_384,
        maximumSceneAttentionPairs: Int = 2_097_152, maximumHistorySteps: Int = 256,
        maximumHistoryFieldRows: Int = 262_144, maximumHistoryAttentionPairs: Int = 32_768,
        maximumSceneActivationBytes: Int? = nil, maximumHistoryRecurrentCells: Int? = nil
    ) {
        self.maximumEpisodes = maximumEpisodes
        self.maximumSceneTokens = maximumSceneTokens
        self.maximumSceneAttentionPairs = maximumSceneAttentionPairs
        self.maximumHistorySteps = maximumHistorySteps
        self.maximumHistoryFieldRows = maximumHistoryFieldRows
        self.maximumHistoryAttentionPairs = maximumHistoryAttentionPairs
        self.maximumSceneActivationBytes = maximumSceneActivationBytes
        self.maximumHistoryRecurrentCells = maximumHistoryRecurrentCells
    }
}

public struct GRPOMetrics: Codable, Sendable {
    public let loss: Float
    public let policyLoss: Float
    public let differenceLoss: Float
    public let referenceKL: Float
    public let maxBehaviorLogProbabilityError: Float
    public let clipFraction: Float
    public let groupCount: Int
    public let tiedGroupCount: Int
    public let policyDecisionCount: Int
    public let policyObjectiveDecisionCount: Int
    public let differenceDecisionCount: Int
    public let differenceOnlyDecisionCount: Int
    public let didUpdate: Bool
}

/// Weight-independent inputs shared by all optimization epochs of a collected round.
public struct GRPOPreparedTraining: Sendable {
    fileprivate let batch: GRPOBatch
    fileprivate let options: GRPOOptions
    fileprivate let layout: GRPOHostLayout

    public var modelRootCounts: [Int] {
        batch.episodes.flatMap { episode in
            episode.inputs.indices.map { index in
                episode.hasChoice(at: index) ? (episode.inputs[index].roots?.domain.roots.count ?? 0) : 0
            }
        }
    }

    public var composedActionCount: Int {
        batch.episodes.reduce(0) { count, episode in
            count + episode.inputs.indices.count { index in
                guard episode.hasChoice(at: index) else { return false }
                let input = episode.inputs[index]
                guard let domain = input.roots?.domain, let root = domain.index(of: input.step.action) else {
                    return false
                }
                if case .composition = domain.roots[root] { return true }
                return false
            }
        }
    }

    public var historyFieldRowsByEpisode: [Int] {
        batch.episodes.map { episode in episode.history.reduce(0) { $0 + $1.recordCount } }
    }
}

public final class GRPOProfile: Encodable {
    public struct MemoryInterval: Encodable {
        public let activeBeforeBytes: Int
        public let activeAfterBytes: Int
        public let peakActiveBytes: Int
        public let incrementalPeakBytes: Int
    }

    public struct SceneBatch: Encodable {
        public let episodeWidth: Int
        public let decisions: Int
        public let sceneLengths: [Int]
        public let tokens: Int
        public let attentionPairs: Int
        public let estimatedActivationBytes: Int
        public let historyRecomputed: Bool
        public let wallSeconds: Double
        public let memory: MemoryInterval
        public let forwardMemory: MemoryInterval?
        public let backwardMemory: MemoryInterval?
    }

    public let synchronizedStages: Bool
    public private(set) var seconds: [String: Double] = [:]
    public private(set) var counts: [String: Int] = [:]
    public private(set) var sceneBatches: [SceneBatch] = []
    public private(set) var stageMemory: [String: [MemoryInterval]] = [:]
    public private(set) var peakActiveBytes = 0

    /// In synchronized diagnostics, every measured interval resets the process-wide
    /// MLX peak. Use `peakActiveBytes` for the high watermark across those intervals.
    public init(synchronizedStages: Bool = false) {
        self.synchronizedStages = synchronizedStages
    }

    fileprivate func record(_ phase: String, since start: ContinuousClock.Instant) {
        seconds[phase, default: 0] += grpoSeconds(since: start)
    }

    fileprivate func count(_ name: String, _ value: Int) {
        counts[name, default: 0] += value
    }

    fileprivate func beginMemoryInterval() -> Int? {
        guard synchronizedStages else { return nil }
        let active = Memory.activeMemory
        peakActiveBytes = max(peakActiveBytes, Memory.peakMemory, active)
        Memory.peakMemory = 0
        return active
    }

    fileprivate func finishMemoryInterval(_ before: Int, including earlierPeak: Int = 0) -> MemoryInterval {
        let after = Memory.activeMemory
        let peak = max(before, after, Memory.peakMemory, earlierPeak)
        peakActiveBytes = max(peakActiveBytes, peak)
        return MemoryInterval(
            activeBeforeBytes: before, activeAfterBytes: after, peakActiveBytes: peak,
            incrementalPeakBytes: peak - before)
    }

    fileprivate func recordStageMemory(_ phase: String, before: Int?) {
        if let before {
            stageMemory[phase, default: []].append(finishMemoryInterval(before))
        }
    }

    fileprivate func recordSceneBatch(
        _ entries: [GRPODeviceBlock], activationBytes: Int, historyRecomputed: Bool = false,
        since start: ContinuousClock.Instant, before: Int, graphPeak: Int,
        forwardMemory: MemoryInterval?, backwardMemory: MemoryInterval?
    ) {
        let lengths = entries.flatMap(\.sceneLengths)
        let previousPeak = max(graphPeak, forwardMemory?.peakActiveBytes ?? 0, backwardMemory?.peakActiveBytes ?? 0)
        sceneBatches.append(SceneBatch(
            episodeWidth: entries.count, decisions: entries.reduce(0) { $0 + $1.block.positions.count },
            sceneLengths: lengths, tokens: lengths.reduce(0, +),
            attentionPairs: lengths.reduce(0) { $0 + $1 * $1 }, estimatedActivationBytes: activationBytes,
            historyRecomputed: historyRecomputed, wallSeconds: grpoSeconds(since: start),
            memory: finishMemoryInterval(before, including: previousPeak), forwardMemory: forwardMemory,
            backwardMemory: backwardMemory))
    }
}

private func grpoSeconds(since start: ContinuousClock.Instant) -> Double {
    let elapsed = start.duration(to: .now).components
    return Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
}

func grpoAdvantages(_ rewards: [Double]) throws -> [Float] {
    guard rewards.count >= 2, rewards.allSatisfy(\.isFinite),
          let lowest = rewards.min(), let highest = rewards.max() else {
        throw ModelInputError.invalidObservation("A GRPO group requires at least two finite episode rewards")
    }
    if lowest == highest { return Array(repeating: 0, count: rewards.count) }

    // Scale before squaring to keep the population variance representable even for very close scores.
    let range = highest - lowest
    let scaled: [Double]
    if range.isFinite {
        scaled = rewards.map { ($0 - lowest) / range }
    } else {
        let magnitude = max(abs(lowest), abs(highest))
        scaled = rewards.map { $0 / magnitude }
    }
    let average = scaled.reduce(0, +) / Double(scaled.count)
    let centered = scaled.map { $0 - average }
    let deviation = sqrt(centered.reduce(0) { $0 + $1 * $1 } / Double(centered.count))
    return centered.map { Float($0 / deviation) }
}

func grpoClippedPolicyLoss(ratio: MLXArray, advantage: Float, epsilon: Float) -> MLXArray {
    -minimum(ratio * advantage, clip(ratio, min: 1 - epsilon, max: 1 + epsilon) * advantage)
}

public extension ScenePolicy {
    /// Each group contains independently completed rollouts under one immutable behavior policy.
    /// Auxiliary episodes can include other trusted trajectories with covered difference targets.
    /// Verify behavior on the first pass over freshly collected rollouts, then keep its logs fixed across reuse epochs.
    @discardableResult
    func trainGRPO(
        groups: [[GRPORollout]], auxiliaryEpisodes: [[PolicyTrainingStep]] = [], optimizer: any Optimizer,
        options: GRPOOptions = GRPOOptions(), verifyBehavior: Bool = true
    ) throws -> GRPOMetrics {
        let prepared = try prepareGRPO(groups: groups, auxiliaryEpisodes: auxiliaryEpisodes, options: options)
        return try trainGRPO(prepared: prepared, optimizer: optimizer, verifyBehavior: verifyBehavior)
    }

    func prepareGRPO(
        groups: [[GRPORollout]], auxiliaryEpisodes: [[PolicyTrainingStep]] = [], options: GRPOOptions = GRPOOptions()
    ) throws -> GRPOPreparedTraining {
        let preparer = hostPreparer
        let preparedGroups = try groups.map { group in
            try group.map { rollout in
                GRPOPreparedRollout(episode: try preparer.prepareGRPOEpisode(
                    steps: rollout.steps, includeDifference: options.differenceWeight > 0),
                    reward: rollout.reward, behaviorLogProbabilities: rollout.behaviorLogProbabilities,
                    referenceLogProbabilities: rollout.referenceLogProbabilities)
            }
        }
        let preparedAuxiliary = try auxiliaryEpisodes.map {
            try preparer.prepareGRPOEpisode(steps: $0, includePolicy: false, includeDifference: options.differenceWeight > 0)
        }
        return try prepareGRPO(preparedGroups: preparedGroups, preparedAuxiliaryEpisodes: preparedAuxiliary, options: options)
    }

    func prepareGRPO(
        preparedGroups: [[GRPOPreparedRollout]], preparedAuxiliaryEpisodes: [GRPOPreparedEpisode] = [],
        options: GRPOOptions = GRPOOptions()
    ) throws -> GRPOPreparedTraining {
        let layout = GRPOHostLayout(hostPreparer)
        return GRPOPreparedTraining(batch: try GRPOBatch(
            layout: layout, groups: preparedGroups, auxiliaryEpisodes: preparedAuxiliaryEpisodes, options: options),
            options: options, layout: layout)
    }

    @discardableResult
    func trainGRPO(
        prepared: GRPOPreparedTraining, optimizer: any Optimizer, verifyBehavior: Bool = true,
        decisionsPerGradientBlock: Int? = nil, pooling: HistoryPoolingStrategy = .baseline,
        historyGradients: GRPOHistoryGradientStrategy? = nil, deviceBatchBudget: GRPODeviceBatchBudget? = nil,
        profile: GRPOProfile? = nil
    ) throws -> GRPOMetrics {
        let batch = try grpoBatch(from: prepared)
        let options = prepared.options
        let blockSize = try grpoBlockSize(decisionsPerGradientBlock, options: options)
        let update = GRPOUpdate(options: options, pooling: pooling, verifyBehavior: verifyBehavior, profile: profile)
        if checkpointConfiguration.historyArchitecture == .gru, historyGradients != .blockRecompute {
            let budget = GRPOSceneBudget(limits: deviceBatchBudget ?? GRPODeviceBatchBudget(), model: checkpointConfiguration)
            let cohorts = try grpoDeviceCohorts(
                batch: batch, options: options, blockSize: blockSize, budget: budget.limits, layout: prepared.layout,
                sceneBudget: budget, profile: profile)
            for plans in cohorts {
                try grpoAccumulateRecurrentCohort(plans, budget: budget, update: update)
            }
        } else if let deviceBatchBudget {
            let cohorts = try grpoDeviceCohorts(
                batch: batch, options: options, blockSize: blockSize, budget: deviceBatchBudget,
                layout: prepared.layout, profile: profile)
            for plans in cohorts {
                if plans.count == 1 {
                    profile?.count("device_batch_fallback_episodes", 1)
                    try grpoAccumulateEpisode(
                        plans[0].blocks, historyGradients: historyGradients ?? .blockRecompute, update: update)
                } else {
                    try grpoAccumulateDeviceCohort(plans, update: update)
                }
            }
        } else {
            for episode in batch.episodes {
                let blocks = grpoBlocks(episode, batch: batch, options: options, blockSize: blockSize)
                try grpoAccumulateEpisode(blocks, historyGradients: historyGradients ?? .blockRecompute, update: update)
            }
        }
        let policyLoss = Float(update.policySum)
        let differenceLoss = Float(update.differenceSum)
        let referenceKL = Float(update.referenceSum)
        let loss = policyLoss + options.differenceWeight * differenceLoss + options.klWeight * referenceKL
        guard loss.isFinite, policyLoss.isFinite, differenceLoss.isFinite, referenceKL.isFinite else {
            throw ModelInputError.invalidObservation("Nonfinite GRPO objective or metrics")
        }
        if let accumulated = update.accumulated {
            let start = profile.map { _ in ContinuousClock.now }
            let before = profile?.beginMemoryInterval()
            optimizer.update(model: self, gradients: accumulated)
            eval(self, optimizer)
            if let start { profile?.record("optimizer", since: start) }
            profile?.recordStageMemory("optimizer", before: before)
        }
        return GRPOMetrics(
            loss: loss, policyLoss: policyLoss, differenceLoss: differenceLoss, referenceKL: referenceKL,
            maxBehaviorLogProbabilityError: update.maxBehaviorError,
            clipFraction: Float(update.clippedDecisions / Double(max(1, batch.policyDecisionCount))),
            groupCount: batch.groupCount, tiedGroupCount: batch.tiedGroupCount,
            policyDecisionCount: batch.policyDecisionCount, policyObjectiveDecisionCount: batch.policyObjectiveDecisionCount,
            differenceDecisionCount: batch.differenceDecisionCount, differenceOnlyDecisionCount: batch.differenceOnlyDecisionCount,
            didUpdate: update.accumulated != nil)
    }

    private func grpoAccumulateEpisode(
        _ blocks: [GRPOBlock], historyGradients: GRPOHistoryGradientStrategy, update: GRPOUpdate
    ) throws {
        guard let last = blocks.last else { return }
        var adjoint: GRPOEpisodeAdjoint?
        if historyGradients == .episodeAdjoint, blocks.count(where: \.hasTrainingSignal) >= 3,
           last.historyCount > 0, last.historyCount <= 128,
           last.episode.history.prefix(last.historyCount).reduce(0, { $0 + $1.recordCount }) <= 131_072 {
            adjoint = try grpoPrepareAdjoint(last, update: update)
        }
        for block in blocks {
            update.profile?.count("gradient_blocks", 1)
            if adjoint == nil { update.profile?.count("history_steps", block.historyCount) }
            try grpoAccumulate(block, adjoint: &adjoint, update: update)
        }
        if let adjoint {
            try grpoFinishAdjoint(adjoint, historyCount: last.historyCount, update: update)
        }
    }

    private func grpoPrepareAdjoint(_ last: GRPOBlock, update: GRPOUpdate) throws -> GRPOEpisodeAdjoint {
        let profile = update.profile
        let start = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        defer { profile?.recordStageMemory("history_forward", before: before) }
        let groups = encoder.prepareCombinedBatches(Array(last.episode.history.prefix(last.historyCount)))
        let readouts = try grpoHistory(groups, pooling: update.pooling).asType(.float32)
        eval(readouts)
        profile?.count("history_steps", last.historyCount)
        profile?.count("history_adjoint_episodes", 1)
        if let start { profile?.record("history_forward", since: start) }
        return GRPOEpisodeAdjoint(groups: groups, readouts: readouts)
    }

    private func grpoFinishAdjoint(_ adjoint: GRPOEpisodeAdjoint, historyCount: Int, update: GRPOUpdate) throws {
        guard let cotangent = adjoint.cotangent else { return }
        let profile = update.profile
        let start = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        defer { profile?.recordStageMemory("history_backward", before: before) }
        try grpoBackpropagateHistory(adjoint.groups, cotangent: cotangent, update: update)
        profile?.count("history_steps", historyCount)
        if let start { profile?.record("history_backward", since: start) }
    }

    private func grpoAccumulateDeviceCohort(_ plans: [GRPODevicePlan], update: GRPOUpdate) throws {
        var adjoints = try grpoPrepareDeviceAdjoints(plans, update: update)
        let waveCount = plans.map { $0.blocks.count }.max() ?? 0
        for wave in 0..<waveCount {
            let active = plans.indices.filter { wave < plans[$0].blocks.count }
            let entries = active.map { plans[$0].deviceBlock(at: wave, episodeIndex: $0) }
            try grpoAccumulateSceneBatch(entries, adjoints: &adjoints, update: update)
            for episode in active where wave + 1 == plans[episode].blocks.count {
                try grpoFinishAdjoint(adjoints[episode], historyCount: plans[episode].blocks[wave].historyCount,
                                      update: update)
            }
        }
    }

    private func grpoAccumulateRecurrentCohort(
        _ plans: [GRPODevicePlan], budget: GRPOSceneBudget, update: GRPOUpdate
    ) throws {
        let packed = try grpoPrepareRecurrentHistories(plans, update: update)
        var adjoints = packed.readouts.map { GRPOEpisodeAdjoint(groups: nil, readouts: $0) }
        let waveCount = plans.map { $0.blocks.count }.max() ?? 0
        for wave in 0..<waveCount {
            var entries: [GRPODeviceBlock] = []
            var work = GRPOSceneWork()
            for index in plans.indices where wave < plans[index].blocks.count {
                let entry = plans[index].deviceBlock(at: wave, episodeIndex: index)
                if !entries.isEmpty, !budget.fits(work.adding(entry.work)) {
                    try grpoAccumulateSceneBatch(entries, adjoints: &adjoints, budget: budget, update: update)
                    entries.removeAll(keepingCapacity: true)
                    work = GRPOSceneWork()
                }
                entries.append(entry)
                work = work.adding(entry.work)
            }
            if !entries.isEmpty {
                try grpoAccumulateSceneBatch(entries, adjoints: &adjoints, budget: budget, update: update)
            }
        }
        guard adjoints.contains(where: { $0.cotangent != nil }) else { return }
        try grpoBackpropagateRecurrentHistories(packed, adjoints: adjoints, update: update)
    }

    private func grpoAccumulateSceneBatch(
        _ entries: [GRPODeviceBlock], adjoints: inout [GRPOEpisodeAdjoint], budget: GRPOSceneBudget? = nil,
        update: GRPOUpdate
    ) throws {
        let blocks = entries.map(\.block)
        let profile = update.profile
        let started = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        var graphPeak = 0
        var forwardMemory: GRPOProfile.MemoryInterval?
        var backwardMemory: GRPOProfile.MemoryInterval?
        defer {
            if let profile, let started, let before {
                let work = entries.reduce(into: GRPOSceneWork()) { $0 = $0.adding($1.work) }
                let estimates = budget ?? GRPOSceneBudget(limits: GRPODeviceBatchBudget(), model: checkpointConfiguration)
                profile.recordSceneBatch(
                    entries, activationBytes: estimates.activationBytes(for: work), since: started, before: before,
                    graphPeak: graphPeak, forwardMemory: forwardMemory, backwardMemory: backwardMemory)
            }
        }
        if let profile {
            profile.count("gradient_blocks", 1)
            profile.count("device_batch_episode_width_\(entries.count)", 1)
            if entries.count > 1 { profile.count("multi_episode_batches", 1) }
            for entry in entries {
                profile.count("device_batch_scene_tokens", entry.work.tokens)
                profile.count("device_batch_scene_pairs", entry.work.pairs)
            }
        }
        let positions = blocks.map { MLXArray($0.positions.map(Int32.init)) }
        let readoutRows = zip(entries, positions).map { adjoints[$0.episodeIndex].readouts.take($1, axis: 0) }
        let readouts = readoutRows.count == 1 ? readoutRows[0] : concatenated(readoutRows, axis: 0)
        let losses: (ScenePolicy, MLXArray) throws -> [MLXArray] = { policy, readouts in
            try policy.grpoJointLosses(blocks, options: update.options, readouts: readouts)
        }
        let values: [MLXArray]
        let gradient: GRPOSceneGradient?
        if blocks.contains(where: \.hasTrainingSignal) {
            (values, gradient) = try grpoDifferentiateScene(readouts: readouts, losses: losses)
        } else {
            values = try losses(self, readouts)
            gradient = nil
        }
        if let started { profile?.record("graph_construction", since: started) }
        if let profile, profile.synchronizedStages {
            graphPeak = Memory.peakMemory
            let start = ContinuousClock.now
            let phaseBefore = profile.beginMemoryInterval()!
            eval(values)
            profile.record("scene_forward", since: start)
            forwardMemory = profile.finishMemoryInterval(phaseBefore)
        }
        if let gradient {
            let start = profile.map { _ in ContinuousClock.now }
            let phaseBefore = profile?.beginMemoryInterval()
            defer {
                if let profile, let start {
                    if let phaseBefore { backwardMemory = profile.finishMemoryInterval(phaseBefore) }
                    profile.record(
                        profile.synchronizedStages ? "scene_backward_and_accumulation" : "forward_backward_and_accumulation",
                        since: start)
                }
            }
            var row = 0
            var buffers: [MLXArray] = [gradient.readouts]
            for (index, entry) in entries.enumerated() {
                let end = row + entry.block.positions.count
                if entry.block.hasTrainingSignal && entry.block.historyCount > 0 {
                    buffers.append(adjoints[entry.episodeIndex].add(gradient.readouts[row..<end], at: positions[index]))
                }
                row = end
            }
            try update.accumulate(gradient.parameters, alongside: buffers, auditing: values)
        } else {
            try update.auditAndRecord(values)
        }
    }

    private func grpoPrepareRecurrentHistories(
        _ plans: [GRPODevicePlan], update: GRPOUpdate
    ) throws -> GRPOPackedHistory {
        let profile = update.profile
        let started = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        defer { profile?.recordStageMemory("history_forward", before: before) }
        let histories = plans.map { plan in
            let block = plan.blocks[plan.blocks.count - 1]
            return block.episode.history.prefix(block.historyCount)
        }
        let lengths = histories.map(\.count)
        let groups = encoder.prepareCombinedBatches(histories.flatMap { $0 })
        let readouts = try grpoPackedHistory(groups, lengths: lengths, pooling: update.pooling)
        eval(readouts)
        if let profile, let started {
            profile.count("history_batches", 1)
            profile.count("history_steps", lengths.reduce(0, +))
            let nonempty = lengths.count { $0 > 0 }
            profile.count("history_adjoint_episodes", nonempty)
            profile.count("device_batch_history_padded_cells", (lengths.max() ?? 0) * nonempty)
            for plan in plans {
                profile.count("device_batch_history_field_rows", plan.reserved.historyFieldRows)
            }
            profile.record("history_forward", since: started)
        }
        return GRPOPackedHistory(groups: groups, lengths: lengths, readouts: readouts)
    }

    private func grpoPackedHistory(
        _ groups: PreparedEntityGroups?, lengths: [Int], pooling: HistoryPoolingStrategy
    ) throws -> [MLXArray] {
        let empty = history.emptyHistory(dtype: .float32).expandedDimensions(axis: 0)
        guard let groups else { return lengths.map { _ in empty } }
        let embedded = encoder.encodePreparedGroups(groups)
        let pooled = try history.encodeSteps(embedded, strategy: pooling)
        var offset = 0
        let episodes = lengths.filter { $0 > 0 }.map { length in
            defer { offset += length }
            return pooled[offset ..< offset + length]
        }
        var readouts = try history.readPacked(episodes).makeIterator()
        return lengths.map { $0 == 0 ? empty : readouts.next()!.asType(.float32) }
    }

    private func grpoBackpropagateRecurrentHistories(
        _ packed: GRPOPackedHistory, adjoints: [GRPOEpisodeAdjoint], update: GRPOUpdate
    ) throws {
        let profile = update.profile
        let start = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        defer { profile?.recordStageMemory("history_backward", before: before) }
        // Keep the same batch shape as the forward, including episodes without a history gradient.
        let cotangents = adjoints.map { $0.cotangent ?? zeros(like: $0.readouts) }
        var inputError: (any Error)?
        let transform = valueAndGrad(model: self) { (policy: ScenePolicy, args: [MLXArray]) -> [MLXArray] in
            do {
                let readouts = try policy.grpoPackedHistory(packed.groups, lengths: packed.lengths, pooling: update.pooling)
                let terms = zip(readouts, args).map { sum($0 * $1) }
                return [sum(stacked(terms))]
            } catch {
                inputError = error
                return [MLXArray(Float(0))]
            }
        }
        let (_, gradients) = transform(self, cotangents)
        if let inputError { throw inputError }
        try update.accumulate(gradients)
        profile?.count("history_backward_batches", 1)
        profile?.count("history_steps", packed.lengths.reduce(0, +))
        if let start { profile?.record("history_backward", since: start) }
    }

    private func grpoPrepareDeviceAdjoints(_ plans: [GRPODevicePlan], update: GRPOUpdate) throws -> [GRPOEpisodeAdjoint] {
        let profile = update.profile
        let start = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        defer { profile?.recordStageMemory("history_forward", before: before) }
        let groups = plans.map { plan in
            let block = plan.blocks[plan.blocks.count - 1]
            return encoder.prepareCombinedBatches(Array(block.episode.history.prefix(block.historyCount)))
        }
        // All nonempty episodes use the configured compute dtype. Empty reads have no dependency on
        // history weights and should not promote a packed BF16 prefix to FP32.
        let initialized = try history.readPacked(try groups.compactMap { group in
            try group.map { try history.encodeSteps(encoder.encodePreparedGroups($0), strategy: update.pooling) }
        })
        var readouts = initialized.makeIterator()
        let empty = history.emptyHistory(dtype: .float32).expandedDimensions(axis: 0)
        let adjoints = groups.map { group in
            let readout = group == nil ? empty : readouts.next()!.asType(.float32)
            return GRPOEpisodeAdjoint(groups: group, readouts: readout)
        }
        eval(adjoints.map(\.readouts))
        let longest = plans.map(\.reserved.longestHistory).max() ?? 0
        profile?.count("device_batch_history_padded_pairs", longest * longest * initialized.count)
        for plan in plans {
            profile?.count("history_steps", plan.reserved.historySteps)
            profile?.count("device_batch_history_field_rows", plan.reserved.historyFieldRows)
        }
        profile?.count("history_adjoint_episodes", initialized.count)
        if let start { profile?.record("history_forward", since: start) }
        return adjoints
    }

    private func grpoAccumulate(
        _ block: GRPOBlock, adjoint: inout GRPOEpisodeAdjoint?, update: GRPOUpdate
    ) throws {
        let profile = update.profile
        let options = update.options
        let pooling = update.pooling
        let graphStart = profile.map { _ in ContinuousClock.now }
        let before = profile?.beginMemoryInterval()
        let historyRecomputed = adjoint == nil && block.historyCount > 0
        var graphPeak = 0
        var forwardMemory: GRPOProfile.MemoryInterval?
        var backwardMemory: GRPOProfile.MemoryInterval?
        defer {
            if let profile, let graphStart, let before {
                let layout = GRPOHostLayout(hostPreparer)
                let work = block.sceneWork(layout: layout)
                let budget = GRPOSceneBudget(limits: GRPODeviceBatchBudget(), model: checkpointConfiguration)
                profile.recordSceneBatch(
                    [GRPODeviceBlock(episodeIndex: 0, block: block, work: work, layout: layout)],
                    activationBytes: budget.activationBytes(for: work), historyRecomputed: historyRecomputed,
                    since: graphStart, before: before, graphPeak: graphPeak, forwardMemory: forwardMemory,
                    backwardMemory: backwardMemory)
            }
        }
        let values: [MLXArray]
        let gradients: ModuleParameters?
        var historyGradient: MLXArray?
        let positions = adjoint.map { _ in MLXArray(block.positions.map(Int32.init)) }
        let readouts = positions.flatMap { adjoint?.readouts.take($0, axis: 0) }
        if block.hasTrainingSignal, let readouts {
            let (evaluated, gradient) = try grpoDifferentiateScene(readouts: readouts) { policy, readouts in
                try policy.grpoLosses(block, options: options, pooling: pooling, readouts: readouts)
            }
            values = evaluated
            gradients = gradient.parameters
            historyGradient = gradient.readouts
        } else if block.hasTrainingSignal {
            var inputError: (any Error)?
            let transform = valueAndGrad(model: self) { (policy: ScenePolicy, _: [MLXArray]) -> [MLXArray] in
                do {
                    return try policy.grpoLosses(block, options: options, pooling: pooling)
                } catch {
                    inputError = error
                    return [MLXArray(Float(0))]
                }
            }
            let (evaluated, computedGradients) = transform(self, [])
            if let inputError { throw inputError }
            values = evaluated
            gradients = computedGradients
        } else {
            values = try grpoLosses(block, options: options, pooling: pooling, readouts: readouts)
            gradients = nil
        }
        if let graphStart { profile?.record("graph_construction", since: graphStart) }
        if let profile, profile.synchronizedStages {
            graphPeak = Memory.peakMemory
            let start = ContinuousClock.now
            let phaseBefore = profile.beginMemoryInterval()!
            eval(values)
            profile.record(historyRecomputed ? "history_and_scene_forward" : "scene_forward", since: start)
            forwardMemory = profile.finishMemoryInterval(phaseBefore)
        }
        if let gradients {
            let start = profile.map { _ in ContinuousClock.now }
            let phaseBefore = profile?.beginMemoryInterval()
            defer {
                if let profile, let start {
                    if let phaseBefore { backwardMemory = profile.finishMemoryInterval(phaseBefore) }
                    let phase = profile.synchronizedStages
                        ? (historyRecomputed ? "history_and_scene_backward_and_accumulation" : "scene_backward_and_accumulation")
                        : "forward_backward_and_accumulation"
                    profile.record(phase, since: start)
                }
            }
            var buffers: [MLXArray] = []
            if let historyGradient, let positions, let cotangent = adjoint?.add(historyGradient, at: positions) {
                buffers.append(cotangent)
            }
            try update.accumulate(gradients, alongside: buffers, auditing: values)
        } else {
            try update.auditAndRecord(values)
        }
    }

    private func grpoDifferentiateScene(
        readouts: MLXArray, losses: @escaping (ScenePolicy, MLXArray) throws -> [MLXArray]
    ) throws -> ([MLXArray], GRPOSceneGradient) {
        let input = GRPOSceneBlockInput(policy: self, readouts: readouts)
        var inputError: (any Error)?
        let transform = valueAndGrad(model: input) { (input: GRPOSceneBlockInput, _: [MLXArray]) -> [MLXArray] in
            do {
                return try losses(input.policy, input.readouts)
            } catch {
                inputError = error
                return [MLXArray(Float(0))]
            }
        }
        let (values, gradient) = transform(input, [])
        if let inputError { throw inputError }
        guard let modelGradient = gradient["policy"], let readoutGradient = gradient[unwrapping: "readouts"] else {
            throw ModelInputError.invalidObservation("Missing scene or history gradient")
        }
        return (values, GRPOSceneGradient(parameters: ModuleParameters(item: modelGradient), readouts: readoutGradient))
    }

    private func grpoBackpropagateHistory(
        _ groups: PreparedEntityGroups?, cotangent: MLXArray, update: GRPOUpdate
    ) throws {
        var inputError: (any Error)?
        let transform = valueAndGrad(model: self) { (policy: ScenePolicy, args: [MLXArray]) -> [MLXArray] in
            do {
                let history = try policy.grpoHistory(groups, pooling: update.pooling).asType(.float32)
                return [sum(history * args[0])]
            } catch {
                inputError = error
                return [MLXArray(Float(0))]
            }
        }
        let (_, gradients) = transform(self, [cotangent])
        if let inputError { throw inputError }
        try update.accumulate(gradients)
    }

    /// Synchronized forward-stage diagnostics, measured separately from ordinary update timing.
    func profileGRPOForward(
        prepared: GRPOPreparedTraining, decisionsPerGradientBlock: Int,
        pooling: HistoryPoolingStrategy, profile: GRPOProfile
    ) throws {
        let options = prepared.options
        let batch = try grpoBatch(from: prepared)
        let blockSize = try grpoBlockSize(decisionsPerGradientBlock, options: options)
        for episode in batch.episodes {
            for block in grpoBlocks(episode, batch: batch, options: options, blockSize: blockSize) {
                if block.historyCount > 0 {
                    let lengths = episode.steps.prefix(block.historyCount).map { $0.historyTokens.count }
                    let metrics = history.poolingMetrics(
                        lengths: lengths, dtype: checkpointConfiguration.precision.dtype, strategy: pooling)
                    profile.count("history_groups", metrics.groups)
                    profile.count("history_records", metrics.records)
                    profile.count("history_padded_records", metrics.paddedRecords)
                    profile.count("history_projected_records", metrics.projectedRecords)
                    for batchWidth in metrics.batchWidths {
                        profile.count("history_batches_width_\(batchWidth)", 1)
                    }
                    profile.count("history_qkv_projections", 3 * metrics.projectionBatches)
                }
                profile.count("history_steps", block.historyCount)
                profile.count("scored_decisions", block.positions.count)
                var start = ContinuousClock.now
                let stage: (String, [MLXArray]) -> Void = { phase, outputs in
                    eval(outputs)
                    profile.record(phase, since: start)
                    start = .now
                }
                let losses = try grpoLosses(block, options: options, pooling: pooling, profile: stage)
                stage("loss_reduction", losses)
            }
        }
    }

    private func grpoBatch(from prepared: GRPOPreparedTraining) throws -> GRPOBatch {
        guard prepared.layout == GRPOHostLayout(hostPreparer) else {
            throw ModelInputError.invalidObservation("Prepared GRPO data uses a different policy input layout")
        }
        return prepared.batch
    }

    /// MLX differentiates the first returned scalar. The remaining scalars report the parts of that objective.
    private func grpoLosses(
        _ block: GRPOBlock, options: GRPOOptions, pooling: HistoryPoolingStrategy = .baseline,
        readouts: MLXArray? = nil,
        profile: ((String, [MLXArray]) -> Void)? = nil
    ) throws -> [MLXArray] {
        // Position t observes only settled steps 0..<t. Recompute the necessary prefix inside
        // this block's transform so its history remains differentiable across block boundaries.
        let rows: [MLXArray]
        if let readouts {
            rows = block.positions.indices.map { readouts[$0] }
        } else {
            let groups = encoder.prepareCombinedBatches(Array(block.episode.history.prefix(block.historyCount)))
            let causal = try grpoHistory(groups, pooling: pooling, profile: profile)
            rows = block.positions.map { causal[$0] }
        }
        let outputs = try trainingOutputs(
            for: block.positions.map { block.episode.inputs[$0] }, history: rows,
            includePolicy: block.includePolicy, includeDifference: block.includeDifference, profile: profile)
        return try grpoObjective(block, options: options, outputs: outputs, offset: 0)
    }

    private func grpoJointLosses(_ blocks: [GRPOBlock], options: GRPOOptions, readouts: MLXArray) throws -> [MLXArray] {
        let inputs = blocks.flatMap { block in block.positions.map { block.episode.inputs[$0] } }
        let outputs = try trainingOutputs(
            for: inputs, history: inputs.indices.map { readouts[$0] },
            includePolicy: blocks.flatMap(\.includePolicy), includeDifference: blocks.contains(where: \.includeDifference))
        var offset = 0
        let losses = try blocks.map { block in
            defer { offset += block.positions.count }
            return try grpoObjective(block, options: options, outputs: outputs, offset: offset)
        }
        return (0..<6).map { metric in
            let values = stacked(losses.map { $0[metric] })
            return metric == 4 ? max(values) : sum(values)
        }
    }

    private func grpoObjective(
        _ block: GRPOBlock, options: GRPOOptions,
        outputs: (policy: [MLXArray?], difference: [MLXArray?]), offset: Int
    ) throws -> [MLXArray] {
        let zero = MLXArray(Float(0))
        var policy = zero
        var reference = zero
        var maxError = zero
        var clipped = zero
        let range = offset..<offset + block.positions.count
        let differenceLosses = outputs.difference[range].compactMap { $0 }
        let difference = differenceLosses.isEmpty ? zero : sum(stacked(differenceLosses)) * block.differenceScale
        let choices = block.positions.indices.filter { block.includePolicy[$0] }
        if !choices.isEmpty {
            let current = stacked(try choices.map { index in
                guard let logProbability = outputs.policy[offset + index] else {
                    throw ModelInputError.invalidObservation("Missing GRPO log probability for a requested decision")
                }
                return logProbability
            })
            let positions = choices.map { block.positions[$0] }
            let behavior = MLXArray(positions.map { Float(block.episode.behaviorLogProbabilities[$0]) })
            let logRatio = current - behavior
            let ratio = exp(logRatio)
            if block.episode.advantage != 0 {
                policy = sum(grpoClippedPolicyLoss(
                    ratio: ratio, advantage: block.episode.advantage, epsilon: options.clipEpsilon)) * block.episode.policyScale
            }
            maxError = which(all(isFinite(logRatio)), max(abs(logRatio)), MLXArray(Float.infinity))
            let outsideClip = logicalOr(less(ratio, 1 - options.clipEpsilon), greater(ratio, 1 + options.clipEpsilon))
            clipped = sum(outsideClip.asType(.float32))
            if options.klWeight > 0, let frozen = block.episode.referenceLogProbabilities {
                // GRPO's sampled k3 estimate uses the frozen reference and current policy on behavior rollouts.
                let logReferenceRatio = MLXArray(positions.map { Float(frozen[$0]) }) - current
                reference = sum(expm1(logReferenceRatio) - logReferenceRatio) * block.episode.policyScale
            }
        }
        return [policy + options.differenceWeight * difference + options.klWeight * reference,
                policy, difference, reference, maxError, clipped]
    }

    private func grpoHistory(
        _ groups: PreparedEntityGroups?, pooling: HistoryPoolingStrategy,
        profile: ((String, [MLXArray]) -> Void)? = nil
    ) throws -> MLXArray {
        let embedded = groups.map { encoder.encodePreparedGroups($0) } ?? []
        profile?("history_entity_encoding", embedded)
        let pooled = try history.encodeSteps(embedded, strategy: pooling)
        profile?("history_pooling", [pooled])
        let readouts = try history.readAll(pooled)
        profile?("history_transformer", [readouts])
        return readouts
    }
}

private struct GRPOEpisodeAdjoint {
    let groups: PreparedEntityGroups?
    let readouts: MLXArray
    var cotangent: MLXArray?

    mutating func add(_ gradient: MLXArray, at positions: MLXArray) -> MLXArray {
        let accumulated = cotangent ?? zeros(like: readouts)
        let scattered = accumulated.at[positions].add(gradient.asType(.float32))
        cotangent = scattered
        return scattered
    }
}

private struct GRPOPackedHistory {
    let groups: PreparedEntityGroups?
    let lengths: [Int]
    let readouts: [MLXArray]
}

private struct GRPOSceneGradient {
    let parameters: ModuleParameters
    let readouts: MLXArray
}

private final class GRPOUpdate {
    let options: GRPOOptions
    let pooling: HistoryPoolingStrategy
    let verifyBehavior: Bool
    let profile: GRPOProfile?
    private(set) var accumulated: ModuleParameters?
    private(set) var policySum: Double = 0
    private(set) var differenceSum: Double = 0
    private(set) var referenceSum: Double = 0
    private(set) var maxBehaviorError: Float = 0
    private(set) var clippedDecisions: Double = 0

    init(options: GRPOOptions, pooling: HistoryPoolingStrategy, verifyBehavior: Bool, profile: GRPOProfile?) {
        self.options = options
        self.pooling = pooling
        self.verifyBehavior = verifyBehavior
        self.profile = profile
    }

    func accumulate(
        _ gradients: ModuleParameters, alongside buffers: [MLXArray] = [], auditing values: [MLXArray]? = nil
    ) throws {
        let next = gradients.mapValues(accumulated ?? ModuleParameters()) { gradient, previous in
            let fp32 = gradient.asType(.float32)
            return previous.map { $0 + fp32 } ?? fp32
        }
        let gradientsAndBuffers = next.flattenedValues() + buffers
        let finite = all(stacked(gradientsAndBuffers.map { all(isFinite($0)) }))
        let gradientsAreFinite: Bool
        if let values {
            // Materialize the new buffers and return all audit results in one readback.
            let report = stacked(values + [finite.asType(.float32)])
            eval(gradientsAndBuffers + [report])
            let scalars = report.asArray(Float.self)
            try auditAndRecordScalars(scalars.dropLast())
            gradientsAreFinite = scalars.last == 1
        } else {
            eval(gradientsAndBuffers + [finite])
            gradientsAreFinite = finite.item(Bool.self)
        }
        guard gradientsAreFinite else {
            throw ModelInputError.invalidObservation("Nonfinite GRPO gradient")
        }
        accumulated = next
    }

    func auditAndRecord(_ values: [MLXArray]) throws {
        let start = profile.map { _ in ContinuousClock.now }
        try auditAndRecordScalars(stacked(values).asArray(Float.self)[...])
        if let start { profile?.record("forward_and_audit", since: start) }
    }

    private func auditAndRecordScalars(_ scalars: ArraySlice<Float>) throws {
        guard scalars.allSatisfy(\.isFinite) else {
            throw ModelInputError.invalidObservation("Nonfinite GRPO objective or metrics")
        }
        if verifyBehavior, scalars[4] > options.behaviorLogProbabilityTolerance {
            throw ModelInputError.invalidObservation(
                "Recorded behavior log probability disagrees with frozen policy (max error \(scalars[4]))")
        }
        policySum += Double(scalars[1])
        differenceSum += Double(scalars[2])
        referenceSum += Double(scalars[3])
        maxBehaviorError = max(maxBehaviorError, scalars[4])
        clippedDecisions += Double(scalars[5])
    }
}

/// Makes the history readout a differentiable input beside the model parameters.
private final class GRPOSceneBlockInput: Module {
    let policy: ScenePolicy
    let readouts: MLXArray

    init(policy: ScenePolicy, readouts: MLXArray) {
        self.policy = policy
        self.readouts = readouts
        super.init()
    }
}

private struct GRPOBlock {
    let episode: GRPOBatch.Episode
    let positions: [Int]
    let includePolicy: [Bool]
    let includeDifference: Bool
    let differenceScale: Float
    let hasTrainingSignal: Bool
    var historyCount: Int { positions[positions.count - 1] }

    init(episode: GRPOBatch.Episode, positions: [Int], differenceScale: Float, options: GRPOOptions) {
        self.episode = episode
        self.positions = positions
        self.differenceScale = differenceScale
        includePolicy = positions.map { episode.hasChoice(at: $0) }
        includeDifference = differenceScale > 0 && positions.contains { !episode.steps[$0].targets.isEmpty }
        hasTrainingSignal = includeDifference || includePolicy.contains(true) && (episode.advantage != 0 || options.klWeight > 0)
    }

    func partition(
        budget: GRPOSceneBudget, layout: GRPOHostLayout, options: GRPOOptions, profile: GRPOProfile?
    ) -> [Self] {
        var result: [Self] = []
        var pending: [Int] = []
        var work = GRPOSceneWork()
        for (position, includePolicy) in zip(positions, includePolicy) {
            let next = sceneWork(at: position, includePolicy: includePolicy, layout: layout)
            if !pending.isEmpty, !budget.fits(work.adding(next)) {
                result.append(Self(episode: episode, positions: pending, differenceScale: differenceScale, options: options))
                pending.removeAll(keepingCapacity: true)
                work = GRPOSceneWork()
            }
            // One decision's two views are indivisible. Report an oversized singleton
            // and preserve the full observation, legal domain and supervised targets.
            if !budget.fits(next) { profile?.count("scene_budget_overflow_decisions", 1) }
            pending.append(position)
            work = work.adding(next)
        }
        if !pending.isEmpty {
            result.append(Self(episode: episode, positions: pending, differenceScale: differenceScale, options: options))
        }
        return result
    }

    func sceneLengths(at position: Int, includePolicy: Bool, layout: GRPOHostLayout) -> [Int] {
        let step = episode.inputs[position]
        let base = step.scene.count + layout.historySlots
        var lengths: [Int] = []
        if includePolicy { lengths.append(base + layout.actionSlots) }
        if includeDifference, let difference = step.difference { lengths.append(base + difference.action.count) }
        return lengths
    }

    func sceneWork(at position: Int, includePolicy: Bool, layout: GRPOHostLayout) -> GRPOSceneWork {
        let step = episode.inputs[position]
        let lengths = sceneLengths(at: position, includePolicy: includePolicy, layout: layout)
        let roots = includePolicy ? step.roots?.features.recordCount ?? 0 : 0
        let difference = includeDifference ? step.difference : nil
        let fieldRows = step.scene.recordCount + roots + (difference?.targets.recordCount ?? 0)
            + (difference?.action.recordCount ?? 0)
        return GRPOSceneWork(
            tokens: lengths.reduce(0, +), pairs: lengths.reduce(0) { $0 + $1 * $1 }, fieldRows: fieldRows)
    }

    func sceneWork(layout: GRPOHostLayout) -> GRPOSceneWork {
        zip(positions, includePolicy).reduce(into: GRPOSceneWork()) { cost, request in
            cost = cost.adding(sceneWork(at: request.0, includePolicy: request.1, layout: layout))
        }
    }
}

private func grpoBlockSize(_ requested: Int?, options: GRPOOptions) throws -> Int {
    let size = requested ?? options.decisionsPerGradientBlock
    guard size > 0 else {
        throw ModelInputError.invalidObservation("GRPO gradient block size must be positive")
    }
    return size
}

private func grpoBlocks(
    _ episode: GRPOBatch.Episode, batch: GRPOBatch, options: GRPOOptions, blockSize: Int
) -> [GRPOBlock] {
    stride(from: 0, to: episode.steps.count, by: blockSize).compactMap { start in
        let end = start + min(blockSize, episode.steps.count - start)
        let positions = (start..<end).filter { position in
            episode.hasChoice(at: position) || options.differenceWeight > 0 && !episode.steps[position].targets.isEmpty
        }
        guard !positions.isEmpty else { return nil }
        return GRPOBlock(episode: episode, positions: positions, differenceScale: batch.differenceScale, options: options)
    }
}

private struct GRPODevicePlan {
    let blocks: [GRPOBlock]
    let sceneCosts: [GRPOSceneWork]
    let reserved: GRPODeviceWork
    let layout: GRPOHostLayout

    init(blocks: [GRPOBlock], last: GRPOBlock, layout: GRPOHostLayout) {
        self.blocks = blocks
        self.layout = layout
        let scenes = blocks.map { $0.sceneWork(layout: layout) }
        sceneCosts = scenes
        let steps = last.historyCount
        reserved = GRPODeviceWork(
            sceneTokens: scenes.map(\.tokens).max() ?? 0, scenePairs: scenes.map(\.pairs).max() ?? 0,
            historySteps: steps, historyFieldRows: last.episode.history.prefix(steps).reduce(0) { $0 + $1.recordCount },
            longestHistory: steps, historyEpisodeCount: steps > 0 ? 1 : 0)
    }

    func deviceBlock(at wave: Int, episodeIndex: Int) -> GRPODeviceBlock {
        GRPODeviceBlock(episodeIndex: episodeIndex, block: blocks[wave], work: sceneCosts[wave], layout: layout)
    }
}

private struct GRPODeviceBlock {
    let episodeIndex: Int
    let block: GRPOBlock
    let work: GRPOSceneWork
    let layout: GRPOHostLayout

    var sceneLengths: [Int] {
        zip(block.positions, block.includePolicy).flatMap {
            block.sceneLengths(at: $0, includePolicy: $1, layout: layout)
        }
    }
}

private struct GRPOSceneWork {
    var tokens = 0
    var pairs = 0
    var fieldRows = 0

    func adding(_ other: Self) -> Self {
        Self(tokens: tokens + other.tokens, pairs: pairs + other.pairs, fieldRows: fieldRows + other.fieldRows)
    }
}

private struct GRPOSceneBudget {
    let limits: GRPODeviceBatchBudget
    let model: SceneModelConfiguration

    func fits(_ work: GRPOSceneWork) -> Bool {
        work.tokens <= limits.maximumSceneTokens && work.pairs <= limits.maximumSceneAttentionPairs
            && activationBytes(for: work) <= (limits.maximumSceneActivationBytes ?? (1 << 30))
    }

    func activationBytes(for work: GRPOSceneWork) -> Int {
        // Account for dense field intermediates, the relation bias and per-layer saved
        // tensors. This admission estimate excludes fixed weights and optimizer state.
        let perVector = model.width * model.precision.dtype.size
        let fieldBytes = work.fieldRows * perVector * 16
        let layerBytes = work.tokens * perVector * model.sceneLayers * 16
        let biasBytes = work.pairs * model.heads * DType.float32.size
        return fieldBytes + layerBytes + biasBytes
    }
}

private struct GRPODeviceWork {
    var sceneTokens = 0
    var scenePairs = 0
    var historySteps = 0
    var historyFieldRows = 0
    var longestHistory = 0
    var historyEpisodeCount = 0

    func adding(_ other: Self) -> Self {
        Self(sceneTokens: sceneTokens + other.sceneTokens, scenePairs: scenePairs + other.scenePairs,
             historySteps: historySteps + other.historySteps, historyFieldRows: historyFieldRows + other.historyFieldRows,
             longestHistory: max(longestHistory, other.longestHistory),
             historyEpisodeCount: historyEpisodeCount + other.historyEpisodeCount)
    }

    func fits(_ budget: GRPODeviceBatchBudget, recurrent: Bool) -> Bool {
        guard historySteps <= budget.maximumHistorySteps && historyFieldRows <= budget.maximumHistoryFieldRows else {
            return false
        }
        if recurrent {
            return longestHistory * historyEpisodeCount <= (budget.maximumHistoryRecurrentCells ?? 512)
        }
        return sceneTokens <= budget.maximumSceneTokens && scenePairs <= budget.maximumSceneAttentionPairs
            && longestHistory * longestHistory * historyEpisodeCount <= budget.maximumHistoryAttentionPairs
    }
}

private func grpoDeviceCohorts(
    batch: GRPOBatch, options: GRPOOptions, blockSize: Int, budget: GRPODeviceBatchBudget,
    layout: GRPOHostLayout, sceneBudget: GRPOSceneBudget? = nil, profile: GRPOProfile?
) throws -> [[GRPODevicePlan]] {
    guard budget.maximumEpisodes > 0, budget.maximumSceneTokens > 0, budget.maximumSceneAttentionPairs > 0,
          budget.maximumHistorySteps > 0, budget.maximumHistoryFieldRows > 0, budget.maximumHistoryAttentionPairs > 0,
          (budget.maximumSceneActivationBytes ?? 1) > 0, (budget.maximumHistoryRecurrentCells ?? 1) > 0 else {
        throw ModelInputError.invalidObservation("GRPO device batch budgets must be positive")
    }
    let recurrent = sceneBudget != nil
    var result: [[GRPODevicePlan]] = []
    var pending: [GRPODevicePlan] = []
    var resident = GRPODeviceWork()
    for episode in batch.episodes {
        var blocks = grpoBlocks(episode, batch: batch, options: options, blockSize: blockSize)
        if let sceneBudget {
            blocks = blocks.flatMap { $0.partition(budget: sceneBudget, layout: layout, options: options, profile: profile) }
        }
        guard let last = blocks.last else { continue }
        let plan = GRPODevicePlan(blocks: blocks, last: last, layout: layout)
        let fitsAlone = (recurrent || plan.reserved.historySteps <= 128 && plan.reserved.historyFieldRows <= 131_072)
            && plan.reserved.fits(budget, recurrent: recurrent)
        if !fitsAlone || pending.count == budget.maximumEpisodes || !resident.adding(plan.reserved).fits(budget, recurrent: recurrent) {
            if !pending.isEmpty { result.append(pending) }
            pending.removeAll(keepingCapacity: true)
            resident = GRPODeviceWork()
        }
        if fitsAlone {
            pending.append(plan)
            resident = resident.adding(plan.reserved)
        } else {
            profile?.count("device_batch_budget_overflow_episodes", 1)
            result.append([plan])
        }
    }
    if !pending.isEmpty { result.append(pending) }
    return result
}

private struct GRPOBatch: Sendable {
    struct Episode: Sendable {
        let prepared: GRPOPreparedEpisode
        let behaviorLogProbabilities: [Double]
        let referenceLogProbabilities: [Double]?
        let advantage: Float
        let policyScale: Float

        var steps: [PolicyTrainingStep] { prepared.steps }
        var inputs: [PreparedPolicyTrainingStep] { prepared.inputs }
        var history: [PreparedEntityTokens] { prepared.history }

        init(
            prepared: GRPOPreparedEpisode, layout: GRPOHostLayout, behaviorLogProbabilities: [Double],
            referenceLogProbabilities: [Double]?, advantage: Float, policyScale: Float, differenceEnabled: Bool
        ) throws {
            guard prepared.layout == layout else {
                throw ModelInputError.invalidObservation("Prepared GRPO episode uses a different policy input layout")
            }
            guard prepared.inputs.allSatisfy({ input in
                (policyScale == 0 || !input.step.space.hasChoice || input.roots != nil)
                    && (!differenceEnabled || input.step.targets.isEmpty || input.difference != nil)
            }) else {
                throw ModelInputError.invalidObservation("Prepared GRPO episode is missing required policy or difference columns")
            }
            self.prepared = prepared
            self.behaviorLogProbabilities = behaviorLogProbabilities
            self.referenceLogProbabilities = referenceLogProbabilities
            self.advantage = advantage
            self.policyScale = policyScale
        }

        func hasChoice(at index: Int) -> Bool {
            policyScale > 0 && steps[index].space.hasChoice
        }
    }

    let episodes: [Episode]
    let tiedGroupCount: Int
    let policyDecisionCount: Int
    let policyObjectiveDecisionCount: Int
    let differenceDecisionCount: Int
    let differenceOnlyDecisionCount: Int
    let differenceScale: Float
    let groupCount: Int

    init(
        layout: GRPOHostLayout, groups: [[GRPOPreparedRollout]], auxiliaryEpisodes: [GRPOPreparedEpisode],
        options: GRPOOptions
    ) throws {
        guard options.clipEpsilon > 0, options.clipEpsilon < 1,
              options.differenceWeight.isFinite, options.differenceWeight >= 0,
              options.klWeight.isFinite, options.klWeight >= 0,
              options.decisionsPerGradientBlock > 0,
              options.behaviorLogProbabilityTolerance.isFinite, options.behaviorLogProbabilityTolerance >= 0 else {
            throw ModelInputError.invalidObservation("Invalid GRPO loss, behavior tolerance, or gradient block size")
        }
        let activeGroupCount = groups.count { group in
            group.contains { run in run.episode.steps.contains { $0.space.hasChoice } }
        }
        var episodes: [Episode] = []
        var tiedGroupCount = 0
        var policyDecisionCount = 0
        var policyObjectiveDecisionCount = 0
        for group in groups {
            let advantages = try grpoAdvantages(group.map(\.reward))
            let choicesByRun = group.map { run in run.episode.steps.indices.filter { run.episode.steps[$0].space.hasChoice } }
            let activeEpisodeCount = choicesByRun.count { !$0.isEmpty }
            if advantages.allSatisfy({ $0 == 0 }) { tiedGroupCount += 1 }
            for index in group.indices {
                let rollout = group[index]
                let choices = choicesByRun[index]
                let stepCount = rollout.episode.steps.count
                guard Self.validLogs(rollout.behaviorLogProbabilities, count: stepCount, choices: choices) else {
                    throw ModelInputError.invalidObservation("GRPO rollout requires settled steps and their behavior log probabilities")
                }
                if options.klWeight > 0, !choices.isEmpty {
                    guard let reference = rollout.referenceLogProbabilities,
                          Self.validLogs(reference, count: stepCount, choices: choices) else {
                        throw ModelInputError.invalidObservation("GRPO reference KL requires frozen reference log probabilities")
                    }
                }
                let policyScale = choices.isEmpty ? 0 : 1 / (Float(choices.count) * Float(activeEpisodeCount) * Float(activeGroupCount))
                episodes.append(try Episode(
                    prepared: rollout.episode, layout: layout, behaviorLogProbabilities: rollout.behaviorLogProbabilities,
                    referenceLogProbabilities: rollout.referenceLogProbabilities, advantage: advantages[index],
                    policyScale: policyScale, differenceEnabled: options.differenceWeight > 0))
                policyDecisionCount += choices.count
                if advantages[index] != 0 || options.klWeight > 0 {
                    policyObjectiveDecisionCount += choices.count
                }
            }
        }
        episodes += try auxiliaryEpisodes.map {
            try Episode(prepared: $0, layout: layout, behaviorLogProbabilities: [], referenceLogProbabilities: nil,
                        advantage: 0, policyScale: 0, differenceEnabled: options.differenceWeight > 0)
        }
        var coveredCount = 0
        var differenceOnlyCount = 0
        if options.differenceWeight > 0 {
            for episode in episodes {
                let contributesPolicy = episode.advantage != 0 || options.klWeight > 0
                for index in episode.steps.indices where !episode.steps[index].targets.isEmpty {
                    coveredCount += 1
                    if !contributesPolicy || !episode.hasChoice(at: index) { differenceOnlyCount += 1 }
                }
            }
        }
        self.episodes = episodes
        self.tiedGroupCount = tiedGroupCount
        self.policyDecisionCount = policyDecisionCount
        self.policyObjectiveDecisionCount = policyObjectiveDecisionCount
        differenceDecisionCount = coveredCount
        differenceOnlyDecisionCount = differenceOnlyCount
        differenceScale = coveredCount == 0 ? 0 : 1 / Float(coveredCount)
        groupCount = groups.count
    }

    private static func validLogs(_ values: [Double], count: Int, choices: [Int]) -> Bool {
        values.count == count && choices.allSatisfy { values[$0] <= 0 && Float(values[$0]).isFinite }
    }
}
