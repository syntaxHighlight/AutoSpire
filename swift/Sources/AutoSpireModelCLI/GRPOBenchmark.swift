import AutoSpireBridge
import AutoSpireModel
import Foundation
import MLX
import MLXNN
import MLXOptimizers

enum GRPOBenchmark {
    private struct InputReport: Encodable {
        let type = "grpo_profile_input"
        let policyID: String
        let manifestSHA256: String
        let historyArchitecture: HistoryArchitecture
        let archiveReadSeconds: Double
        let prepareSeconds: Double
        let episodeSteps: [Int]
        let combinedActionCount: Int
        let sceneRecordLengths: [Int]
        let historyRecordLengths: [Int]
        let historyFieldRowsByEpisode: [Int]
        let modelRootCounts: [Int]
        let cacheLimitBytes: Int
    }

    private struct Sample: Encodable {
        let type = "grpo_profile_sample"
        let blockSize: Int
        let pooling: String
        let historyGradients: GRPOHistoryGradientStrategy?
        let iteration: Int
        let phase: String
        var multiEpisodeDeviceBatches: Bool? = nil
        let wallSeconds: Double
        let peakActiveBytes: Int
        let timings: GRPOProfile
        let metrics: GRPOMetrics?
    }

    private struct OptimizerSample: Encodable {
        let type = "grpo_optimizer_profile"
        let optimizer: GRPOOptimizerConfiguration
        let iteration: Int
        let updateSeconds: Double
        let peakActiveBytes: Int
        let hiddenMatrixScalars: Int
        let hiddenMatrixUpdateRMS: Float
        let changedHiddenMatrices: Int
        let auxiliaryUpdateRMS: Float
        let timings: GRPOProfile
        let metrics: GRPOMetrics
    }

    static func run(arguments: [String]) throws {
        let historyOnly = arguments.first == "--history-only"
        let deviceBatchesOnly = arguments.first == "--device-batches"
        let optimizerComparison = arguments.first == "--optimizer-comparison"
        let deviceMemory = arguments.first == "--device-memory"
        let configuresProfile = optimizerComparison || deviceMemory
        let prefix = configuresProfile ? 2 : (historyOnly || deviceBatchesOnly ? 1 : 0)
        let input = Array(arguments.dropFirst(prefix))
        guard input.count >= 5 else {
            throw Train.InputError.invalid(
                "Usage: autospire-model profile-grpo [--history-only|--device-batches|--optimizer-comparison training.json|--device-memory training.json] <checkpoint> <group-directory> <trusted-manifest-sha256> <run-id> <run-id> ...")
        }
        let configuration = try configuresProfile
            ? GRPOConfiguration.load(from: URL(fileURLWithPath: arguments[1])) : nil
        if let configuration, configuration.klWeight > 0 {
            throw Train.InputError.invalid("Fixed GRPO profiling requires klWeight zero")
        }
        if optimizerComparison, configuration?.optimizer != .muon {
            throw Train.InputError.invalid("Optimizer comparison requires a training configuration with a Muon learning rate")
        }
        Memory.cacheLimit = configuration?.mlxCacheLimitBytes ?? (2 << 30)
        if let limit = configuration?.mlxMemoryLimitBytes { Memory.memoryLimit = limit }
        let checkpoint = try TrainingCheckpoint.load(
            from: URL(fileURLWithPath: input[0], isDirectory: true))
        if deviceMemory, let configuration, configuration.optimizerConfiguration != checkpoint.optimizer.configuration {
            throw Train.InputError.invalid("Device memory profiling requires the checkpoint's optimizer configuration")
        }
        let readStarted = ContinuousClock.now
        let (archives, _) = try Train.load(
            directory: URL(fileURLWithPath: input[1], isDirectory: true),
            manifestDigest: input[2], runIDs: Array(input.dropFirst(3)))
        let readSeconds = elapsed(since: readStarted)
        let preparing = ContinuousClock.now
        let scores = try archives.map { run in
            guard let score = try run.score(.remainingProgress) else {
                throw Train.InputError.invalid("Profile input requires a known remaining-progress score")
            }
            return score
        }
        let rollouts = try GRPOExperiment.makeRollouts(
            archives, scores: scores, policyID: checkpoint.policyID, reference: nil)
        let tolerance: Float = checkpoint.configuration.precision == .bfloat16 ? 0.005 : 1e-4
        let prepared = try checkpoint.model.prepareGRPO(
            groups: [rollouts], options: configuration?.objective ?? GRPOOptions(behaviorLogProbabilityTolerance: tolerance))
        let prepareSeconds = elapsed(since: preparing)
        let steps = rollouts.flatMap(\.steps)
        try emit(InputReport(
            policyID: checkpoint.policyID, manifestSHA256: input[2],
            historyArchitecture: checkpoint.configuration.historyArchitecture,
            archiveReadSeconds: readSeconds, prepareSeconds: prepareSeconds, episodeSteps: rollouts.map { $0.steps.count },
            combinedActionCount: prepared.composedActionCount,
            sceneRecordLengths: steps.map { $0.scene.entities.count },
            historyRecordLengths: steps.map { $0.historyTokens.count },
            historyFieldRowsByEpisode: prepared.historyFieldRowsByEpisode,
            modelRootCounts: prepared.modelRootCounts,
            cacheLimitBytes: Memory.cacheLimit))

        let original = checkpoint.model.parameters().mapValues { stopGradient($0) }
        eval(original.flattenedValues())
        if optimizerComparison, let configuration {
            try compareOptimizers(
                checkpoint: checkpoint, configuration: configuration, prepared: prepared, original: original)
            return
        }
        if deviceMemory, let configuration {
            let profile = GRPOProfile(synchronizedStages: true)
            let pooling = checkpoint.configuration.grpoHistoryPooling
            let historyGradients = checkpoint.configuration.grpoHistoryGradients
            let deviceBudget = configuration.updateDeviceBudget(history: checkpoint.configuration.historyArchitecture)
            Memory.peakMemory = 0
            let started = ContinuousClock.now
            let metrics = try checkpoint.model.trainGRPO(
                prepared: prepared, optimizer: checkpoint.optimizer, pooling: pooling, historyGradients: historyGradients,
                deviceBatchBudget: deviceBudget, profile: profile)
            try emit(Sample(blockSize: configuration.decisionsPerGradientBlock, pooling: pooling.rawValue,
                historyGradients: historyGradients, iteration: 0, phase: "synchronized_update",
                multiEpisodeDeviceBatches: (deviceBudget?.maximumEpisodes ?? 1) > 1, wallSeconds: elapsed(since: started),
                peakActiveBytes: max(profile.peakActiveBytes, Memory.peakMemory), timings: profile, metrics: metrics))
            return
        }
        if deviceBatchesOnly {
            let singleEpisodeBudget: GRPODeviceBatchBudget? = checkpoint.configuration.historyArchitecture == .gru
                ? GRPODeviceBatchBudget(maximumEpisodes: 1) : nil
            for iteration in 0..<3 {
                for batched in iteration == 1 ? [true, false] : [false, true] {
                    checkpoint.model.update(parameters: original)
                    Memory.peakMemory = 0
                    let profile = GRPOProfile()
                    let started = ContinuousClock.now
                    let metrics = try checkpoint.model.trainGRPO(
                        prepared: prepared, optimizer: Adam(learningRate: 3e-4), decisionsPerGradientBlock: 32,
                        pooling: .bucketed, historyGradients: .episodeAdjoint,
                        deviceBatchBudget: batched ? GRPODeviceBatchBudget() : singleEpisodeBudget, profile: profile)
                    try emit(Sample(blockSize: 32, pooling: HistoryPoolingStrategy.bucketed.rawValue,
                        historyGradients: .episodeAdjoint, iteration: iteration, phase: "update",
                        multiEpisodeDeviceBatches: batched, wallSeconds: elapsed(since: started),
                        peakActiveBytes: Memory.peakMemory, timings: profile, metrics: metrics))
                }
            }
            return
        }
        let allCandidates: [(Int, HistoryPoolingStrategy, GRPOHistoryGradientStrategy)] = [
            (16, .baseline, .blockRecompute), (32, .baseline, .blockRecompute),
            (32, .bucketed, .blockRecompute), (32, .bucketed, .episodeAdjoint),
        ]
        let candidates = historyOnly ? Array(allCandidates.suffix(2)) : allCandidates
        for iteration in 0..<3 {
            let order = iteration == 1 ? Array(candidates.reversed()) : candidates
            for (size, strategy, historyGradients) in order {
                checkpoint.model.update(parameters: original)
                Memory.peakMemory = 0
                let profile = GRPOProfile()
                let started = ContinuousClock.now
                let metrics = try checkpoint.model.trainGRPO(
                    prepared: prepared, optimizer: Adam(learningRate: 3e-4), decisionsPerGradientBlock: size,
                    pooling: strategy, historyGradients: historyGradients, profile: profile)
                try emit(Sample(
                    blockSize: size, pooling: strategy.rawValue, historyGradients: historyGradients,
                    iteration: iteration, phase: "update",
                    wallSeconds: elapsed(since: started), peakActiveBytes: Memory.peakMemory,
                    timings: profile, metrics: metrics))
            }
        }
        if historyOnly { return }
        checkpoint.model.update(parameters: original)
        for iteration in 0..<3 {
            for strategy in [HistoryPoolingStrategy.baseline, .bucketed] {
                Memory.peakMemory = 0
                let profile = GRPOProfile()
                let started = ContinuousClock.now
                try checkpoint.model.profileGRPOForward(
                    prepared: prepared, decisionsPerGradientBlock: 32, pooling: strategy, profile: profile)
                try emit(Sample(
                    blockSize: 32, pooling: strategy.rawValue, historyGradients: nil, iteration: iteration,
                    phase: "synchronized_forward", wallSeconds: elapsed(since: started),
                    peakActiveBytes: Memory.peakMemory, timings: profile, metrics: nil))
            }
        }
    }

    private static func compareOptimizers(
        checkpoint: LoadedTrainingCheckpoint, configuration: GRPOConfiguration, prepared: GRPOPreparedTraining,
        original: ModuleParameters
    ) throws {
        let model = checkpoint.model
        let muon = configuration.optimizerConfiguration
        let rateScales: [Float] = [0.5, 1, 2]
        let candidates = [GRPOOptimizerConfiguration.adam(learningRate: configuration.learningRate)] + rateScales.map { scale in
            GRPOOptimizerConfiguration.muon(learningRate: muon.learningRate * scale,
                adamWLearningRate: configuration.learningRate, weightDecay: configuration.adamWWeightDecay ?? 0.01)
        }
        let hiddenNames = try muon.makeOptimizer(for: model).muonParameterNames
        let originalByName = Dictionary(uniqueKeysWithValues: original.flattened())
        let pooling = checkpoint.configuration.grpoHistoryPooling
        let historyGradients = checkpoint.configuration.grpoHistoryGradients
        let deviceBudget = configuration.updateDeviceBudget(history: checkpoint.configuration.historyArchitecture)
        for iteration in 0..<3 {
            let order = iteration == 1 ? Array(candidates.reversed()) : candidates
            for candidate in order {
                model.update(parameters: original)
                Memory.peakMemory = 0
                let profile = GRPOProfile()
                let optimizer = try candidate.makeOptimizer(for: model)
                let started = ContinuousClock.now
                let metrics = try model.trainGRPO(
                    prepared: prepared, optimizer: optimizer, pooling: pooling, historyGradients: historyGradients,
                    deviceBatchBudget: deviceBudget, profile: profile)
                let duration = elapsed(since: started)
                let peak = Memory.peakMemory
                guard metrics.didUpdate else { throw Train.InputError.invalid("Optimizer comparison requires an eligible update") }
                let updated = model.parameters().flattened()
                let hidden = updateRMS(updated.filter { hiddenNames.contains($0.0) }, original: originalByName)
                let auxiliary = updateRMS(updated.filter { !hiddenNames.contains($0.0) }, original: originalByName)
                guard hidden.count > 0, hidden.rms.isFinite, auxiliary.rms.isFinite else {
                    throw Train.InputError.invalid("Optimizer comparison produced a missing or nonfinite update")
                }
                try emit(OptimizerSample(optimizer: candidate, iteration: iteration, updateSeconds: duration,
                    peakActiveBytes: peak, hiddenMatrixScalars: hidden.count, hiddenMatrixUpdateRMS: hidden.rms,
                    changedHiddenMatrices: hidden.changed, auxiliaryUpdateRMS: auxiliary.rms,
                    timings: profile, metrics: metrics))
            }
        }
    }

    private static func updateRMS(
        _ weights: [(String, MLXArray)], original: [String: MLXArray]
    ) -> (count: Int, rms: Float, changed: Int) {
        let count = weights.reduce(0) { $0 + $1.1.size }
        if count == 0 { return (0, 0, 0) }
        let squares = weights.map { key, value in
            sum(square(value.asType(.float32) - original[key]!.asType(.float32)))
        }
        let values = stacked(squares).asArray(Float.self)
        let rms = sqrt(values.reduce(0.0) { $0 + Double($1) } / Double(count))
        return (count, Float(rms), values.count { $0 > 0 })
    }

    private static func elapsed(since start: ContinuousClock.Instant) -> Double {
        let duration = start.duration(to: .now).components
        return Double(duration.seconds) + Double(duration.attoseconds) / 1e18
    }

    private static func emit(_ value: some Encodable) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        var data = try encoder.encode(value)
        data.append(0x0A)
        try FileHandle.standardOutput.write(contentsOf: data)
    }
}
