import AutoSpireBridge
import AutoSpireCore
import AutoSpireModel
import Foundation

struct GRPOConfiguration: Codable {
    private static let bytesPerMiB = 1 << 20

    struct Engine: Codable {
        let fork: String
        let dotnet: String
        let character: String
        let ascension: Int?
        let actPool: String
        let locale: String
        let decisionBudget: Int
        let timeoutSeconds: Double
        let rngMode: String?
        let rngImplementation: String?

        func collection(
            output: URL, seeds: [String], lanes: Int, policySeed: UInt64,
            batchSize: Int = 1, batchWaitMilliseconds: Int = 0
        ) -> OnlineCollectionOptions {
            OnlineCollectionOptions(
                fork: URL(fileURLWithPath: fork, isDirectory: true),
                dotnet: URL(fileURLWithPath: dotnet), output: output,
                seeds: seeds, lanes: lanes, decisionBudget: decisionBudget,
                character: character, ascension: ascension, actPool: actPool, locale: locale,
                timeout: timeoutSeconds, batchSize: batchSize, batchWaitMilliseconds: batchWaitMilliseconds,
                policySeed: policySeed, reuseEngineProcess: false)
        }
    }

    struct Evaluation: Codable {
        let everyRounds: Int
        let seeds: [String]
    }

    enum OptimizerKind: String, Codable {
        case adam
        case muon
    }

    let rounds: Int
    let groupsPerRound: Int
    let groupSize: Int
    let rolloutConcurrency: Int
    let rolloutBatchSize: Int?
    let rolloutBatchWaitMilliseconds: Int?
    let rolloutBatchWorkLimit: Int?
    let onlinePreparationConcurrency: Int?
    let onlinePreparationBudgetMiB: Int?
    let onlineMaximumInFlight: Int?
    let onlineHistoryCacheMiB: Int?
    let hostColumnCacheMiB: Int?
    let trajectoryPreparationConcurrency: Int?
    let trajectoryPreparationBudgetMiB: Int?
    let trajectoryMemoryBudgetMiB: Int?
    let multiEpisodeDeviceBatches: Bool?
    let deviceBatchBudget: GRPODeviceBatchBudget?
    let profileDeviceMemory: Bool?
    let adaptiveRollout: AdaptiveRollout?
    let decisionsPerGradientBlock: Int
    let mlxCacheLimitMiB: Int?
    let mlxMemoryLimitMiB: Int?
    let trainingSeed: UInt64
    let updateEpochs: Int
    let optimizer: OptimizerKind?
    let learningRate: Float
    let muonLearningRate: Float?
    let adamWWeightDecay: Float?
    let clipEpsilon: Float
    let differenceWeight: Float
    let klWeight: Float
    let behaviorLogProbabilityTolerance: Float
    let engine: Engine
    let evaluation: Evaluation?

    struct AdaptiveRollout: Codable {
        let peakMLXBudgetMiB: Int
        let queueWaitBudgetMilliseconds: Double
    }

    static func load(from file: URL) throws -> Self {
        let configuration = try JSONDecoder().decode(Self.self, from: Data(contentsOf: file))
        try configuration.validate()
        return configuration
    }

    private func validate() throws {
        guard rounds > 0, groupsPerRound > 0, groupSize >= 2, updateEpochs > 0,
              rolloutConcurrency > 0, decisionsPerGradientBlock > 0,
              rolloutBatchSize.map({ $0 > 0 }) ?? true,
              rolloutBatchWaitMilliseconds.map({ $0 >= 0 }) ?? true,
              rolloutBatchWorkLimit.map({ $0 > 0 }) ?? true,
              onlinePreparationConcurrency.map({ $0 >= 0 }) ?? true,
              onlineMaximumInFlight.map({ $0 > 0 }) ?? true,
              trajectoryPreparationConcurrency.map({ $0 >= 0 }) ?? true,
              [onlinePreparationBudgetMiB, trajectoryPreparationBudgetMiB].compactMap({ $0 })
                  .allSatisfy({ (1...(Int.max / Self.bytesPerMiB)).contains($0) }),
              onlineHistoryCacheMiB.map({ (0...(Int.max / Self.bytesPerMiB)).contains($0) }) ?? true,
              hostColumnCacheMiB.map({ (0...(Int.max / Self.bytesPerMiB)).contains($0) }) ?? true,
              mlxCacheLimitMiB.map({ (0...(Int.max / Self.bytesPerMiB)).contains($0) }) ?? true,
              mlxMemoryLimitMiB.map({ (1...(Int.max / Self.bytesPerMiB)).contains($0) }) ?? true,
              learningRate.isFinite, learningRate > 0,
              clipEpsilon.isFinite, clipEpsilon > 0, clipEpsilon < 1,
              differenceWeight.isFinite, differenceWeight >= 0, klWeight.isFinite, klWeight >= 0,
              behaviorLogProbabilityTolerance.isFinite, behaviorLogProbabilityTolerance > 0 else {
            throw Train.InputError.invalid("Invalid GRPO training configuration")
        }
        if let trajectoryMemoryBudgetMiB,
           !(1...(Int.max / Self.bytesPerMiB)).contains(trajectoryMemoryBudgetMiB) {
            throw Train.InputError.invalid("trajectoryMemoryBudgetMiB must be positive and fit in bytes")
        }
        if optimizer == .muon {
            guard let muonLearningRate, muonLearningRate.isFinite, muonLearningRate > 0,
                  adamWWeightDecay.map({ $0.isFinite && $0 >= 0 }) ?? true else {
                throw Train.InputError.invalid("Muon requires a positive muonLearningRate and nonnegative AdamW weight decay")
            }
        } else if muonLearningRate != nil || adamWWeightDecay != nil {
            throw Train.InputError.invalid("muonLearningRate and adamWWeightDecay require optimizer muon")
        }
        if let deviceBatchBudget {
            guard [deviceBatchBudget.maximumEpisodes, deviceBatchBudget.maximumSceneTokens,
                   deviceBatchBudget.maximumSceneAttentionPairs, deviceBatchBudget.maximumHistorySteps,
                   deviceBatchBudget.maximumHistoryFieldRows, deviceBatchBudget.maximumHistoryAttentionPairs,
                   deviceBatchBudget.maximumSceneActivationBytes, deviceBatchBudget.maximumHistoryRecurrentCells]
                .compactMap({ $0 }).allSatisfy({ $0 > 0 }) else {
                throw Train.InputError.invalid("GRPO device batch limits must be positive")
            }
        }
        if let adaptiveRollout {
            guard (1...(Int.max / Self.bytesPerMiB)).contains(adaptiveRollout.peakMLXBudgetMiB),
                  adaptiveRollout.queueWaitBudgetMilliseconds.isFinite, adaptiveRollout.queueWaitBudgetMilliseconds > 0 else {
                throw Train.InputError.invalid("Invalid adaptive GRPO rollout budget")
            }
        }
        guard !engine.fork.isEmpty, !engine.dotnet.isEmpty, !engine.character.isEmpty, !engine.locale.isEmpty,
              engine.ascension.map({ (0...10).contains($0) }) ?? true,
              ["legacy_default", "standard_unlocked", "native_profile"].contains(engine.actPool),
              engine.decisionBudget > 0, engine.timeoutSeconds.isFinite, engine.timeoutSeconds > 0 else {
            throw Train.InputError.invalid("Invalid GRPO engine configuration")
        }
        guard (engine.rngMode ?? LiveArchiveIdentity.exactRNGMode) == LiveArchiveIdentity.exactRNGMode,
              (engine.rngImplementation ?? LiveArchiveIdentity.nativeRNGImplementation)
                  == LiveArchiveIdentity.nativeRNGImplementation else {
            throw Train.InputError.invalid("Unsupported RNG mode or implementation")
        }
        if let evaluation {
            let seeds = evaluation.seeds.map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
                    .replacingOccurrences(of: "O", with: "0").replacingOccurrences(of: "I", with: "1")
            }
            guard evaluation.everyRounds > 0, !seeds.isEmpty, Set(seeds).count == seeds.count,
                  seeds.allSatisfy({ !$0.isEmpty && !$0.hasPrefix("GRP-") }) else {
                throw Train.InputError.invalid("Evaluation needs distinct nonempty seeds outside the GRPO training namespace")
            }
        }
    }

    var objective: GRPOOptions {
        GRPOOptions(
            clipEpsilon: clipEpsilon, differenceWeight: differenceWeight, klWeight: klWeight,
            behaviorLogProbabilityTolerance: behaviorLogProbabilityTolerance,
            decisionsPerGradientBlock: decisionsPerGradientBlock)
    }

    var mlxCacheLimitBytes: Int? {
        mlxCacheLimitMiB.map { $0 * Self.bytesPerMiB }
    }

    var mlxMemoryLimitBytes: Int? {
        mlxMemoryLimitMiB.map { $0 * Self.bytesPerMiB }
    }

    var optimizerConfiguration: GRPOOptimizerConfiguration {
        if let muonLearningRate {
            return .muon(learningRate: muonLearningRate, adamWLearningRate: learningRate,
                         weightDecay: adamWWeightDecay ?? 0.01)
        }
        return .adam(learningRate: learningRate)
    }

    func updateDeviceBudget(history: HistoryArchitecture) -> GRPODeviceBatchBudget? {
        if let deviceBatchBudget { return deviceBatchBudget }
        if history == .gru {
            return GRPODeviceBatchBudget(maximumEpisodes: multiEpisodeDeviceBatches == false ? 1 : 4)
        }
        return multiEpisodeDeviceBatches == true ? GRPODeviceBatchBudget() : nil
    }

    var trajectoryPreparationWorkers: Int { trajectoryPreparationConcurrency ?? 2 }
    var trajectoryPreparationBudgetBytes: Int { (trajectoryPreparationBudgetMiB ?? 64) * Self.bytesPerMiB }
    var hostColumnCacheBytes: Int { (hostColumnCacheMiB ?? 0) * Self.bytesPerMiB }
    var trajectoryMemoryBudgetBytes: Int {
        (trajectoryMemoryBudgetMiB ?? 2_048) * Self.bytesPerMiB
    }

    var onlineScheduling: OnlinePolicyScheduling {
        OnlinePolicyScheduling(preparationWorkers: onlinePreparationConcurrency ?? 2,
            batchWorkLimit: rolloutBatchWorkLimit ?? 65_536, maxInFlightRequests: onlineMaximumInFlight ?? 16,
            maxPreparedBytes: (onlinePreparationBudgetMiB ?? 64) * Self.bytesPerMiB,
            historyCacheBytes: (onlineHistoryCacheMiB ?? 0) * Self.bytesPerMiB)
    }

    func identity(model: SceneModelConfiguration) throws -> String {
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        var training = try decoder.decode(JSONValue.self, from: encoder.encode(self)).objectValue ?? [:]
        var engineIdentity = training["engine"]?.objectValue ?? [:]
        engineIdentity["rngMode"] = .string(LiveArchiveIdentity.exactRNGMode)
        engineIdentity["rngImplementation"] = .string(LiveArchiveIdentity.nativeRNGImplementation)
        training["engine"] = .object(engineIdentity)
        for key in ["rounds", "rolloutConcurrency", "rolloutBatchSize", "rolloutBatchWaitMilliseconds",
                    "rolloutBatchWorkLimit", "onlinePreparationConcurrency", "onlinePreparationBudgetMiB",
                    "onlineMaximumInFlight", "onlineHistoryCacheMiB", "hostColumnCacheMiB", "trajectoryPreparationConcurrency",
                    "trajectoryPreparationBudgetMiB", "trajectoryMemoryBudgetMiB",
                    "multiEpisodeDeviceBatches", "adaptiveRollout",
                    "deviceBatchBudget", "profileDeviceMemory", "decisionsPerGradientBlock", "mlxCacheLimitMiB",
                    "mlxMemoryLimitMiB", "behaviorLogProbabilityTolerance"] {
            training.removeValue(forKey: key)
        }
        if optimizer == .muon {
            training["adamWWeightDecay"] = .number(Double(adamWWeightDecay ?? 0.01))
        } else {
            training.removeValue(forKey: "optimizer")
        }
        // Encode the sampler seed as a string so the identity preserves all 64 bits.
        training["trainingSeed"] = .string(String(trainingSeed))
        let model = try decoder.decode(JSONValue.self, from: encoder.encode(model))
        return try contentID(kind: "grpo-experiment-v1", value: .object([
            "model": model, "training": .object(training),
            "score_target": .string(ArchiveScoreTarget.remainingProgress.rawValue),
        ]))
    }
}

extension SceneModelConfiguration {
    var grpoHistoryPooling: HistoryPoolingStrategy { precision == .bfloat16 ? .bucketed : .baseline }

    var grpoHistoryGradients: GRPOHistoryGradientStrategy {
        historyArchitecture == .gru || precision == .bfloat16 ? .episodeAdjoint : .blockRecompute
    }
}
