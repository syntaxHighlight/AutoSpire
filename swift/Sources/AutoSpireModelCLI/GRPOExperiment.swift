import AutoSpireBridge
import AutoSpireCore
import AutoSpireModel
import Darwin
import Foundation
import MLX

enum GRPOExperiment {
    private struct RoundReport: Encodable {
        let round: Int
        let attempt: Int
        let behaviorPolicyID: String
        let groupPlanIDs: [String]
        let eligibleGroups: Int
        let recapturedGroups: [Int]
        let wins: Int
        let defeats: Int
        let captureAndQualificationWallSeconds: Double
        let collectionTailWallSeconds: Double
        let verificationServiceSeconds: Double
        let episodePreparationServiceSeconds: Double
        let referenceScoringWallSeconds: Double
        let preparationWallSeconds: Double
        let updateWallSeconds: Double
        let policyObjectiveDecisions: Int
        let sceneEntitiesP50: Int?
        let sceneEntitiesP95: Int?
        let historyRecordsPerStepP95: Int?
        let metrics: [GRPOMetrics]
        let updateProfiles: [GRPOProfile]
    }

    private struct Attempt: Codable, Equatable {
        let round: Int
        let behaviorPolicyID: String
    }

    private actor PreparedEpisodes {
        private var runs: [String: GRPOPreparedEpisode] = [:]

        func store(_ episode: GRPOPreparedEpisode, for runID: String) throws {
            guard runs[runID] == nil else {
                throw Train.InputError.invalid("GRPO prepared one run more than once")
            }
            runs[runID] = episode
        }

        func take() -> [String: GRPOPreparedEpisode] {
            let result = runs
            runs.removeAll()
            return result
        }
    }

    static func run(arguments: [String]) async throws {
        let started = ContinuousClock.now
        guard arguments.count == 3 else {
            throw Train.InputError.invalid(
                "Usage: autospire-model train <model-config.json> <training-config.json> <experiment-directory>")
        }
        let modelConfiguration = try JSONDecoder().decode(
            SceneModelConfiguration.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[0])))
        let configuration = try GRPOConfiguration.load(from: URL(fileURLWithPath: arguments[1]))
        let experimentID = try configuration.identity(model: modelConfiguration)
        let directory = URL(fileURLWithPath: arguments[2], isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let lock = open(directory.appending(path: "train.lock").path, O_CREAT | O_RDWR | O_NOFOLLOW, 0o600)
        guard lock >= 0 else { throw Train.InputError.invalid("Could not open the experiment lock") }
        defer { close(lock) }
        guard flock(lock, LOCK_EX | LOCK_NB) == 0 else {
            throw Train.InputError.invalid("Another trainer holds the experiment lock")
        }
        if let cacheLimit = configuration.mlxCacheLimitBytes {
            Memory.cacheLimit = cacheLimit
        }
        if let memoryLimit = configuration.mlxMemoryLimitBytes {
            Memory.memoryLimit = memoryLimit
        }

        let workerPool = try OnlineCollector.GRPOWorkerPool(rolloutConcurrency: configuration.rolloutConcurrency)
        do {
            try await train(configuration: configuration, modelConfiguration: modelConfiguration,
                            experimentID: experimentID, directory: directory, started: started, workerPool: workerPool)
        } catch {
            await workerPool.close()
            throw error
        }
        await workerPool.close()
    }

    private static func train(
        configuration: GRPOConfiguration, modelConfiguration: SceneModelConfiguration,
        experimentID: String, directory: URL, started: ContinuousClock.Instant, workerPool: OnlineCollector.GRPOWorkerPool
    ) async throws {
        let checkpoints = directory.appending(path: "checkpoints", directoryHint: .isDirectory)
        let rollouts = directory.appending(path: "rollouts", directoryHint: .isDirectory)
        for path in [checkpoints, rollouts] {
            try FileManager.default.createDirectory(at: path, withIntermediateDirectories: true)
        }
        let latest = try latestIndex(in: checkpoints, prefix: "round-")
        var attempt = try latestIndex(in: rollouts, prefix: "attempt-") ?? 0
        let memoryBudget = configuration.trajectoryMemoryBudgetBytes
        var preparedFirstGroup: OnlineCollector.PreparedGRPO?
        if latest == nil {
            guard attempt == 0 else {
                throw Train.InputError.invalid("Experiment rollouts lack their round-zero checkpoint")
            }
            let options = groupOptions(configuration, in: rollouts.appending(path: "attempt-1"), attempt: 1, group: 1)
            let prepared = try await OnlineCollector.prepareGRPO(
                options, trajectoryMemoryByteBudget: memoryBudget, pool: workerPool)
            try initialize(
                catalog: prepared.catalog, directory: directory, checkpoints: checkpoints,
                configuration: configuration, modelConfiguration: modelConfiguration, experimentID: experimentID)
            preparedFirstGroup = prepared
        }
        var round = latest ?? 0
        let state = try TrainingCheckpoint.load(from: checkpoint(round, in: checkpoints))
        guard state.experimentID == experimentID, state.configuration == modelConfiguration,
              state.optimizer.configuration == configuration.optimizerConfiguration,
              state.completedRounds == round, let catalogID = state.vocabulary.definitionCatalogID else {
            throw Train.InputError.invalid("Checkpoint lacks its bound catalog or disagrees with the experiment configuration, optimizer, or round")
        }
        if let preparedFirstGroup, preparedFirstGroup.catalog.id != catalogID {
            throw Train.InputError.invalid("Round-zero checkpoint disagrees with the prepared catalog")
        }
        var policyID = state.policyID
        let parameterCount = state.model.parameters().flattened().reduce(0) { $0 + $1.1.size }
        let pooling = modelConfiguration.grpoHistoryPooling
        let historyGradients = modelConfiguration.grpoHistoryGradients
        let deviceBatchBudget = configuration.updateDeviceBudget(history: modelConfiguration.historyArchitecture)
        try emit(.object([
            "type": .string("grpo_started"), "experiment_id": .string(experimentID),
            "rng_mode": .string(LiveArchiveIdentity.exactRNGMode),
            "rng_implementation": .string(LiveArchiveIdentity.nativeRNGImplementation),
            "completed_rounds": .number(Double(round)), "policy_id": .string(policyID), "catalog_id": .string(catalogID),
            "parameter_count": .number(Double(parameterCount)), "elapsed_seconds": .number(wallSeconds(since: started)),
            "precision": .string(modelConfiguration.precision.rawValue),
            "history_architecture": .string(modelConfiguration.historyArchitecture.rawValue),
            "optimizer": .string(state.optimizer.configuration.kind.rawValue),
            "optimizer_learning_rate": .number(Double(state.optimizer.configuration.learningRate)),
            "optimizer_adamw_learning_rate": state.optimizer.configuration.adamWLearningRate.map { .number(Double($0)) } ?? .null,
            "rollout_concurrency": .number(Double(configuration.rolloutConcurrency)),
            "rollout_batch_limit": .number(Double(min(configuration.groupSize, configuration.rolloutBatchSize ?? configuration.rolloutConcurrency))),
            "trajectory_preparation_concurrency": .number(Double(configuration.trajectoryPreparationWorkers)),
            "trajectory_memory_budget_bytes": .number(Double(memoryBudget)),
            "online_preparation_concurrency": .number(Double(configuration.onlinePreparationConcurrency ?? 2)),
            "multi_episode_device_batches": .bool((deviceBatchBudget?.maximumEpisodes ?? 1) > 1),
            "device_batch_episode_limit": .number(Double(deviceBatchBudget?.maximumEpisodes ?? 1)),
            "decisions_per_gradient_block": .number(Double(configuration.decisionsPerGradientBlock)),
            "history_pooling": .string(pooling.rawValue), "history_gradients": .string(historyGradients.rawValue),
            "mlx_cache_limit_bytes": .number(Double(Memory.cacheLimit)),
            "mlx_memory_limit_bytes": .number(Double(Memory.memoryLimit)),
            "synchronized_update_profile": .bool(configuration.profileDeviceMemory == true),
        ]))
        try await evaluateIfDue(
            configuration, round: round, policyID: policyID, catalogID: catalogID, checkpoint: checkpoint(round, in: checkpoints),
            experiment: directory)
        let reference = configuration.klWeight > 0 && round < configuration.rounds
            ? try TrainingCheckpoint.load(from: checkpoint(0, in: checkpoints)).model : nil

        let hostPreparer = state.model.hostPreparer
        let includeDifference = configuration.differenceWeight > 0
        let onlineScheduling = configuration.onlineScheduling
        var tuner = configuration.adaptiveRollout.map {
            RolloutConcurrencyTuner(maximumConcurrency: configuration.rolloutConcurrency, options: $0)
        }
        var processPeakMemory = Memory.peakMemory
        while round < configuration.rounds {
            try Task.checkCancellation()
            let roundStarted = ContinuousClock.now
            Memory.peakMemory = 0
            var roundPeakMemory = 0
            let attemptDirectory = try openAttempt(
                Attempt(round: round + 1, behaviorPolicyID: policyID), in: rollouts, index: &attempt)
            var behavior: OnlineScenePolicy?
            var groups: [[GRPOPreparedRollout]] = []
            var auxiliary: [GRPOPreparedEpisode] = []
            var planIDs: [String] = []
            var recapturedGroups: [Int] = []
            var wins = 0
            var defeats = 0
            var captureSeconds = 0.0
            var collectionTailSeconds = 0.0
            var verificationServiceSeconds = 0.0
            var episodePreparationServiceSeconds = 0.0
            var referenceScoringSeconds = 0.0
            var preparationSeconds = 0.0
            for group in 1...configuration.groupsPerRound {
                try Task.checkCancellation()
                let options = groupOptions(configuration, in: attemptDirectory, attempt: attempt, group: group)
                let groupDirectory = options.output
                if groupDirectory.lastPathComponent != "group-\(group)" { recapturedGroups.append(group) }
                let preparedEpisodes = PreparedEpisodes()
                let frozenPolicy: OnlineScenePolicy
                if let behavior {
                    frozenPolicy = behavior
                } else {
                    let frozen = try TrainingCheckpoint.loadOnlinePolicy(from: checkpoint(round, in: checkpoints))
                    guard frozen.policyID == policyID else {
                        throw Train.InputError.invalid("Frozen sampler disagrees with the current checkpoint")
                    }
                    frozenPolicy = frozen.policy
                    behavior = frozenPolicy
                }
                let cache = configuration.trajectoryPreparationWorkers > 0 && configuration.hostColumnCacheBytes > 0
                    ? GRPOHostColumnCache(byteBudget: configuration.hostColumnCacheBytes) : nil
                let sampler = frozenPolicy.collectorPolicy(id: policyID, scheduling: onlineScheduling, trainingCache: cache)
                let prepared: OnlineCollector.PreparedGRPO
                if let first = preparedFirstGroup {
                    prepared = first
                    preparedFirstGroup = nil
                } else {
                    prepared = try await OnlineCollector.prepareGRPO(
                        options, expectedCatalogID: catalogID, trajectoryMemoryByteBudget: memoryBudget,
                        pool: workerPool)
                }
                let prepareEpisode: (@Sendable (Int, VerifiedLiveRun) async throws -> Void)?
                if configuration.trajectoryPreparationWorkers > 0 {
                    prepareEpisode = { _, run in
                        let episode: GRPOPreparedEpisode
                        if let cache {
                            episode = try await cache.prepare(run, using: hostPreparer, includeDifference: includeDifference)
                        } else {
                            let steps = try PolicyTrainingStep.episode(from: run)
                            episode = try hostPreparer.prepareGRPOEpisode(steps: steps, includeDifference: includeDifference)
                        }
                        try await preparedEpisodes.store(episode, for: run.identity.runID)
                    }
                } else {
                    prepareEpisode = nil
                }
                roundPeakMemory = max(roundPeakMemory, Memory.peakMemory)
                Memory.peakMemory = 0
                let collection = try await OnlineCollector.collectGRPO(
                    prepared, policy: sampler, rolloutConcurrencyLimit: tuner?.activeConcurrency,
                    preparationConcurrency: configuration.trajectoryPreparationWorkers,
                    preparationByteBudget: configuration.trajectoryPreparationBudgetBytes, onVerifiedRun: prepareEpisode)
                captureSeconds += (collection.manifest["wall_ms"]?.numberValue ?? 0) / 1_000
                let pipeline = collection.manifest["grpo_pipeline"]
                collectionTailSeconds += (pipeline?["tail_wall_ms"]?.numberValue ?? 0) / 1_000
                verificationServiceSeconds += (pipeline?["verification_service_ms"]?.numberValue ?? 0) / 1_000
                episodePreparationServiceSeconds += (pipeline?["preparation_service_ms"]?.numberValue ?? 0) / 1_000
                if let decision = tuner?.observe(collection.manifest, peakMLXActiveBytes: Memory.peakMemory,
                    qualified: collection.runs != nil) {
                    try emit(.object([
                        "type": .string("grpo_rollout_concurrency_changed"), "round": .number(Double(round + 1)),
                        "previous": .number(Double(decision.previous)), "next": .number(Double(decision.next)),
                        "reason": .string(decision.reason),
                    ]))
                }
                try checkTrajectoryBudget(collection.manifest, in: groupDirectory)
                if collection.runs != nil, let slot = collection.preparationFailures.keys.min(),
                   let detail = collection.preparationFailures[slot] {
                    throw Train.InputError.invalid("GRPO CPU preparation failed at original slot \(slot): \(detail)")
                }
                planIDs.append(collection.plan.planID)
                for run in collection.completeRuns {
                    if run.outcome.victoryScore == 1 { wins += 1 } else { defeats += 1 }
                }
                let preparationStarted = ContinuousClock.now
                let preparedByRun = await preparedEpisodes.take()
                func payload(_ run: VerifiedLiveRun, includePolicy: Bool) throws -> GRPOPreparedEpisode {
                    if let prepared = preparedByRun[run.identity.runID] { return prepared }
                    return try hostPreparer.prepareGRPOEpisode(steps: PolicyTrainingStep.episode(from: run),
                        includePolicy: includePolicy, includeDifference: includeDifference)
                }
                if let runs = collection.runs, let scores = collection.scores {
                    let episodes = try runs.map { try payload($0, includePolicy: true) }
                    let steps = episodes.map(\.steps)
                    let referenceLogs: [[Float]]?
                    if let reference {
                        let scoringStarted = ContinuousClock.now
                        referenceLogs = try reference.recordedLogProbabilities(episodes: steps)
                        referenceScoringSeconds += wallSeconds(since: scoringStarted)
                    } else {
                        referenceLogs = nil
                    }
                    let logs = try rolloutLogs(runs, episodes: steps, policyID: policyID, referenceScores: referenceLogs)
                    groups.append(episodes.indices.map { index in
                        GRPOPreparedRollout(episode: episodes[index], reward: scores[index],
                            behaviorLogProbabilities: logs[index].behavior, referenceLogProbabilities: logs[index].reference)
                    })
                } else if includeDifference {
                    auxiliary += try collection.completeRuns.map { try payload($0, includePolicy: false) }
                }
                preparationSeconds += wallSeconds(since: preparationStarted)
                var collectedEvent: [String: JSONValue] = [
                    "type": .string("grpo_group"), "round": .number(Double(round + 1)),
                    "plan_id": .string(collection.plan.planID), "eligible": .bool(collection.runs != nil),
                    "directory": .string(groupDirectory.path),
                ]
                if let cache { collectedEvent["host_column_cache"] = await cache.telemetry }
                collectedEvent["trajectory_memory"] = collection.manifest["trajectory_memory"]
                try emit(.object(collectedEvent))
            }
            try Task.checkCancellation()
            var metrics: [GRPOMetrics] = []
            var updateProfiles: [GRPOProfile] = []
            var updateSeconds = 0.0
            if !groups.isEmpty || includeDifference && auxiliary.contains(where: { !$0.steps.isEmpty }) {
                let preparationStarted = ContinuousClock.now
                let prepared = try state.model.prepareGRPO(
                    preparedGroups: groups, preparedAuxiliaryEpisodes: auxiliary.filter { !$0.steps.isEmpty },
                    options: configuration.objective)
                preparationSeconds += wallSeconds(since: preparationStarted)
                let updateStarted = ContinuousClock.now
                for epoch in 0..<configuration.updateEpochs {
                    try Task.checkCancellation()
                    let profile = GRPOProfile(synchronizedStages: configuration.profileDeviceMemory == true)
                    metrics.append(try state.model.trainGRPO(
                        prepared: prepared, optimizer: state.optimizer, verifyBehavior: epoch == 0,
                        pooling: pooling, historyGradients: historyGradients,
                        deviceBatchBudget: deviceBatchBudget, profile: profile))
                    updateProfiles.append(profile)
                    roundPeakMemory = max(roundPeakMemory, profile.peakActiveBytes, Memory.peakMemory)
                }
                updateSeconds = wallSeconds(since: updateStarted)
            }
            let accepted = !groups.isEmpty || metrics.contains(where: \.didUpdate)
            let policyObjectiveDecisions = metrics.first(where: \.didUpdate)?.policyObjectiveDecisionCount ?? 0
            var sceneSizes: [Int] = []
            var historyRecordSizes: [Int] = []
            let objectiveEpisodes = groups.lazy.flatMap { $0 }.map(\.episode)
            for episode in Array(objectiveEpisodes) + auxiliary {
                for step in episode.steps {
                    sceneSizes.append(step.scene.entities.count)
                    historyRecordSizes.append(step.historyTokens.count)
                }
            }
            let report = RoundReport(
                round: round + 1, attempt: attempt, behaviorPolicyID: policyID, groupPlanIDs: planIDs,
                eligibleGroups: groups.count, recapturedGroups: recapturedGroups,
                wins: wins, defeats: defeats, captureAndQualificationWallSeconds: captureSeconds,
                collectionTailWallSeconds: collectionTailSeconds, verificationServiceSeconds: verificationServiceSeconds,
                episodePreparationServiceSeconds: episodePreparationServiceSeconds,
                referenceScoringWallSeconds: referenceScoringSeconds,
                preparationWallSeconds: preparationSeconds - referenceScoringSeconds,
                updateWallSeconds: updateSeconds, policyObjectiveDecisions: policyObjectiveDecisions,
                sceneEntitiesP50: percentile(0.5, of: sceneSizes), sceneEntitiesP95: percentile(0.95, of: sceneSizes),
                historyRecordsPerStepP95: percentile(0.95, of: historyRecordSizes), metrics: metrics,
                updateProfiles: updateProfiles)
            try Task.checkCancellation()
            let reportFile = attemptDirectory.appending(path: accepted ? "metrics.json" : "rejected.json")
            try write(report, to: reportFile)
            guard accepted else {
                throw Train.InputError.invalid("No eligible GRPO group or usable difference labels in \(attemptDirectory.path)")
            }
            let nextCheckpoint = checkpoint(round + 1, in: checkpoints)
            let checkpointStarted = ContinuousClock.now
            policyID = try TrainingCheckpoint.save(
                in: nextCheckpoint, configuration: modelConfiguration, vocabulary: state.vocabulary,
                model: state.model, optimizer: state.optimizer, completedRounds: round + 1, experimentID: experimentID)
            round += 1
            roundPeakMemory = max(roundPeakMemory, Memory.peakMemory)
            processPeakMemory = max(processPeakMemory, roundPeakMemory)
            let roundSeconds = wallSeconds(since: roundStarted)
            try emit(.object([
                "type": .string("grpo_round_committed"), "round": .number(Double(round)),
                "policy_id": .string(policyID), "checkpoint": .string(nextCheckpoint.path),
                "eligible_groups": .number(Double(groups.count)),
                "committed_policy_decisions": .number(Double(policyObjectiveDecisions)),
                "committed_policy_decisions_per_second": .number(Double(policyObjectiveDecisions) / roundSeconds),
                "checkpoint_wall_seconds": .number(wallSeconds(since: checkpointStarted)),
                "round_wall_seconds": .number(roundSeconds),
                "elapsed_seconds": .number(wallSeconds(since: started)),
                "peak_mlx_active_bytes": .number(Double(processPeakMemory)),
                "round_peak_mlx_active_bytes": .number(Double(roundPeakMemory)),
                "mlx_active_bytes": .number(Double(Memory.activeMemory)),
                "mlx_cache_bytes": .number(Double(Memory.cacheMemory)),
                "metrics": .string(reportFile.path),
            ]))
            try await evaluateIfDue(
                configuration, round: round, policyID: policyID, catalogID: catalogID,
                checkpoint: nextCheckpoint, experiment: directory)
        }
    }

    private static func wallSeconds(since start: ContinuousClock.Instant) -> Double {
        let duration = start.duration(to: .now).components
        return Double(duration.seconds) + Double(duration.attoseconds) / 1e18
    }

    private static func percentile(_ fraction: Double, of values: [Int]) -> Int? {
        values.isEmpty ? nil : values.sorted()[Int(ceil(Double(values.count) * fraction)) - 1]
    }

    private static func groupOptions(
        _ configuration: GRPOConfiguration, in attemptDirectory: URL, attempt: Int, group: Int
    ) -> OnlineCollectionOptions {
        let seed = "GRP-\(String(configuration.trainingSeed, radix: 16))-\(attempt)-\(group)".uppercased()
        return configuration.engine.collection(
            output: nextCaptureDirectory(named: "group-\(group)", in: attemptDirectory),
            seeds: [seed], lanes: configuration.groupSize, policySeed: configuration.trainingSeed,
            batchSize: min(configuration.groupSize, configuration.rolloutBatchSize ?? configuration.rolloutConcurrency),
            batchWaitMilliseconds: configuration.rolloutBatchWaitMilliseconds ?? 2)
    }

    // A restarted trainer has lost the captured trajectories. Keep the seeds and previous diagnostics.
    private static func nextCaptureDirectory(named name: String, in parent: URL) -> URL {
        var output = parent.appending(path: name, directoryHint: .isDirectory)
        var capture = 1
        while FileManager.default.fileExists(atPath: output.path) {
            capture += 1
            output = parent.appending(path: "\(name)-capture-\(capture)", directoryHint: .isDirectory)
        }
        return output
    }

    private static func openAttempt(_ attempt: Attempt, in directory: URL, index: inout Int) throws -> URL {
        let manager = FileManager.default
        if index > 0 {
            let previous = directory.appending(path: "attempt-\(index)", directoryHint: .isDirectory)
            let receipt = previous.appending(path: "attempt.json")
            if manager.fileExists(atPath: receipt.path),
               !manager.fileExists(atPath: previous.appending(path: "rejected.json").path),
               try JSONDecoder().decode(Attempt.self, from: Data(contentsOf: receipt)) == attempt {
                return previous
            }
        }
        index += 1
        let next = directory.appending(path: "attempt-\(index)", directoryHint: .isDirectory)
        try manager.createDirectory(at: next, withIntermediateDirectories: false)
        try write(attempt, to: next.appending(path: "attempt.json"))
        return next
    }

    private static func initialize(
        catalog: DefinitionCatalog, directory: URL, checkpoints: URL, configuration: GRPOConfiguration,
        modelConfiguration: SceneModelConfiguration, experimentID: String
    ) throws {
        let vocabulary = EntityVocabulary(catalog: catalog)
        let model = try modelConfiguration.makePolicy(vocabulary: vocabulary, seed: configuration.trainingSeed)
        try write(configuration, to: directory.appending(path: "training.json"))
        try write(modelConfiguration, to: directory.appending(path: "model.json"))
        _ = try TrainingCheckpoint.save(
            in: checkpoint(0, in: checkpoints), configuration: modelConfiguration, vocabulary: vocabulary,
            model: model, optimizer: configuration.optimizerConfiguration.makeOptimizer(for: model),
            completedRounds: 0, experimentID: experimentID)
    }

    static func makeRollouts(
        _ runs: [VerifiedLiveRun], scores: [Double], policyID: String, reference: ScenePolicy?
    ) throws -> [GRPORollout] {
        guard runs.count == scores.count else {
            throw Train.InputError.invalid("GRPO scores and verified members must align")
        }
        let episodes = try runs.map { try PolicyTrainingStep.episode(from: $0) }
        let referenceScores = try reference?.recordedLogProbabilities(episodes: episodes)
        let logs = try rolloutLogs(runs, episodes: episodes, policyID: policyID, referenceScores: referenceScores)
        return episodes.indices.map { index in
            GRPORollout(steps: episodes[index], reward: scores[index], behaviorLogProbabilities: logs[index].behavior,
                referenceLogProbabilities: logs[index].reference)
        }
    }

    private static func rolloutLogs(
        _ runs: [VerifiedLiveRun], episodes: [[PolicyTrainingStep]], policyID: String, referenceScores: [[Float]]?
    ) throws -> [(behavior: [Double], reference: [Double]?)] {
        return try runs.indices.map { index in
            let steps = episodes[index]
            let decisions = runs[index].policyDecisions
            guard steps.count == decisions.count else {
                throw Train.InputError.invalid("Settled steps and sampled policy decisions must align")
            }
            let logProbabilities = try zip(steps, decisions).map { step, decision -> Double in
                guard step.action == decision.action else {
                    throw Train.InputError.invalid("Settled action differs from sampled action")
                }
                guard step.space.hasChoice else { return 0 }
                guard let behavior = decision.behavior, behavior.policyID == policyID else {
                    throw Train.InputError.invalid("Sampled action lacks its frozen behavior probability")
                }
                return behavior.logProbability
            }
            return (logProbabilities, referenceScores?[index].map(Double.init))
        }
    }

    private static func evaluateIfDue(
        _ configuration: GRPOConfiguration, round: Int, policyID: String, catalogID: String, checkpoint: URL, experiment: URL
    ) async throws {
        guard round > 0, let evaluation = configuration.evaluation, round % evaluation.everyRounds == 0 else { return }
        let parent = experiment.appending(path: "evaluation", directoryHint: .isDirectory)
        let name = "round-\(round)"
        let metricsFile = parent.appending(path: name, directoryHint: .isDirectory).appending(path: "metrics.json")
        if FileManager.default.fileExists(atPath: metricsFile.path) { return }
        let directory = nextCaptureDirectory(named: name, in: parent)
        let frozen = try TrainingCheckpoint.loadOnlinePolicy(from: checkpoint)
        guard frozen.policyID == policyID else {
            throw Train.InputError.invalid("Evaluation policy disagrees with the committed checkpoint")
        }
        let (manifest, runs) = try await OnlineCollector.collectMemory(
            configuration.engine.collection(
                output: directory, seeds: evaluation.seeds, lanes: 1, policySeed: configuration.trainingSeed),
            policy: frozen.policy.collectorPolicy(id: policyID),
            trajectoryMemoryByteBudget: configuration.trajectoryMemoryBudgetBytes, expectedCatalogID: catalogID)
        try checkTrajectoryBudget(manifest, in: directory)
        let rows = (manifest["lanes"]?.arrayValue ?? []).flatMap { $0["episodes"]?.arrayValue ?? [$0] }
        guard manifest["model"]?["policy_id"] == .string(policyID), manifest["catalog"]?["id"] == .string(catalogID),
              manifest["rng_mode"] == .string(LiveArchiveIdentity.exactRNGMode),
              manifest["rng_implementation"] == .string(LiveArchiveIdentity.nativeRNGImplementation),
              rows.map({ $0["seed"]?.stringValue }) == evaluation.seeds.map(Optional.some) else {
            throw Train.InputError.invalid("Evaluation disagrees with the checkpoint or held-out seeds")
        }
        let scores = try runs.compactMap { try $0.score(.remainingProgress) }
        let report = JSONValue.object([
            "type": .string("grpo_evaluation"), "round": .number(Double(round)),
            "rng_mode": .string(LiveArchiveIdentity.exactRNGMode),
            "rng_implementation": .string(LiveArchiveIdentity.nativeRNGImplementation),
            "policy_id": .string(policyID), "status": .string("completed"), "attempts": .number(Double(rows.count)),
            "directory": .string(directory.path),
            "wins": .number(Double(runs.reduce(0) { $0 + $1.outcome.victoryScore })),
            "verified_terminal_runs": .number(Double(runs.count)),
            "run_stops": .array(rows.map { $0["stop"] ?? .null }),
            "known_scores": .number(Double(scores.count)),
            "mean_remaining_progress": scores.isEmpty ? .null : .number(scores.reduce(0, +) / Double(scores.count)),
        ])
        try Task.checkCancellation()
        try write(report, to: metricsFile)
        try emit(report)
    }

    private static func checkTrajectoryBudget(_ manifest: JSONValue, in directory: URL) throws {
        if let rejected = manifest["trajectory_memory"]?["rejected_reservations"]?.intValue, rejected > 0 {
            throw Train.InputError.invalid("GRPO trajectory memory budget exhausted in \(directory.path)")
        }
    }

    private static func checkpoint(_ round: Int, in directory: URL) -> URL {
        directory.appending(path: "round-\(round)", directoryHint: .isDirectory)
    }

    private static func latestIndex(in directory: URL, prefix: String) throws -> Int? {
        try FileManager.default.contentsOfDirectory(atPath: directory.path)
            .compactMap { name in name.hasPrefix(prefix) ? Int(name.dropFirst(prefix.count)) : nil }
            .max()
    }

    private static func write<Value: Encodable>(_ value: Value, to file: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(value).write(to: file, options: .atomic)
    }

    private static func emit(_ row: JSONValue) throws {
        try FileHandle.standardOutput.write(contentsOf: Data((canonicalJSON(row) + "\n").utf8))
    }
}
