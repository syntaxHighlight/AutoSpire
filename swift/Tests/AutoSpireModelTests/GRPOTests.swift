import AutoSpireBridge
import AutoSpireCore
import Foundation
import MLX
import MLXOptimizers
import Testing

@testable import AutoSpireModel

@Test func grpoPopulationAdvantagesPreserveSignedDifferencesAndExactTies() throws {
    let magnitude = Float(1.5).squareRoot()
    let advantages = try grpoAdvantages([0, 0.5, 1])
    #expect(abs(advantages[0] + magnitude) < 1e-6)
    #expect(advantages[1] == 0)
    #expect(abs(advantages[2] - magnitude) < 1e-6)
    #expect(try grpoAdvantages([0.42, 0.42, 0.42]) == [0, 0, 0])
    #expect(try grpoAdvantages([0.5, Double(0.5).nextUp]) == [-1, 1])
    #expect(throws: ModelInputError.self) { try grpoAdvantages([1, .infinity]) }
    #expect(throws: ModelInputError.self) { try grpoAdvantages([1]) }
}

@Test func grpoClipsOnlyTheAdvantageImprovingSideOfTheRatio() {
    Device.withDefaultDevice(.cpu) {
        let ratios = MLXArray([Float(0.5), 1.5])
        #expect(grpoClippedPolicyLoss(ratio: ratios, advantage: 1, epsilon: 0.2).asArray(Float.self) == [-0.5, -1.2])
        #expect(grpoClippedPolicyLoss(ratio: ratios, advantage: -1, epsilon: 0.2).asArray(Float.self) == [0.8, 1.5])
    }
}

@Test func grpoUsesFullActionProbabilityAndAuditsFrozenBehaviorBeforeUpdate() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, chosen, rejected, forced) = try rewardFixture()
        let episodes = [[chosen, forced], [rejected]]
        let current = try policy.recordedLogProbabilities(episodes: episodes)
        let prepared = try policy.prepare(scene: chosen.scene, space: chosen.space, history: PolicyMemory(policy: policy).read())
        let composition = try #require(prepared.domain.index(of: chosen.action))
        let rootLogProbability = prepared.rootLogProbabilities[composition].item(Float.self)
        #expect(rootLogProbability > current[0][0])

        let wrong = GRPORollout(steps: episodes[0], reward: 1, behaviorLogProbabilities: [Double(rootLogProbability), 0])
        let negative = GRPORollout(steps: episodes[1], reward: 0, behaviorLogProbabilities: current[1].map(Double.init))
        let options = GRPOOptions(differenceWeight: 0)
        let optimizer = SGD(learningRate: 1e-3)
        #expect(throws: ModelInputError.self) {
            try policy.trainGRPO(groups: [[negative, wrong]], optimizer: optimizer, options: options)
        }
        #expect(try policy.recordedLogProbabilities(episodes: episodes) == current)

        let positive = GRPORollout(steps: episodes[0], reward: 1, behaviorLogProbabilities: current[0].map(Double.init))
        let update = try policy.trainGRPO(groups: [[positive, negative]], optimizer: optimizer, options: options)
        #expect(update.didUpdate)
        #expect(update.policyDecisionCount == 2)
        #expect(update.tiedGroupCount == 0)
        #expect(update.maxBehaviorLogProbabilityError < 1e-6)
        #expect(abs(update.policyLoss) < 1e-6)
        #expect(update.clipFraction == 0)
        let updated = try policy.recordedLogProbabilities(episodes: episodes)
        #expect(updated[0][0] - updated[1][0] > current[0][0] - current[1][0])

        let reused = try policy.trainGRPO(
            groups: [[positive, negative]], optimizer: optimizer, options: options, verifyBehavior: false)
        #expect(reused.maxBehaviorLogProbabilityError > 0)
        #expect(reused.policyLoss < 0)
    }
}

@Test func grpoTiesSkipPolicyUpdatesAndVerifiedAuxiliaryTrajectoriesStillTrain() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, chosen, rejected, forced) = try rewardFixture()
        let episodes = [[chosen], [rejected]]
        let logs = try policy.recordedLogProbabilities(episodes: episodes)
        let tied = zip(episodes, logs).map { GRPORollout(steps: $0, reward: 0, behaviorLogProbabilities: $1.map(Double.init)) }
        let optimizer = Adam(learningRate: 1e-3)
        let tiedUpdate = try policy.trainGRPO(groups: [tied], optimizer: optimizer, options: GRPOOptions(differenceWeight: 0))
        #expect(!tiedUpdate.didUpdate)
        #expect(tiedUpdate.tiedGroupCount == 1)
        #expect(tiedUpdate.policyDecisionCount == 2)
        #expect(tiedUpdate.policyObjectiveDecisionCount == 0)
        #expect(tiedUpdate.policyLoss == 0)
        #expect(try policy.recordedLogProbabilities(episodes: episodes) == logs)

        #expect(Set(forced.targets.keys) == [EntityAddress(collection: "deck", index: 0)])
        let weight: Float = 0.5
        let auxiliary = try policy.trainGRPO(
            groups: [], auxiliaryEpisodes: [[forced]], optimizer: optimizer, options: GRPOOptions(differenceWeight: weight))
        #expect(auxiliary.didUpdate)
        #expect(auxiliary.policyDecisionCount == 0)
        #expect(auxiliary.differenceDecisionCount == 1)
        #expect(auxiliary.differenceOnlyDecisionCount == 1)
        #expect(auxiliary.differenceLoss > 0)
        #expect(abs(auxiliary.loss - weight * auxiliary.differenceLoss) < 1e-6)
    }
}

@Test func grpoKeepsChoiceFreeRolloutScoresInTheGroupNormalization() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, chosen, _, _) = try rewardFixture()
        let logs = try policy.recordedLogProbabilities(episodes: [[chosen]])[0].map(Double.init)
        let choiceFree = GRPORollout(steps: [], reward: 1, behaviorLogProbabilities: [])
        let choice = GRPORollout(steps: [chosen], reward: 0, behaviorLogProbabilities: logs)
        let metrics = try policy.trainGRPO(
            groups: [[choiceFree, choice]], optimizer: SGD(learningRate: 1e-3), options: GRPOOptions(differenceWeight: 0))
        #expect(metrics.didUpdate)
        #expect(metrics.policyDecisionCount == 1)
        #expect(abs(metrics.policyLoss - 1) < 1e-6)
    }
}

@Test func grpoUsesTheFrozenReferenceForSampledKL() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, chosen, rejected, _) = try rewardFixture()
        let episodes = [[chosen], [rejected]]
        let logs = try policy.recordedLogProbabilities(episodes: episodes)
        let offset = -0.3
        let tied = zip(episodes, logs).map { episode, behavior in
            let old = behavior.map(Double.init)
            return GRPORollout(
                steps: episode, reward: 1, behaviorLogProbabilities: old, referenceLogProbabilities: old.map { $0 + offset })
        }
        let weight: Float = 0.1
        let metrics = try policy.trainGRPO(
            groups: [tied], optimizer: SGD(learningRate: 1e-3), options: GRPOOptions(differenceWeight: 0, klWeight: weight))
        #expect(metrics.didUpdate)
        #expect(metrics.policyLoss == 0)
        #expect(abs(metrics.referenceKL - 0.04081822) < 1e-6)
        #expect(abs(metrics.loss - weight * metrics.referenceKL) < 1e-6)
    }
}

@Test func grpoGradientBlocksPreserveGlobalWeightsAndOneAdamUpdate() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, chosen, rejected, forced) = try rewardFixture()
        let held = try PolicyTrainingStep(scene: forced.scene, after: forced.scene, space: forced.space, action: .endTurn)
        let followup = try PolicyTrainingStep(
            scene: forced.scene, after: chosen.scene, space: chosen.space, action: .endTurn)
        let episodes = [[chosen, held, followup, chosen], [rejected], [chosen], [followup], [rejected]]
        let auxiliary = [[forced]]
        let logs = try policy.recordedLogProbabilities(episodes: episodes)
        let ratios: [[Double]] = [[1, 1, 1.10, 1.30], [1.40], [1.05], [1.30], [1.15]]
        let klOffsets = [-0.20, -0.40, -0.10, -0.30, -0.50]
        let rewards: [Double] = [1, 0, 0.5, 0.5, 0.5]
        let rollouts = episodes.indices.map { episode in
            GRPORollout(
                steps: episodes[episode], reward: rewards[episode],
                behaviorLogProbabilities: zip(logs[episode], ratios[episode]).map { Double($0) - Foundation.log($1) },
                referenceLogProbabilities: logs[episode].map { Double($0) + klOffsets[episode] })
        }
        let groups = [Array(rollouts.prefix(2)), Array(rollouts.suffix(3))]
        let full = try ScenePolicy(vocabulary: policy.checkpointVocabulary, configuration: policy.checkpointConfiguration)
        full.update(parameters: policy.parameters())
        let splitHistory = try ScenePolicy(
            vocabulary: policy.checkpointVocabulary, configuration: policy.checkpointConfiguration)
        splitHistory.update(parameters: policy.parameters())
        let expectedDifference = try full.loss(episodes: episodes + auxiliary).difference.item(Float.self)
        let kl = klOffsets.map { Foundation.expm1($0) - $0 }
        let expectedKL = ((kl[0] + kl[1]) / 2 + (kl[2] + kl[3] + kl[4]) / 3) / 2

        let blockedAdam = Adam(learningRate: 1e-3)
        let fullAdam = Adam(learningRate: 1e-3)
        let historyAdam = Adam(learningRate: 1e-3)
        let blocked = try policy.trainGRPO(
            groups: groups, auxiliaryEpisodes: auxiliary, optimizer: blockedAdam,
            options: GRPOOptions(differenceWeight: 0.5, klWeight: 0.1, decisionsPerGradientBlock: 1), verifyBehavior: false)
        let unsplit = try full.trainGRPO(
            groups: groups, auxiliaryEpisodes: auxiliary, optimizer: fullAdam,
            options: GRPOOptions(differenceWeight: 0.5, klWeight: 0.1, decisionsPerGradientBlock: 16), verifyBehavior: false)
        let prepared = try splitHistory.prepareGRPO(
            groups: groups, auxiliaryEpisodes: auxiliary,
            options: GRPOOptions(differenceWeight: 0.5, klWeight: 0.1, decisionsPerGradientBlock: 1))
        let profile = GRPOProfile()
        let adjoint = try splitHistory.trainGRPO(
            prepared: prepared, optimizer: historyAdam, verifyBehavior: false,
            historyGradients: .episodeAdjoint, profile: profile)
        #expect(profile.counts["history_adjoint_episodes"] == 1)
        #expect(blocked.didUpdate && unsplit.didUpdate && adjoint.didUpdate)
        #expect(blocked.tiedGroupCount == 1)
        #expect(blocked.policyDecisionCount == 7)
        #expect(blocked.differenceDecisionCount == 9)
        #expect(blocked.differenceOnlyDecisionCount == 2)
        #expect(abs(blocked.policyLoss - 0.075) < 1e-5)
        #expect(abs(blocked.referenceKL - Float(expectedKL)) < 1e-5)
        #expect(abs(blocked.differenceLoss - expectedDifference) < 1e-5)
        #expect(abs(blocked.clipFraction - 3.0 / 7) < 1e-5)
        #expect(abs(blocked.maxBehaviorLogProbabilityError - Float(Foundation.log(1.4))) < 1e-5)
        #expect(abs(blocked.loss - unsplit.loss) < 1e-5)
        #expect(abs(blocked.loss - adjoint.loss) < 1e-5)

        let fullSlots = Dictionary(uniqueKeysWithValues: fullAdam.state().flattened())
        let historySlots = Dictionary(uniqueKeysWithValues: historyAdam.state().flattened())
        let steps = blockedAdam.state().flattened().filter { $0.0.hasSuffix(".step") }
        #expect(!steps.isEmpty)
        for (name, value) in steps {
            #expect(value.item(Int.self) == 1)
            #expect(historySlots[name]?.item(Int.self) == 1)
        }
        let moments = blockedAdam.state().flattened().filter { $0.0.hasSuffix(".m") }
        #expect(moments.contains { $0.0.hasPrefix("history.") && max(abs($0.1)).item(Float.self) > 1e-6 })
        for (name, moment) in moments {
            let expected = try #require(fullSlots[name])
            let viaHistory = try #require(historySlots[name])
            #expect(max(abs(moment - expected)).item(Float.self) < 2e-6, "Adam moment for \(name)")
            #expect(max(abs(moment - viaHistory)).item(Float.self) < 2e-6, "History VJP moment for \(name)")
        }
    }
}

@Test func grpoDeviceBatchesPreserveIndependentHistoriesAndOneFP32AdamUpdate() throws {
    try Device.withDefaultDevice(.cpu) {
        let (single, chosen, rejected, forced) = try rewardFixture()
        let batched = try ScenePolicy(vocabulary: single.checkpointVocabulary, configuration: single.checkpointConfiguration)
        let fallback = try ScenePolicy(vocabulary: single.checkpointVocabulary, configuration: single.checkpointConfiguration)
        batched.update(parameters: single.parameters())
        fallback.update(parameters: single.parameters())
        let episodes = [[chosen, forced, rejected], [rejected, chosen], [chosen], [rejected]]
        let logs = try single.recordedLogProbabilities(episodes: episodes)
        let rewards: [Double] = [1, 0, 0.5, 0.5]
        let preparer = single.hostPreparer
        let prepared = try episodes.enumerated().map { index, steps in
            let behavior = logs[index].map(Double.init)
            let reference = behavior.map { $0 - Double(index + 1) / 10 }
            return try GRPOPreparedRollout(
                episode: preparer.prepareGRPOEpisode(steps: steps), reward: rewards[index],
                behaviorLogProbabilities: behavior, referenceLogProbabilities: reference)
        }
        let auxiliary = try preparer.prepareGRPOEpisode(steps: [forced], includePolicy: false)
        let options = GRPOOptions(klWeight: 0.1, decisionsPerGradientBlock: 1)
        let batch = try single.prepareGRPO(
            preparedGroups: [Array(prepared.prefix(2)), Array(prepared.suffix(2))],
            preparedAuxiliaryEpisodes: [auxiliary], options: options)
        let baselineOptimizer = Adam(learningRate: 1e-3)
        let expected = try single.trainGRPO(prepared: batch, optimizer: baselineOptimizer)
        let moments = Dictionary(uniqueKeysWithValues: baselineOptimizer.state().flattened())
        #expect(expected.policyDecisionCount == 6)
        #expect(expected.policyObjectiveDecisionCount == 6)
        #expect(expected.tiedGroupCount == 1)
        #expect(moments.contains { $0.key.hasPrefix("history.") && $0.key.hasSuffix(".m")
            && max(abs($0.value)).item(Float.self) > 1e-6 })

        for (policy, budget) in [(batched, GRPODeviceBatchBudget(maximumEpisodes: 2)),
                                 (fallback, GRPODeviceBatchBudget(maximumEpisodes: 2, maximumHistorySteps: 1))] {
            let optimizer = Adam(learningRate: 1e-3)
            let profile = GRPOProfile()
            let result = try policy.trainGRPO(
                prepared: batch, optimizer: optimizer, deviceBatchBudget: budget, profile: profile)
            #expect(result.didUpdate)
            #expect(result.policyDecisionCount == expected.policyDecisionCount)
            #expect(result.policyObjectiveDecisionCount == expected.policyObjectiveDecisionCount)
            #expect(result.differenceDecisionCount == expected.differenceDecisionCount)
            #expect(result.clipFraction == expected.clipFraction)
            #expect(abs(result.policyLoss - expected.policyLoss) < 1e-5)
            #expect(abs(result.differenceLoss - expected.differenceLoss) < 1e-5)
            #expect(abs(result.referenceKL - expected.referenceKL) < 1e-5)
            #expect(result.maxBehaviorLogProbabilityError < options.behaviorLogProbabilityTolerance)
            #expect((profile.counts["multi_episode_batches"] ?? 0) > 0)
            #expect(profile.counts["device_batch_budget_overflow_episodes", default: 0] == (budget.maximumHistorySteps == 1 ? 1 : 0))
            for (name, actual) in optimizer.state().flattened() {
                let expected = try #require(moments[name])
                if name.hasSuffix(".step") {
                    #expect(actual.item(Int.self) == 1)
                } else {
                    #expect(actual.dtype == .float32)
                    #expect(max(abs(actual - expected)).item(Float.self) < 2e-6, "Adam state for \(name)")
                }
            }
        }
    }
}

@Test(arguments: [HistoryArchitecture.transformer, .gru])
func grpoDeviceBatchAuditFailureLeavesModelAndAdamUntouched(_ architecture: HistoryArchitecture) throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, chosen, rejected, forced) = try rewardFixture(historyArchitecture: architecture)
        let episodes = [[chosen, rejected, chosen], [rejected, forced, rejected]]
        let logs = try policy.recordedLogProbabilities(episodes: episodes)
        let expected = Dictionary(uniqueKeysWithValues: policy.parameters().flattened().map { ($0, stopGradient($1)) })
        eval(Array(expected.values))
        var wrong = logs[1].map(Double.init)
        wrong[2] -= 0.5
        let group = [
            GRPORollout(steps: episodes[0], reward: 1, behaviorLogProbabilities: logs[0].map(Double.init)),
            GRPORollout(steps: episodes[1], reward: 0, behaviorLogProbabilities: wrong),
        ]
        let options = GRPOOptions(decisionsPerGradientBlock: 1)
        let prepared = try policy.prepareGRPO(groups: [group], options: options)
        let optimizer = Adam(learningRate: 1e-3)
        let profile = GRPOProfile()
        #expect(throws: ModelInputError.self) {
            try policy.trainGRPO(
                prepared: prepared, optimizer: optimizer, deviceBatchBudget: GRPODeviceBatchBudget(), profile: profile)
        }
        #expect(profile.counts["multi_episode_batches"] == 3)
        #expect(profile.seconds["forward_backward_and_accumulation"] != nil)
        #expect(profile.seconds["optimizer"] == nil)
        #expect(optimizer.state().flattened().isEmpty)
        for (name, value) in policy.parameters().flattened() {
            let original = try #require(expected[name])
            #expect(arrayEqual(value, original).item(Bool.self), "Parameters for \(name)")
        }
    }
}

@Test func grpoRecurrentBatchesPreserveFullHistoryAndAccumulateOneUpdate() throws {
    try Device.withDefaultDevice(.cpu) {
        let (reference, chosen, rejected, forced) = try rewardFixture(historyArchitecture: .gru)
        let episodes = [[chosen, forced, rejected, chosen], [rejected, chosen, forced]]
        let behavior = try reference.recordedLogProbabilities(episodes: episodes)
        let rollouts = episodes.enumerated().map { index, steps in
            GRPORollout(steps: steps, reward: Double(index), behaviorLogProbabilities: behavior[index].map(Double.init))
        }
        let options = GRPOOptions(decisionsPerGradientBlock: 2)
        let prepared = try reference.prepareGRPO(groups: [rollouts], options: options)
        let initial = reference.parameters().mapValues { stopGradient($0) }
        eval(initial.flattenedValues())
        let expectedOptimizer = Adam(learningRate: 1e-3)
        let expected = try reference.trainGRPO(
            prepared: prepared, optimizer: expectedOptimizer, historyGradients: .blockRecompute)
        let expectedState = Dictionary(uniqueKeysWithValues: expectedOptimizer.state().flattened())
        #expect(expectedState.contains { $0.key.hasPrefix("history.") && $0.key.hasSuffix(".m")
            && max(abs($0.value)).item(Float.self) > 1e-6 })

        let batched = GRPODeviceBatchBudget(maximumEpisodes: 2)
        let constrained = GRPODeviceBatchBudget(maximumEpisodes: 2, maximumSceneTokens: 1, maximumHistorySteps: 1)
        for budget in [batched, constrained] {
            let model = try ScenePolicy(vocabulary: reference.checkpointVocabulary, configuration: reference.checkpointConfiguration)
            model.update(parameters: initial)
            let optimizer = Adam(learningRate: 1e-3)
            let profile = GRPOProfile()
            let measured = try model.trainGRPO(
                prepared: prepared, optimizer: optimizer, deviceBatchBudget: budget, profile: profile)
            #expect(measured.didUpdate)
            #expect(measured.policyDecisionCount == expected.policyDecisionCount)
            #expect(measured.differenceDecisionCount == expected.differenceDecisionCount)
            #expect(measured.maxBehaviorLogProbabilityError < options.behaviorLogProbabilityTolerance)
            #expect(abs(measured.loss - expected.loss) < 1e-5)
            #expect(profile.counts["history_steps"] == 10)
            #expect(profile.seconds["optimizer"] != nil)
            #expect(profile.sceneBatches.isEmpty)
            if budget.maximumHistorySteps == 1 {
                #expect(profile.counts["history_batches"] == 2)
                #expect(profile.counts["history_backward_batches"] == 2)
                #expect(profile.counts["device_batch_budget_overflow_episodes"] == 2)
                #expect(profile.counts["scene_budget_overflow_decisions"] == 7)
                #expect(profile.counts["gradient_blocks"] == 7)
            } else {
                #expect(profile.counts["history_batches"] == 1)
                #expect(profile.counts["history_backward_batches"] == 1)
                #expect(profile.counts["multi_episode_batches"] == 2)
                #expect(profile.counts["device_batch_history_padded_cells"] == 6)
            }

            for (key, tensor) in optimizer.state().flattened() {
                let referenceTensor = try #require(expectedState[key])
                if key.hasSuffix(".step") {
                    #expect(tensor.item(Int.self) == 1)
                } else {
                    #expect(tensor.dtype == .float32)
                    #expect(max(abs(tensor - referenceTensor)).item(Float.self) < 2e-6, "Adam state for \(key)")
                }
            }
        }
    }
}

private func rewardFixture(
    historyArchitecture: HistoryArchitecture = .transformer
) throws -> (ScenePolicy, PolicyTrainingStep, PolicyTrainingStep, PolicyTrainingStep) {
    func scene(hp: Int) throws -> SceneRecords {
        try SceneRecords(observation: .object([
            "player": .object([
                "hp": known(.number(Double(hp))),
                "max_hp": known(.number(40)),
                "deck": known(.object(["groups": .array([.object([
                    "description": .object(["definition": known(.string("CARD.TEST-a"))]),
                    "count": .number(1),
                ])])])),
                "combat": known(.object([
                    "hand": known(.array(["a", "b"].map { key in
                        .object(["key": .string(key), "zone": .string("hand"),
                                 "description": .object(["definition": known(.string("CARD.TEST-\(key)"))])])
                    })),
                ])),
            ]),
            "scene": .object(["type": .string("card_select")]),
        ]))
    }
    let before = try scene(hp: 30)
    let middle = try scene(hp: 29)
    let after = try scene(hp: 25)
    let choices = try ActionSpace(
        roots: [.finite(.endTurn), .composition(.pendingCards)],
        selections: [.pendingCards: CardSelection(
            candidates: ["a", "b"], minimum: 0, maximum: 2, ordered: false, cancelable: true)])
    let chosen = try PolicyTrainingStep(
        scene: before, after: middle, space: choices, action: .choose(selected: ["a", "b"], cards: nil))
    let rejected = try PolicyTrainingStep(scene: before, after: after, space: choices, action: .endTurn)
    let forced = try PolicyTrainingStep(
        scene: middle, after: after, space: ActionSpace(roots: [.finite(.endTurn)]), action: .endTurn)
    let configuration = try SceneModelConfiguration(
        width: 12, heads: 3, historySlots: 2, historyLayers: 1, sceneLayers: 1, decoderLayers: 1,
        historyArchitecture: historyArchitecture)
    let model = try ScenePolicy(vocabulary: EntityVocabulary(tokens: [chosen, rejected, forced].flatMap(\.vocabularyTokens)),
                                configuration: configuration)
    return (model, chosen, rejected, forced)
}
