import AutoSpireBridge
import AutoSpireCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@testable import AutoSpireModel

private func observation(hp: Int, block: Int) -> JSONValue {
    .object([
        "player": .object([
            "hp": known(.number(Double(hp))),
            "max_hp": known(.number(40)),
            "block": known(.number(Double(block))),
            "combat": known(.object([
                "hand": known(.array(["a", "b"].enumerated().map { i, key in
                    .object(["key": .string(key), "zone": .string("hand"),
                        "description": .object(["definition": known(.string("CARD.TEST-\(i)"))])])
                })),
            ])),
        ]),
        "scene": .object(["type": .string("card_select")]),
        "card_refs": .array([]),
    ])
}

private func tinyPolicy() throws -> (ScenePolicy, PolicyTrainingStep, PolicyTrainingStep) {
    let space = try ActionSpace(
        roots: [.finite(.endTurn), .composition(.pendingCards)],
        selections: [.pendingCards: CardSelection(
            candidates: ["a", "b"], minimum: 0, maximum: 2, ordered: false, cancelable: true)])
    let first = try SceneRecords(observation: observation(hp: 30, block: 2))
    let second = try SceneRecords(observation: observation(hp: 25, block: 10))
    let third = try SceneRecords(observation: observation(hp: 25, block: 10))
    let selected = CompleteAction.choose(selected: ["a"], cards: nil)
    let steps = [
        try PolicyTrainingStep(scene: first, after: second, space: space, action: selected),
        try PolicyTrainingStep(scene: second, after: third, space: space, action: .endTurn),
    ]
    let model = try ScenePolicy(
        vocabulary: EntityVocabulary(tokens: steps.flatMap(\.vocabularyTokens)),
        width: 12, heads: 3, historySlots: 2, historyLayers: 1, sceneLayers: 1, decoderLayers: 1)
    return (model, steps[0], steps[1])
}

@Test func typedFieldValuesRemainBoundToTheirField() throws {
    try Device.withDefaultDevice(.cpu) {
        let first = ModelToken(EntityRecord(kind: "creature", fields: ["hp": .number(12), "block": .number(30)]))
        let second = ModelToken(EntityRecord(kind: "creature", fields: ["hp": .number(30), "block": .number(12)]))
        let encoder = try EntityTokenEncoder(vocabulary: EntityVocabulary(tokens: [first, second]), width: 8)
        let vectors = try encoder([first, second])
        #expect(sum(abs(vectors[0] - vectors[1])).item(Float.self) > 1e-6)
    }
}

@Test func canonicalInlineMapAndDeckRetainActionReferences() throws {
    let position: JSONValue = .object(["row": .number(1), "col": .number(2)])
    let deck: JSONValue = .object([
        "groups": .array([.object(["count": .number(2), "description": .string("Bash")])]),
    ])
    let layout: JSONValue = .object([
        "act": .number(1), "nodes": .array([.object(["position": position])]),
    ])
    let scene = try SceneRecords(observation: .object([
        "player": .object(["deck": known(.object(["kind": .string("inline"), "value": deck]))]),
        "scene": .object([
            "type": .string("map"), "map": known(.object([
                "layout": .object(["kind": .string("inline"), "value": layout]),
                "visited": known(.array([position])),
            ])),
        ]),
        "card_refs": .array([.object(["key": .string("deck-object"), "zone": .string("deck"), "group": .number(0)])]),
    ]))
    #expect(try scene.entity(referencedBy: "deck-object").record.fields["description"] == .string("Bash"))
    #expect(scene.mapLayout == layout)
    #expect(try ActionRecords.feature(.mapPosition(row: 1, col: 2), scene: scene).scenePosition != nil)
}

@Test func rootAndSuffixAreOneNormalizedDistribution() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, step, _) = try tinyPolicy()
        let readout = try PolicyMemory(policy: policy).read()
        let decision = try policy.prepare(scene: step.scene, space: step.space, history: readout)
        let domain: [CompleteAction] = [
            .endTurn, .cancel, .choose(selected: [], cards: nil), .choose(selected: ["a"], cards: nil),
            .choose(selected: ["b"], cards: nil), .choose(selected: ["a", "b"], cards: nil),
        ]
        let probabilities = try domain.map { action in
            Foundation.exp(Double(try policy.logProbability(of: action, in: decision).item(Float.self)))
        }
        #expect(abs(probabilities.reduce(0, +) - 1) < 1e-5)
        let result = try policy.sample(decision) { 0.999 }
        #expect(domain.contains(result.action))
        #expect(abs(result.logProbability - Double(
            try policy.logProbability(of: result.action, in: decision).item(Float.self))) < 1e-6)
    }
}

@Test func preparedTrainingBatchesKeepPolicyAndDifferenceRowsSeparate() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, composed, _) = try tinyPolicy()
        let otherSpace = try ActionSpace(roots: [.finite(.endTurn), .finite(.openChest), .finite(.leave(.room))])
        func sceneWithDeck(hp: Int) throws -> SceneRecords {
            var raw = try #require(observation(hp: hp, block: 4).objectValue)
            var player = try #require(raw["player"]?.objectValue)
            player["deck"] = known(.object(["groups": .array([.object([
                "description": .object(["definition": known(.string("CARD.TEST-0"))]),
                "count": .number(1),
            ])])]))
            raw["player"] = .object(player)
            return try SceneRecords(observation: .object(raw))
        }
        let other = try PolicyTrainingStep(
            scene: sceneWithDeck(hp: 23), after: sceneWithDeck(hp: 22),
            space: otherSpace, action: .endTurn)
        let steps = [composed, other]
        let history = try PolicyMemory(policy: policy).read()
        let prepared = try steps.map { try policy.prepareTrainingStep($0) }
        var phases: [String] = []
        let batch = try policy.trainingOutputs(
            for: prepared, history: [history, history], includePolicy: [true, true], includeDifference: true,
            profile: { phase, _ in phases.append(phase) })
        #expect(phases == ["entity_encoding", "scene_backbone", "action_heads", "difference_heads"])
        #expect(steps.contains { !$0.targets.isEmpty })
        for (index, step) in steps.enumerated() {
            let decision = try policy.prepare(scene: step.scene, space: step.space, history: history)
            let expected = try policy.logProbability(of: step.action, in: decision).item(Float.self)
            let actual = try #require(batch.policy[index]).item(Float.self)
            #expect(abs(actual - expected) < 1e-5)
            if step.targets.isEmpty {
                #expect(batch.difference[index] == nil)
                continue
            }
            let target = try policy.differenceLoss(
                scene: step.scene, history: history, action: step.actionTokens, targets: step.targets).item(Float.self)
            let loss = try #require(batch.difference[index]).item(Float.self)
            #expect(abs(loss - target) < 1e-5)
        }
    }
}

@Test(arguments: [PolicyPrecision.float32, .bfloat16])
func onlineBatchPreservesOrderRandomStreamsAndRowFailure(_ precision: PolicyPrecision) async throws {
    try await Device.withDefaultDevice(precision == .bfloat16 ? .gpu : .cpu) {
        let (_, first, _) = try tinyPolicy()
        let configuration = try SceneModelConfiguration(
            width: 64, heads: 1, historySlots: 2, historyLayers: 1, sceneLayers: 1, decoderLayers: 1,
            precision: precision)
        let policy = try configuration.makePolicy(vocabulary: EntityVocabulary(tokens: first.vocabularyTokens), seed: 1234)
        let online = OnlineScenePolicy(model: policy)
        let invalid = try ActionSpace(roots: [.finite(.use(source: "absent", target: nil))])
        let optional = try ActionSpace(
            roots: [.composition(.pendingCards)],
            selections: [.pendingCards: CardSelection(
                candidates: ["a", "b"], minimum: 0, maximum: 2, ordered: false, cancelable: true)])
        let ordered = try ActionSpace(
            roots: [.composition(.pendingCards)],
            selections: [.pendingCards: CardSelection(
                candidates: ["a", "b"], minimum: 2, maximum: 2, ordered: true)])
        let invalidSuffix = try ActionSpace(
            roots: [.composition(.pendingCards)],
            selections: [.pendingCards: CardSelection(
                candidates: ["a", "absent-suffix"], minimum: 2, maximum: 2, ordered: true)])
        func request(_ id: String, seed: UInt64, space: ActionSpace) throws -> OnlinePolicyRequest {
            let snapshot = DecisionSnapshot(
                ref: DecisionRef(runID: id, revision: 0), nativeRevision: "native-\(id)",
                catalogID: "catalog", publicationID: "publication", observation: observation(hp: 25, block: 4),
                actions: space, cardRefScope: "combat_decision_v1")
            let input = try #require(try PolicyHistory(initial: snapshot).policyInput())
            return OnlinePolicyRequest(input: input, randomSeed: seed)
        }
        let left = try request("left", seed: 11, space: optional)
        let fault = try request("fault", seed: 22, space: invalid)
        let right = try request("right", seed: 33, space: ordered)
        let suffixFault = try request("fault-suffix", seed: 44, space: invalidSuffix)
        let results = try await online.chooseBatch([left, fault, right, suffixFault])
        #expect(results.count == 4)
        let leftSelected = try results[0].get()
        let rightSelected = try results[2].get()
        #expect(throws: ModelInputError.unresolvedReference("absent")) { try results[1].get() }
        #expect(throws: ModelInputError.unresolvedReference("absent-suffix")) { try results[3].get() }
        let reversed = try await online.chooseBatch([right, left])
        #expect(try reversed[0].get().action == rightSelected.action)
        #expect(try reversed[1].get().action == leftSelected.action)
        let tolerance = precision == .bfloat16 ? 0.005 : 0.000001
        for (row, selected) in [(left, leftSelected), (right, rightSelected)] {
            let singleton = try await online.choose(row)
            #expect(singleton.action == selected.action)
            #expect(abs(singleton.logProbability - selected.logProbability) < tolerance)
            let actualLogProbability = try await online.logProbability(of: selected.action, in: row.input)
            #expect(abs(Double(actualLogProbability) - selected.logProbability) < tolerance)
        }
    }
}

@Test func actionLayoutRejectsOverflowBeforePackingOtherRequests() throws {
    try Device.withDefaultDevice(.cpu) {
        let transformer = SceneTransformer(width: 8, heads: 1, layers: 1)
        let history = MLXArray.zeros([2, 8])
        try transformer.validateActionLayout(sceneCount: 46_335, history: history)
        #expect(throws: PackedSceneAttentionError.invalidLengths) {
            try transformer.validateActionLayout(sceneCount: 46_336, history: history)
        }
    }
}

@Test func packedBF16PolicyAgreesWithSingleDecisionSampling() throws {
    try Device.withDefaultDevice(.gpu) {
        let (_, first, second) = try tinyPolicy()
        let steps = [first, second, second]
        let configuration = try SceneModelConfiguration(
            width: 64, heads: 1, historySlots: 2, historyLayers: 1, sceneLayers: 2, decoderLayers: 1,
            precision: .bfloat16)
        let vocabulary = try EntityVocabulary(tokens: steps.flatMap(\.vocabularyTokens))
        let policy = try configuration.makePolicy(vocabulary: vocabulary, seed: 1234)
        let memory = PolicyMemory(policy: policy)
        var behavior: [Float] = []
        for step in steps {
            let decision = try policy.prepare(scene: step.scene, space: step.space, history: memory.read())
            behavior.append(try policy.logProbability(of: step.action, in: decision).item(Float.self))
            try memory.record(step)
        }
        let history = try policy.historyReadouts([[first, second]])[0]
        let outputs = try policy.trainingOutputs(
            for: steps, history: steps.indices.map { history[$0] },
            includePolicy: steps.map { _ in true }, includeDifference: false)
        for (expected, output) in zip(behavior, outputs.policy) {
            let logProbability = try #require(output)
            #expect(logProbability.dtype == .float32)
            #expect(abs(logProbability.item(Float.self) - expected) < 1e-4)
        }
        #expect(policy.parameters().flattened().allSatisfy { $0.1.dtype == .float32 })
        let rollouts = [
            GRPORollout(steps: steps, reward: 1, behaviorLogProbabilities: behavior.map(Double.init)),
            GRPORollout(steps: [first], reward: 0, behaviorLogProbabilities: [Double(behavior[0])]),
        ]
        let prepared = try policy.prepareGRPO(
            groups: [rollouts],
            options: GRPOOptions(differenceWeight: 0, behaviorLogProbabilityTolerance: 0.005,
                                 decisionsPerGradientBlock: 1))
        let baseline = Adam(learningRate: 3e-4)
        let metrics = try policy.trainGRPO(prepared: prepared, optimizer: baseline)
        #expect(metrics.didUpdate)
        #expect(metrics.maxBehaviorLogProbabilityError < 1e-4)

        let regrouped = try configuration.makePolicy(vocabulary: vocabulary, seed: 1234)
        let alternative = Adam(learningRate: 3e-4)
        let profile = GRPOProfile()
        let staged = try regrouped.trainGRPO(
            prepared: prepared, optimizer: alternative, pooling: .bucketed,
            historyGradients: .episodeAdjoint, profile: profile)
        #expect(profile.counts["history_adjoint_episodes"] == 1)
        #expect(staged.didUpdate)
        #expect(staged.maxBehaviorLogProbabilityError < 0.005)
        #expect(abs(staged.loss - metrics.loss) < 5e-4)
        let slots = Dictionary(uniqueKeysWithValues: alternative.state().flattened())
        for (name, value) in baseline.state().flattened() {
            let other = try #require(slots[name])
            if name.hasSuffix(".step") {
                #expect(value.item(Int.self) == 1 && other.item(Int.self) == 1)
            } else if name.hasSuffix(".m") {
                #expect(max(abs(value - other)).item(Float.self) < 2e-4, "BF16 Adam moment for \(name)")
            }
        }
    }
}

@Test func singleSelectionSamplesCompleteActionsDirectly() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, step, _) = try tinyPolicy()
        let space = try ActionSpace(
            roots: [.finite(.endTurn), .composition(.pendingCards)],
            selections: [.pendingCards: CardSelection(
                candidates: ["a", "b"], minimum: 0, maximum: 1, ordered: false, cancelable: true)])
        let decision = try policy.prepare(scene: step.scene, space: space, history: PolicyMemory(policy: policy).read())
        let domain: [CompleteAction] = [
            .endTurn, .cancel, .choose(selected: [], cards: nil), .choose(selected: ["a"], cards: nil),
            .choose(selected: ["b"], cards: nil),
        ]
        let logProbabilities = decision.rootLogProbabilities.asArray(Float.self)
        #expect(logProbabilities.count == domain.count)
        var mass = 0.0
        var sampled = Set<CompleteAction>()
        for logProbability in logProbabilities {
            let next = Foundation.exp(Double(logProbability))
            var draws = 0
            let result = try policy.sample(decision) {
                draws += 1
                return mass + next / 2
            }
            #expect(draws == 1)
            #expect(sampled.insert(result.action).inserted)
            #expect(abs(result.logProbability - Double(
                try policy.logProbability(of: result.action, in: decision).item(Float.self))) < 1e-6)
            mass += next
        }
        #expect(sampled == Set(domain))
        #expect(abs(mass - 1) < 1e-5)
    }
}

@Test func rootQueriesScoreSourceAndTargetJointly() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, _, _) = try tinyPolicy()
        let width = 12
        let inputWidth = 6 * width
        var hiddenWeights = Array(repeating: Float(0), count: width * inputWidth)
        let sourceFeature = 3 * width
        let targetFeature = 5 * width
        hiddenWeights[sourceFeature] = 1
        hiddenWeights[targetFeature] = -1
        hiddenWeights[inputWidth + sourceFeature] = -1
        hiddenWeights[inputWidth + targetFeature] = 1
        policy.update(parameters: .unflattened([
            "rootCandidate.weight": MLXArray(hiddenWeights, [width, inputWidth]),
            "rootCandidate.bias": .zeros([width]),
            "rootEnergy.weight": MLXArray([-1, -1] + Array(repeating: Float(0), count: width - 2), [1, width]),
            "rootEnergy.bias": .zeros([1]),
        ]))
        let pairs: [(Float, Float)] = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        var values = Array(repeating: Float(0), count: pairs.count * 3 * width)
        for (index, (source, target)) in pairs.enumerated() {
            values[(3 * index + 1) * width] = source
            values[(3 * index + 2) * width] = target
        }
        let candidates = MLXArray(values, [pairs.count, 3, width])
        let logits = policy.rootScores(candidates: candidates, queries: .ones([3, width])).asArray(Float.self)
        #expect(logits[0] > logits[1])
        #expect(logits[3] > logits[2])
        let queries = stacked([MLXArray.ones([width]), .ones([width]), -MLXArray.ones([width])])
        let flipped = policy.rootScores(candidates: candidates, queries: queries).asArray(Float.self)
        #expect(flipped[1] > flipped[0])
        #expect(flipped[2] > flipped[3])
    }
}

@Test func trainOneStepAndReadHistoryIncrementally() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, first, second) = try tinyPolicy()
        let memory = PolicyMemory(policy: policy)
        #expect(sum(abs(try memory.read())).item(Float.self) == 0)
        try memory.record(first)
        let online = try memory.read()
        let packed = try policy.history.readAll(stacked([
            try policy.historyStep(first.historyTokens),
            try policy.historyStep(second.historyTokens),
        ]))
        #expect(max(abs(packed[1] - online)).item(Float.self) < 1e-5)
        let loss = try policy.train(episodes: [[first, second]], optimizer: Adam(learningRate: 1e-3), differenceWeight: 0.5)
        #expect(loss.isFinite)
        #expect(loss > 0)
    }
}

@Test func collectionHistorySharesEntityAndPowerFieldAddresses() throws {
    func battle(hp: Int, power: Int) throws -> SceneRecords {
        let effect: JSONValue = .object(["key": .string("effect"), "amount": known(.number(Double(power)))])
        let enemy: JSONValue = .object([
            "key": .string("enemy"), "hp": known(.number(Double(hp))), "powers": known(.array([effect])),
        ])
        return try SceneRecords(observation: .object([
            "player": .object([:]), "scene": .object([
                "type": .string("combat"), "battle": known(.object(["enemies": known(.array([enemy]))])),
            ]),
        ]))
    }
    let origin = try battle(hp: 12, power: 3)
    let destination = try battle(hp: 8, power: 2)
    let space = try ActionSpace(roots: [.finite(.endTurn)])
    let step = try PolicyTrainingStep(scene: origin, after: destination, space: space, action: .endTurn)
    let history = step.historyTokens.flatMap { features(in: $0) }
    let entityFields = [
        FieldAddress(kind: "enemy", path: ["hp"]), FieldAddress(kind: "power", path: ["amount"]),
    ]
    let current = origin.entities.flatMap { features(in: origin.feature($0)) }
    for field in entityFields {
        let currentFeature = try #require(current.first { $0.field == field })
        let oldFeature = try #require(history.first { $0.field == field && $0.role == "before" })
        let newFeature = try #require(history.first { $0.field == field && $0.role == "after" })
        #expect(currentFeature.number == oldFeature.number)
        #expect(newFeature.number != oldFeature.number)
    }
    #expect(step.historyTokens.contains { $0.components.first?.record.kind == "difference.replace_collection" })
    let afterEffect = try #require(step.historyTokens.first {
        $0.components.contains { $0.record.kind == "power" && $0.role == "after" }
    })
    #expect(afterEffect.components.first { $0.role == "owner" }?.record.fields["hp"] == known(.number(8)))
}

@Test func differenceTargetsMatchEncodedEntitiesAndSpecialSymbolsAtOriginPositions() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, step, _) = try tinyPolicy()
        let readout = try PolicyMemory(policy: policy).read()
        let scene = step.scene
        let outputs = try policy.predictDifference(scene: scene, history: readout, action: step.actionTokens)
        let playerIndex = try #require(scene.entities.firstIndex { $0.address.collection == "player" })
        let player = scene.entities[playerIndex]
        var changed = player.record.fields
        changed["hp"] = known(.number(14))
        let labels = [
            ModelToken(player.record),
            ModelToken(EntityRecord(kind: player.record.kind, fields: changed)),
            differenceSymbolToken(.delete),
            differenceSymbolToken(.idle),
        ]
        for label in labels {
            let actual = try policy.differenceLoss(
                scene: scene, history: readout, action: step.actionTokens, targets: [player.address: label])
            let expected = mean(square(outputs[playerIndex] - (try policy.encoder([label]))[0]))
            #expect(abs(actual.item(Float.self) - expected.item(Float.self)) < 1e-6)
        }
        #expect(try policy.differenceLoss(
            scene: scene, history: readout, action: step.actionTokens, targets: [:]).item(Float.self) == 0)
    }
}

@Test func differenceForwardFollowsTheSelectedIdenticalEnemy() throws {
    try Device.withDefaultDevice(.cpu) {
        let (policy, _, _) = try tinyPolicy()
        let enemies = ["left", "right"].map { key in
            JSONValue.object(["key": .string(key), "hp": known(.number(12))])
        }
        let observation = JSONValue.object([
            "player": .object(["combat": known(.object([
                "hand": known(.array([.object(["key": .string("source")])])),
            ]))]),
            "scene": .object([
                "type": .string("combat"), "battle": known(.object(["enemies": known(.array(enemies))])),
            ]),
        ])
        let scene = try SceneRecords(observation: observation)
        let left = CompleteAction.use(source: "source", target: "left")
        let right = CompleteAction.use(source: "source", target: "right")
        let space = try ActionSpace(roots: [.finite(left), .finite(right)])
        let leftStep = try PolicyTrainingStep(scene: scene, after: scene, space: space, action: left)
        let rightStep = try PolicyTrainingStep(scene: scene, after: scene, space: space, action: right)
        let leftIndex = try #require(scene.position(of: scene.entity(referencedBy: "left").address))
        let rightIndex = try #require(scene.position(of: scene.entity(referencedBy: "right").address))
        policy.update(parameters: .unflattened([
            "backbone.relation_weights": MLXArray.ones([sceneAttentionRelationCount, 3]) * 6,
        ]))
        let history = try PolicyMemory(policy: policy).read()
        let leftOutput = try policy.predictDifference(scene: scene, history: history, action: leftStep.actionTokens)
        let rightOutput = try policy.predictDifference(scene: scene, history: history, action: rightStep.actionTokens)
        #expect(sum(abs(leftOutput[leftIndex] - leftOutput[rightIndex])).item(Float.self) > 1e-5)
        #expect(max(abs(leftOutput[leftIndex] - rightOutput[rightIndex])).item(Float.self) < 1e-5)
        #expect(max(abs(leftOutput[rightIndex] - rightOutput[leftIndex])).item(Float.self) < 1e-5)
    }
}
