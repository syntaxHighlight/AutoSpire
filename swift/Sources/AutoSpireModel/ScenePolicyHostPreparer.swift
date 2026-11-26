import AutoSpireBridge

struct PreparedPolicyRoots: Sendable {
    let domain: PolicyActionDomain
    let features: PreparedEntityTokens
    let scenePositions: [Int?]
    let slots: [Int32]

    var estimatedPackedBytes: Int {
        features.estimatedPackedBytes + scenePositions.count * MemoryLayout<Int?>.stride
            + slots.count * MemoryLayout<Int32>.stride
    }
}

/// The current public scene and legal root inputs, ready to bind to a history readout.
public struct PreparedPolicyHostActionInput: Sendable {
    let scene: SceneRecords
    let space: ActionSpace
    let sceneRecords: PreparedEntityTokens
    let roots: PreparedPolicyRoots

    var sceneRelations: [SceneRelation] { scene.attentionRelations }

    var estimatedPackedBytes: Int {
        sceneRecords.estimatedPackedBytes + roots.estimatedPackedBytes
            + sceneRelations.count * MemoryLayout<SceneRelation>.stride
    }
}

public struct PreparedPolicyTrainingStep: Sendable {
    let step: PolicyTrainingStep
    let scene: PreparedEntityTokens
    let roots: PreparedPolicyRoots?
    let difference: PreparedPolicyDifference?

    var sceneRelations: [SceneRelation] { step.scene.attentionRelations }
}

struct PreparedPolicyDifference: Sendable {
    let action: PreparedEntityTokens
    let relations: [ActionSceneRelation]
    let positions: [Int32]
    let targets: PreparedEntityTokens
}

/// Packs observations, legal roots, settled history and difference supervision without model weights.
public struct ScenePolicyHostPreparer: Sendable {
    static let actionReadoutSlots = 3

    private let entities: EntityTokenPreparation
    let historySlots: Int

    var vocabulary: EntityVocabulary { entities.vocabulary }
    var vocabularyID: String { entities.vocabularyID }
    var actionSlotCount: Int { Self.actionReadoutSlots }

    public init(vocabulary: EntityVocabulary, configuration: SceneModelConfiguration) throws {
        try self.init(entities: EntityTokenPreparation(vocabulary: vocabulary), historySlots: configuration.historySlots)
    }

    init(entities: EntityTokenPreparation, historySlots: Int) {
        self.entities = entities
        self.historySlots = historySlots
    }

    public func prepareHistoryStep(_ tokens: [ModelToken]) throws -> PreparedEntityTokens {
        try entities.prepare(tokens)
    }

    public func prepareActionInput(scene: SceneRecords, space: ActionSpace) throws -> PreparedPolicyHostActionInput {
        _ = try scenePairCount(historySlots + scene.entities.count + actionSlotCount)
        return try prepareActionInputForHistoryReadout(scene: scene, space: space)
    }

    // The direct model entry point validates the length of its supplied readout.
    func prepareActionInputForHistoryReadout(
        scene: SceneRecords, space: ActionSpace
    ) throws -> PreparedPolicyHostActionInput {
        try PreparedPolicyHostActionInput(scene: scene, space: space, sceneRecords: prepareScene(scene),
                                          roots: prepareRoots(scene: scene, space: space))
    }

    public func prepareTrainingStep(
        _ step: PolicyTrainingStep, includePolicy: Bool = true, includeDifference: Bool = true
    ) throws -> PreparedPolicyTrainingStep {
        try prepareTrainingStep(step, includePolicy: includePolicy, includeDifference: includeDifference, reusing: nil)
    }

    func prepareTrainingStep(
        _ step: PolicyTrainingStep, includePolicy: Bool, includeDifference: Bool,
        reusing online: PreparedPolicyHostActionInput?
    ) throws -> PreparedPolicyTrainingStep {
        let roots = try includePolicy ? online?.roots ?? prepareRoots(scene: step.scene, space: step.space) : nil
        var difference: PreparedPolicyDifference?
        if includeDifference && !step.targets.isEmpty {
            let (positions, targets) = try prepareDifferenceTargets(scene: step.scene, targets: step.targets)
            difference = try PreparedPolicyDifference(action: entities.prepare(step.actionTokens.map(\.token)),
                relations: ActionRecords.attentionRelations(step.actionTokens), positions: positions, targets: targets)
        }
        return try PreparedPolicyTrainingStep(step: step, scene: online?.sceneRecords ?? prepareScene(step.scene),
                                             roots: roots, difference: difference)
    }

    func prepareScene(_ scene: SceneRecords) throws -> PreparedEntityTokens {
        try entities.prepare(scene.entities.map { scene.feature($0) })
    }

    func prepareDifferenceTargets(
        scene: SceneRecords, targets: [EntityAddress: ModelToken]
    ) throws -> ([Int32], PreparedEntityTokens) {
        var positions: [Int32] = []
        var records: [ModelToken] = []
        for (position, entity) in scene.entities.enumerated() {
            if let target = targets[entity.address] {
                positions.append(Int32(position))
                records.append(target)
            }
        }
        guard positions.count == targets.count else {
            throw ModelInputError.invalidObservation("Difference supervision references a position missing from the before scene")
        }
        return try (positions, entities.prepare(records))
    }

    private func prepareRoots(scene: SceneRecords, space: ActionSpace) throws -> PreparedPolicyRoots {
        let domain = try PolicyActionDomain(space: space)
        guard !domain.roots.isEmpty else {
            throw ModelInputError.invalidAction("Expected a nonempty legal action domain")
        }
        var features: [ModelActionToken] = []
        var slotIndices: [Int32] = []
        for root in domain.roots {
            let prefix = root.prefix
            guard (1...actionSlotCount).contains(prefix.count) else {
                throw ModelInputError.invalidAction("Policy root exceeds its fixed readout slots")
            }
            let start = features.count + 1
            slotIndices += (start ..< start + prefix.count).map(Int32.init)
            slotIndices += Array(repeating: 0, count: actionSlotCount - prefix.count)
            features += try prefix.map { try ActionRecords.feature($0, scene: scene) }
        }
        return try PreparedPolicyRoots(domain: domain, features: entities.prepare(features.map(\.token)),
                                       scenePositions: features.map(\.scenePosition), slots: slotIndices)
    }
}
