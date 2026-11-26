import AutoSpireBridge
import AutoSpireCore
import MLX
import MLXNN
import MLXOptimizers

func differenceSymbolToken(_ symbol: DifferenceSymbol) -> ModelToken {
    ModelToken(EntityRecord(kind: "difference_symbol", fields: ["symbol": .string(symbol.rawValue)]))
}

public struct PolicyTrainingStep: Sendable {
    public let scene: SceneRecords
    public let space: ActionSpace
    public let action: CompleteAction
    public let actionTokens: [ModelActionToken]
    public let historyTokens: [ModelToken]
    public let targets: [EntityAddress: ModelToken]

    public init(
        scene: SceneRecords, after: SceneRecords, space: ActionSpace, action: CompleteAction,
        continuity: TransitionContinuity = TransitionContinuity()
    ) throws {
        try self.init(before: PolicyTransitionFrame(scene), after: PolicyTransitionFrame(after),
            space: space, action: action, continuity: continuity, history: nil)
    }

    private init(
        before: PolicyTransitionFrame, after: PolicyTransitionFrame, space: ActionSpace, action: CompleteAction,
        continuity: TransitionContinuity, history: PolicyTrainingHistory?
    ) throws {
        scene = before.scene
        self.space = space
        self.action = action
        actionTokens = try history?.actionTokens ?? settledActionTokens(action, in: space, scene: scene)
        let acquisition = try knownAcquisition(action, in: scene)
        let changes = TransitionRecords(
            before: before, after: after, continuity: continuity,
            knownPotionAcquisition: acquisition?.kind == "potion" ? acquisition?.definition : nil,
            knownRelicAcquisition: acquisition?.kind == "relic" ? acquisition?.definition : nil,
            includeChanges: history == nil)
        historyTokens = history?.historyTokens ?? actionTokens.map(\.token) + historyDifferenceTokens(changes)
        targets = changes.labels.mapValues { target in
            switch target {
            case .entity(let record): ModelToken(record)
            case .symbol(let symbol): differenceSymbolToken(symbol)
            }
        }
    }

    public var vocabularyTokens: [ModelToken] {
        scene.entities.map { scene.feature($0) } + historyTokens + targets.values
    }

    init(entry: PolicyHistoryEntry, scene: SceneRecords, after: SceneRecords) throws {
        try self.init(entry: entry, before: PolicyTransitionFrame(scene), after: PolicyTransitionFrame(after))
    }

    /// A reusable history must already be bound to the same verified entry and frames.
    init(
        entry: PolicyHistoryEntry, before: PolicyTransitionFrame, after: PolicyTransitionFrame,
        history: PolicyTrainingHistory? = nil
    ) throws {
        try self.init(before: before, after: after, space: entry.actionSpace, action: entry.action,
            continuity: transitionContinuity(entry), history: history)
    }
}

/// Settled action and factual difference tokens consumed by the next decision.
struct PolicyTrainingHistory: Sendable {
    let actionTokens: [ModelActionToken]
    let historyTokens: [ModelToken]

    init(entry: PolicyHistoryEntry, before: PolicyTransitionFrame, after: PolicyTransitionFrame) throws {
        actionTokens = try settledActionTokens(entry.action, in: entry.actionSpace, scene: before.scene)
        let changes = TransitionRecords(
            before: before, after: after, continuity: transitionContinuity(entry), includeLabels: false)
        historyTokens = actionTokens.map(\.token) + historyDifferenceTokens(changes)
    }
}

private func transitionContinuity(_ entry: PolicyHistoryEntry) -> TransitionContinuity {
    TransitionContinuity(hand: entry.continuity.hand, play: entry.continuity.play, enemies: entry.continuity.enemies)
}

private func settledActionTokens(
    _ action: CompleteAction, in space: ActionSpace, scene: SceneRecords
) throws -> [ModelActionToken] {
    guard let root = space.root(for: action) else {
        throw ModelInputError.invalidAction("Settled action has no legal root in its original observation")
    }
    return try ActionRecords.complete(action, in: space, scene: scene, ordered: space.isOrdered(root))
}

private func knownAcquisition(
    _ action: CompleteAction, in scene: SceneRecords
) throws -> (kind: String, definition: String)? {
    let reference: String
    switch action {
    case .buy(let key, _), .takeReward(let key): reference = key
    default: return nil
    }
    let item = try scene.entity(referencedBy: reference).record
    guard let kind = item.fields["kind"]?.stringValue,
          let definition = publicValue(item.fields["definition"])?.stringValue else { return nil }
    return (kind, definition)
}

private func historyDifferenceTokens(_ changes: TransitionRecords) -> [ModelToken] {
    changes.changes.flatMap { edit in
        switch edit {
        case .replace(let address, let before, let after):
            let location = historyLocation("difference.replace", collection: address.collection)
            let origin = historyEntity(before, role: "before", location: location)
            let destination = historyEntity(after, role: "after", location: location)
            return [ModelToken(components: [location, origin.entity, destination.entity])]
                + origin.effects + destination.effects
        case .remove(let address, let before):
            let location = historyLocation("difference.remove", collection: address.collection)
            let origin = historyEntity(before, role: "before", location: location)
            return [ModelToken(components: [location, origin.entity])] + origin.effects
        case .add(let address, let after):
            let location = historyLocation("difference.add", collection: address.collection)
            let destination = historyEntity(after, role: "after", location: location)
            return [ModelToken(components: [location, destination.entity])] + destination.effects
        case .replaceCollection(let collection, let before, let after):
            let summary = ModelToken(EntityRecord(kind: "difference.replace_collection", fields: [
                "collection": .string(collection), "before": historyCount(before), "after": historyCount(after),
            ]))
            return [summary] + historyMembers(before, collection: collection, role: "before")
                + historyMembers(after, collection: collection, role: "after")
        }
    }
}

private func historyLocation(_ kind: String, collection: String) -> TokenComponent {
    TokenComponent(EntityRecord(kind: kind, fields: ["collection": .string(collection)]))
}

private func historyCount(_ snapshot: ObservedCollection) -> JSONValue {
    switch snapshot {
    case .unavailable: .string("unavailable")
    case .known(let rows): known(.number(Double(rows.count)))
    }
}

private func historyMembers(_ snapshot: ObservedCollection, collection: String, role: String) -> [ModelToken] {
    guard case .known(let rows) = snapshot else { return [] }
    return rows.enumerated().flatMap { index, record in
        var fields: [String: JSONValue] = ["collection": .string(collection)]
        if collection == "play" { fields["position"] = .number(Double(index)) }
        let location = TokenComponent(EntityRecord(kind: "difference.collection_member", fields: fields), role: role)
        let member = historyEntity(record, role: role, location: location)
        return [ModelToken(components: [location, member.entity])] + member.effects
    }
}

private func historyEntity(
    _ record: EntityRecord, role: String, location: TokenComponent
) -> (entity: TokenComponent, effects: [ModelToken]) {
    guard record.kind == "enemy" || record.kind == "pet",
          let powers = publicValue(record.fields["powers"])?.arrayValue else {
        return (TokenComponent(record, role: role), [])
    }
    var fields = record.fields
    fields["powers"] = .object(["state": .string("known")])
    fields["power_count"] = .number(Double(powers.count))
    let owner = EntityRecord(kind: record.kind, fields: fields)
    let ownerReference = TokenComponent(owner, role: "owner")
    let effects = powers.compactMap { power -> ModelToken? in
        guard let kind = power["entity_kind"]?.stringValue, let fields = power["fields"]?.objectValue else { return nil }
        let effect = TokenComponent(EntityRecord(kind: kind, fields: fields), role: role)
        return ModelToken(components: [location, ownerReference, effect])
    }
    return (TokenComponent(owner, role: role), effects)
}

public struct PolicyLoss {
    public let action: MLXArray
    public let difference: MLXArray

    public func total(differenceWeight: Float) -> MLXArray {
        action + differenceWeight * difference
    }
}

public extension ScenePolicy {
    func recordedLogProbabilities(episodes: [[PolicyTrainingStep]]) throws -> [[Float]] {
        let readouts = try historyReadouts(episodes)
        return try zip(episodes, readouts).map { episode, history in
            try episode.enumerated().map { index, step in
                let decision = try prepare(scene: step.scene, space: step.space, history: history[index])
                return try logProbability(of: step.action, in: decision).item(Float.self)
            }
        }
    }

    /// Each element is one independently verified trajectory. Training reads history before each decision.
    func loss(episodes: [[PolicyTrainingStep]]) throws -> PolicyLoss {
        guard !episodes.isEmpty, episodes.allSatisfy({ !$0.isEmpty }) else {
            throw ModelInputError.invalidObservation("Training requires nonempty settled episodes")
        }
        let histories = try historyReadouts(episodes)
        var actionLosses: [MLXArray] = []
        var differenceLosses: [MLXArray] = []
        for (episode, readouts) in zip(episodes, histories) {
            for (index, step) in episode.enumerated() {
                let readout = readouts[index]
                let decision = try prepare(scene: step.scene, space: step.space, history: readout)
                actionLosses.append(try -logProbability(of: step.action, in: decision))
                if !step.targets.isEmpty {
                    differenceLosses.append(try differenceLoss(
                        scene: step.scene, history: readout, action: step.actionTokens, targets: step.targets))
                }
            }
        }
        return PolicyLoss(
            action: mean(stacked(actionLosses)),
            difference: differenceLosses.isEmpty ? MLXArray(Float(0)) : mean(stacked(differenceLosses)))
    }

    internal func historyReadouts(_ episodes: [[PolicyTrainingStep]]) throws -> [MLXArray] {
        let vectors = try episodes.map { try historySteps($0.map(\.historyTokens)) }
        return try history.readPacked(vectors)
    }

    @discardableResult
    func train(
        episodes: [[PolicyTrainingStep]], optimizer: any Optimizer, differenceWeight: Float
    ) throws -> Float {
        guard differenceWeight.isFinite, differenceWeight >= 0 else {
            throw ModelInputError.invalidObservation("Difference weight must be finite and nonnegative")
        }
        // MLX executes this transform synchronously. Preserve any data error before committing an optimizer update.
        var inputError: (any Error)?
        let transform = valueAndGrad(model: self) { (policy: ScenePolicy, _: [MLXArray]) -> [MLXArray] in
            do {
                return [try policy.loss(episodes: episodes).total(differenceWeight: differenceWeight)]
            } catch {
                inputError = error
                return [MLXArray(Float(0))]
            }
        }
        let (losses, gradients) = transform(self, [])
        if let inputError { throw inputError }
        let loss = losses[0].item(Float.self)
        guard loss.isFinite,
              gradients.flattened().allSatisfy({ all(isFinite($0.1)).item(Bool.self) }) else {
            throw ModelInputError.invalidObservation("Nonfinite policy loss or gradient")
        }
        optimizer.update(model: self, gradients: gradients)
        eval(self, optimizer)
        return loss
    }
}

/// The pooled prefix and causal temporal state for a single run on one frozen policy.
public final class PolicyMemory {
    private let policy: ScenePolicy
    private var steps: [MLXArray] = []
    private var cache: HistoryTransformer.CausalCache?

    public init(policy: ScenePolicy) {
        self.policy = policy
    }

    public func record(_ settled: PolicyTrainingStep) throws {
        steps.append(try policy.historyStep(settled.historyTokens))
    }

    func record(preparedHistory: [PreparedEntityTokens]) throws {
        guard !preparedHistory.isEmpty else { return }
        let pooled = try policy.history.encodeSteps(policy.encoder.encodePreparedBatches(preparedHistory))
        record(pooledHistory: unstacked(pooled, axis: 0)[...])
    }

    func record(pooledHistory: ArraySlice<MLXArray>) {
        steps.append(contentsOf: pooledHistory)
    }

    var settledCount: Int { steps.count }
    var cachedBytes: Int { cache?.bytes ?? 0 }
    var cacheBytesIfRead: Int {
        policy.history.cacheBytes(count: steps.count, dtype: policy.checkpointConfiguration.precision.dtype)
    }

    func evictCache() {
        cache = nil
    }

    public func read() throws -> MLXArray {
        try read(incremental: true)
    }

    func read(incremental: Bool) throws -> MLXArray {
        guard !steps.isEmpty else { return policy.history.emptyHistory(dtype: .float32) }
        guard incremental else {
            evictCache()
            return try policy.history.read(stacked(steps))
        }
        if let cache, cache.count == steps.count { return cache.latest }
        let updated = policy.history.extendCache(cache, with: steps[(cache?.count ?? 0)...])
        cache = updated
        return updated.latest
    }

    static func readRecurrentBatch(
        _ requests: [(memory: PolicyMemory, keepCache: Bool)], with history: HistoryTransformer
    ) -> [MLXArray] {
        var readouts = Array<MLXArray?>(repeating: nil, count: requests.count)
        var positions: [Int] = []
        var prefixes: [HistoryTransformer.RecurrentPrefix] = []
        for (index, request) in requests.enumerated() {
            let memory = request.memory
            if !request.keepCache { memory.evictCache() }
            if memory.steps.isEmpty {
                readouts[index] = history.emptyHistory(dtype: .float32)
            } else if let cache = memory.cache, cache.count == memory.steps.count {
                readouts[index] = cache.latest
            } else {
                positions.append(index)
                prefixes.append(HistoryTransformer.RecurrentPrefix(
                    cache: memory.cache, steps: memory.steps[(memory.cache?.count ?? 0)...]))
            }
        }
        for (index, cache) in zip(positions, history.extendRecurrentCaches(prefixes)) {
            if requests[index].keepCache { requests[index].memory.cache = cache }
            readouts[index] = cache.latest
        }
        return readouts.map { $0! }
    }
}
