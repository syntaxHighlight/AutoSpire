import AutoSpireBridge
import AutoSpireCore
import MLX

/// A frozen policy with independent host and device state for each active run.
public final class OnlineScenePolicy: Sendable {
    static let samplingRuleVersion = "legal-policy-categorical-v1"

    private let preparer: ScenePolicyHostPreparer
    private let historyArchitecture: HistoryArchitecture
    private let host: HostState
    private let device: PolicyDevice
    private let direct: PolicyBatcher

    public init(model: sending ScenePolicy) {
        let preparer = model.hostPreparer
        let historyArchitecture = model.checkpointConfiguration.historyArchitecture
        let host = HostState()
        let device = PolicyDevice(model: model, target: Device.defaultDevice())
        let scheduling = OnlinePolicyScheduling()
        self.preparer = preparer
        self.historyArchitecture = historyArchitecture
        self.host = host
        self.device = device
        direct = PolicyBatcher(
            policy: Self.policy(policyID: nil, preparer: preparer, historyArchitecture: historyArchitecture,
                                host: host, device: device, scheduling: scheduling),
            limit: scheduling.maxInFlightRequests, waitMilliseconds: 0)
    }

    public func collectorPolicy(id: String, scheduling: OnlinePolicyScheduling = OnlinePolicyScheduling()) -> OnlinePolicy {
        collectorPolicy(id: id, scheduling: scheduling, trainingCache: nil)
    }

    package func collectorPolicy(id: String, scheduling: OnlinePolicyScheduling,
                                 trainingCache: GRPOHostColumnCache?) -> OnlinePolicy {
        Self.policy(policyID: id, preparer: preparer, historyArchitecture: historyArchitecture,
                    host: host, device: device, scheduling: scheduling, trainingCache: trainingCache)
    }

    public func choose(_ request: OnlinePolicyRequest) async throws -> OnlineActionChoice {
        try await direct.choose(request)
    }

    public func chooseBatch(_ requests: [OnlinePolicyRequest]) async throws -> [Result<OnlineActionChoice, any Error>] {
        await direct.chooseBatch(requests)
    }

    public func logProbability(of action: CompleteAction, in input: PolicyInput) async throws -> Float {
        Float(try await direct.choose(OnlinePolicyRequest(input: input, evaluating: action)).logProbability)
    }

    public func finish(_ runID: String) async {
        await direct.finish(runID: runID)
    }

    private static func policy(
        policyID: String?, preparer: ScenePolicyHostPreparer, historyArchitecture: HistoryArchitecture,
        host: HostState, device: PolicyDevice, scheduling: OnlinePolicyScheduling,
        trainingCache: GRPOHostColumnCache? = nil
    ) -> OnlinePolicy {
        let prepare: @Sendable (OnlinePolicyRequest) async throws -> OnlinePreparedRequest = { request in
            let key = RunKey(policyID: policyID, runID: request.input.decision.ref.runID)
            let current = await host.state(for: key)
            let input = try prepareInput(request, key: key, state: current, using: preparer,
                historyArchitecture: historyArchitecture, retainForTraining: trainingCache != nil)
            return OnlinePreparedRequest(payload: input, work: input.work, bytes: input.bytes,
                                         attentionPairs: input.attentionPairs)
        }
        let execute: @Sendable ([OnlinePreparedRequest]) async throws -> [Result<OnlineActionChoice, any Error>] = { rows in
            let inputs = try rows.map { row in
                guard let input = row.payload as? PreparedInput, input.key.policyID == policyID else {
                    throw ModelInputError.invalidObservation("Prepared decision belongs to a different policy")
                }
                return input
            }
            let (results, committed) = await device.execute(inputs, cacheLimit: scheduling.historyCacheBytes)
            await host.commit(committed)
            if let trainingCache {
                for (input, result) in zip(inputs, results) {
                    if case .success = result, let decision = input.cachedDecision {
                        await trainingCache.remember(decision, transitions: input.cachedTransitions, preparer: preparer)
                    }
                }
            }
            return results
        }
        let inline: OnlinePolicy.ChooseBatch = { requests in
            var results = Array<Result<OnlineActionChoice, any Error>?>(repeating: nil, count: requests.count)
            var positions: [Int] = []
            var prepared: [OnlinePreparedRequest] = []
            for (index, request) in requests.enumerated() {
                do {
                    prepared.append(try await prepare(request))
                    positions.append(index)
                } catch {
                    results[index] = .failure(error)
                }
            }
            for (index, result) in zip(positions, try await execute(prepared)) {
                results[index] = result
            }
            return results.map { $0! }
        }
        return OnlinePolicy(
            id: policyID ?? "direct", choose: { try await inline([$0])[0].get() }, chooseBatch: inline,
            runFinished: { runID in
                let key = RunKey(policyID: policyID, runID: runID)
                await host.finish(key)
                await device.finish(key)
            }, takeReadbackStatistics: {
                await device.takeReadbackStatistics()
            }, pipeline: OnlinePolicy.Pipeline(scheduling: scheduling, estimateBytes: estimatePreparationBytes,
                prepare: prepare, execute: execute))
    }

    private struct RunKey: Hashable, Sendable {
        let policyID: String?
        let runID: String
    }

    private struct RunState: Sendable {
        var consumed = 0
        var latest: (DecisionRef, PolicyTransitionFrame)?
    }

    private actor HostState {
        private var active: [RunKey: RunState] = [:]

        func state(for key: RunKey) -> RunState { active[key] ?? RunState() }

        func commit(_ updates: [(RunKey, RunState)]) {
            for (key, updated) in updates { active[key] = updated }
        }

        func finish(_ key: RunKey) { active.removeValue(forKey: key) }
    }

    private struct PreparedInput: Sendable {
        let key: RunKey
        let decision: DecisionRef
        let randomSeed: UInt64
        let recordedAction: CompleteAction?
        let prefixCount: Int
        let newSteps: [PreparedEntityTokens]
        let state: RunState
        let input: PreparedPolicyHostActionInput
        let cachedDecision: GRPOCachedDecision?
        let cachedTransitions: [GRPOCachedTransition]
        let work: Int
        let attentionPairs: Int

        var bytes: Int { newSteps.reduce(input.estimatedPackedBytes) { $0 + $1.estimatedPackedBytes } }
    }

    private static func estimatePreparationBytes(_ request: OnlinePolicyRequest) -> Int {
        // Count projected collections without walking their records. The retained
        // history length also reserves headroom for an uncached or interrupted run.
        let decision = request.input.decision
        return 32 * 1024 + estimateObservationBytes(decision.observation, depth: 6)
            + 4_096 * (decision.actions?.roots.count ?? 0) + 16_384 * request.input.history.count
    }

    private static func estimateObservationBytes(_ value: JSONValue, depth: Int) -> Int {
        switch value {
        case .array(let values): return 2_048 * values.count
        case .object(let fields) where depth > 0:
            return fields.values.reduce(256) { $0 + estimateObservationBytes($1, depth: depth - 1) }
        default: return 64
        }
    }

    private static func prepareInput(
        _ request: OnlinePolicyRequest, key: RunKey, state previous: RunState, using preparer: ScenePolicyHostPreparer,
        historyArchitecture: HistoryArchitecture, retainForTraining: Bool
    ) throws -> PreparedInput {
        let current = request.input.decision
        guard let actions = current.actions else {
            throw ModelInputError.invalidAction("Online policy received a terminal decision")
        }
        var state = previous
        var newSteps: [PreparedEntityTokens] = []
        var cachedTransitions: [GRPOCachedTransition] = []
        let retain = retainForTraining && request.recordedAction == nil
        for entry in try request.input.history.entries(after: state.consumed) {
            try Task.checkCancellation()
            guard entry.before.runID == key.runID, entry.after.runID == key.runID,
                  entry.after.revision <= current.ref.revision,
                  state.consumed == 0 || state.latest?.0 == entry.before else {
                throw ModelInputError.invalidObservation("Online history has a settled decision gap")
            }
            let origin = try observation(at: entry.before, from: entry.observation, cached: state.latest)
            let destination = try PolicyTransitionFrame(SceneRecords(projectedObservation: entry.nextObservation))
            let settled = try PolicyTrainingHistory(entry: entry, before: origin, after: destination)
            let columns = try preparer.prepareHistoryStep(settled.historyTokens)
            newSteps.append(columns)
            if retain {
                let estimatedBytes = columns.estimatedPackedBytes * 2
                    + estimateObservationBytes(entry.observation, depth: 6)
                    + estimateObservationBytes(entry.nextObservation, depth: 6)
                cachedTransitions.append(GRPOCachedTransition(entry: entry, history: settled, columns: columns,
                                                               estimatedBytes: estimatedBytes))
            }
            state.consumed += 1
            state.latest = (entry.after, destination)
        }
        try Task.checkCancellation()
        let scene = try observation(at: current.ref, from: current.observation, cached: state.latest)
        state.latest = (current.ref, scene)
        let input = try preparer.prepareActionInput(scene: scene.scene, space: actions)
        let cachedDecision = retain ? GRPOCachedDecision(snapshot: current, input: input,
            estimatedBytes: input.estimatedPackedBytes * 2 + estimateObservationBytes(current.observation, depth: 6)) : nil
        let rows = input.sceneRecords.count + preparer.actionSlotCount + preparer.historySlots
        let pairs = rows * rows
        // Cold prefixes are budgeted in full. Only the Transformer processes causal attention pairs.
        let historyPairs = historyArchitecture == .transformer ? state.consumed * (state.consumed + 1) / 2 : 0
        let continuationDepth = actions.roots.compactMap { actions.maximumSelectionCount(for: $0) }.max() ?? 0
        let work = rows + (pairs + 31) / 32 + state.consumed + (historyPairs + 31) / 32
            + input.roots.domain.roots.count + (rows + continuationDepth) * continuationDepth
        return PreparedInput(key: key, decision: current.ref, randomSeed: request.randomSeed,
            recordedAction: request.recordedAction, prefixCount: previous.consumed, newSteps: newSteps,
            state: state, input: input, cachedDecision: cachedDecision, cachedTransitions: cachedTransitions,
            work: work, attentionPairs: pairs)
    }

    private static func observation(
        at reference: DecisionRef, from observation: JSONValue, cached: (DecisionRef, PolicyTransitionFrame)?
    ) throws -> PolicyTransitionFrame {
        if let cached, cached.0 == reference { return cached.1 }
        return try PolicyTransitionFrame(SceneRecords(projectedObservation: observation))
    }

    private actor PolicyDevice {
        private struct RunMemory {
            let memory: PolicyMemory
            let lastUsed: Int
        }

        private let target: Device
        private let model: ScenePolicy
        private let frozenFieldProjection = FrozenFieldProjection()
        private var active: [RunKey: RunMemory] = [:]
        private var use = 0
        private var cacheBytes = 0
        private var readbackCalls = 0
        private var readbackElapsed = Duration.zero

        init(model: sending ScenePolicy, target: Device) {
            self.model = model
            self.target = target
        }

        func execute(
            _ rows: [PreparedInput], cacheLimit: Int
        ) -> ([Result<OnlineActionChoice, any Error>], [(RunKey, RunState)]) {
            Device.withDefaultDevice(target) {
                executeOnDevice(rows, cacheLimit: cacheLimit)
            }
        }

        private func executeOnDevice(
            _ rows: [PreparedInput], cacheLimit: Int
        ) -> ([Result<OnlineActionChoice, any Error>], [(RunKey, RunState)]) {
            var results = Array<Result<OnlineActionChoice, any Error>?>(repeating: nil, count: rows.count)
            var committed: [(RunKey, RunState)] = []
            var samples: [(position: Int, input: EncodedPolicyActionInput)] = []
            let positions = rows.indices.filter { index in
                guard rows[index].newSteps.allSatisfy({ $0.count > 0 }) else {
                    results[index] = .failure(ModelInputError.invalidObservation("Online history contains an empty settled step"))
                    return false
                }
                return true
            }
            let hosts = positions.map { rows[$0].input }
            let newSteps = positions.flatMap { rows[$0].newSteps }
            let encoded = model.encoder.encodePreparedBatches(
                newSteps + hosts.map(\.sceneRecords) + hosts.map(\.roots.features),
                frozenProjection: frozenFieldProjection)
            let pooledHistory = Result<[MLXArray], any Error> {
                guard !newSteps.isEmpty else { return [] }
                return unstacked(try model.history.encodeSteps(Array(encoded.prefix(newSteps.count))), axis: 0)
            }
            let sceneOffset = newSteps.count
            let featureOffset = sceneOffset + hosts.count
            // The batcher admits one request per run. Direct policy calls can contain repeated runs and retain serial ordering.
            let batchRecurrent = model.checkpointConfiguration.historyArchitecture == .gru
                && Set(positions.map { rows[$0].key }).count == positions.count
            var recurrent: [(position: Int, index: Int, memory: PolicyMemory, keepCache: Bool)] = []
            var historyOffset = 0
            var pinned: Set<RunKey> = []

            func prepareScore(position: Int, index: Int, history: MLXArray) throws {
                let row = rows[index]
                let prepared = try EncodedPolicyActionInput(
                    input: model.prepareActionInput(row.input, history: history),
                    scene: encoded[sceneOffset + position], rootFeatures: encoded[featureOffset + position])
                if let action = row.recordedAction {
                    let decision = try model.prepareActions(encoded: [prepared]).decisions[0]
                    let probability = try model.logProbability(of: action, in: decision)
                    let started = ContinuousClock.now
                    let value = probability.item(Float.self)
                    didReadBack(started.duration(to: .now))
                    results[index] = .success(OnlineActionChoice(action: action, logProbability: Double(value)))
                } else {
                    samples.append((index, prepared))
                }
            }

            for (position, index) in positions.enumerated() {
                let row = rows[index]
                let historyRange = historyOffset ..< historyOffset + row.newSteps.count
                historyOffset = historyRange.upperBound
                do {
                    let memory = active[row.key]?.memory ?? PolicyMemory(policy: model)
                    guard memory.settledCount == row.prefixCount, row.state.latest?.0 == row.decision else {
                        throw ModelInputError.invalidObservation("Online prepared decision has a stale history prefix")
                    }
                    if !historyRange.isEmpty {
                        memory.record(pooledHistory: try pooledHistory.get()[historyRange])
                    }
                    use += 1
                    active[row.key] = RunMemory(memory: memory, lastUsed: use)
                    committed.append((row.key, row.state))

                    let cache = canCache(row.key, memory: memory, excluding: pinned, limit: cacheLimit)
                    if !cache { evict(row.key) }
                    let prior = memory.cachedBytes
                    if batchRecurrent {
                        if cache { cacheBytes += memory.cacheBytesIfRead - prior }
                        recurrent.append((position, index, memory, cache))
                        pinned.insert(row.key)
                    } else {
                        let readout = try memory.read(incremental: cache)
                        cacheBytes += memory.cachedBytes - prior
                        pinned.insert(row.key)
                        try prepareScore(position: position, index: index, history: readout)
                    }
                } catch {
                    results[index] = .failure(error)
                }
            }
            if !recurrent.isEmpty {
                let readouts = PolicyMemory.readRecurrentBatch(
                    recurrent.map { ($0.memory, $0.keepCache) }, with: model.history)
                for (row, readout) in zip(recurrent, readouts) {
                    do {
                        try prepareScore(position: row.position, index: row.index, history: readout)
                    } catch {
                        results[row.index] = .failure(error)
                    }
                }
            }
            if !samples.isEmpty {
                do {
                    let batch = try model.prepareActions(encoded: samples.map(\.input))
                    let output = model.sample(
                        batch, randomSeeds: samples.map { rows[$0.position].randomSeed }, didReadBack: didReadBack)
                    for (item, result) in zip(samples, output) {
                        results[item.position] = result.map {
                            OnlineActionChoice(action: $0.action, logProbability: $0.logProbability)
                        }
                    }
                } catch {
                    for sample in samples { results[sample.position] = .failure(error) }
                }
            }
            return (results.map { $0! }, committed)
        }

        private func canCache(_ key: RunKey, memory: PolicyMemory, excluding pinned: Set<RunKey>, limit: Int) -> Bool {
            let desiredBytes = memory.cacheBytesIfRead
            guard desiredBytes <= limit else { return false }
            while cacheBytes - memory.cachedBytes + desiredBytes > limit {
                guard let victim = active.lazy.filter({
                    $0.key != key && !pinned.contains($0.key) && $0.value.memory.cachedBytes > 0
                }).min(by: { $0.value.lastUsed < $1.value.lastUsed }) else { return false }
                evict(victim.key)
            }
            return true
        }

        private func evict(_ key: RunKey) {
            guard let memory = active[key]?.memory else { return }
            cacheBytes -= memory.cachedBytes
            memory.evictCache()
        }

        func finish(_ key: RunKey) {
            if let removed = active.removeValue(forKey: key) { cacheBytes -= removed.memory.cachedBytes }
        }

        private func didReadBack(_ elapsed: Duration) {
            readbackCalls += 1
            readbackElapsed += elapsed
        }

        func takeReadbackStatistics() -> (calls: Int, elapsed: Duration) {
            defer {
                readbackCalls = 0
                readbackElapsed = .zero
            }
            return (readbackCalls, readbackElapsed)
        }
    }
}
