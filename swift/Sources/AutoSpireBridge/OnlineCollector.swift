import AutoSpireCore
import CryptoKit
import Darwin
import Foundation

public enum OnlineCollectionError: Error, LocalizedError, Sendable {
    case invalid(String)

    public var errorDescription: String? {
        switch self {
        case let .invalid(message): message
        }
    }
}

public struct OnlineCollectionOptions: Sendable {
    public let fork: URL
    public let dotnet: URL
    public let output: URL
    public let seeds: [String]
    public let lanes: Int
    public let decisionBudget: Int
    public let character: String
    public let ascension: Int?
    public let actPool: String
    public let locale: String
    public let timeout: TimeInterval
    public let batchSize: Int
    public let batchWaitMilliseconds: Int
    public let policySeed: UInt64
    public let reuseEngineProcess: Bool
    public let repository: URL

    public init(
        fork: URL, dotnet: URL, output: URL, seeds: [String], lanes: Int, decisionBudget: Int,
        character: String = "Ironclad", ascension: Int? = nil, actPool: String = "legacy_default",
        locale: String = "en", timeout: TimeInterval = 120, batchSize: Int = 1,
        batchWaitMilliseconds: Int = 0, policySeed: UInt64 = 0, reuseEngineProcess: Bool = true,
        repository: URL = URL(fileURLWithPath: ".")
    ) {
        self.fork = fork
        self.dotnet = dotnet
        self.output = output
        self.seeds = seeds
        self.lanes = lanes
        self.decisionBudget = decisionBudget
        self.character = character
        self.ascension = ascension
        self.actPool = actPool
        self.locale = locale
        self.timeout = timeout
        self.batchSize = batchSize
        self.batchWaitMilliseconds = batchWaitMilliseconds
        self.policySeed = policySeed
        self.reuseEngineProcess = reuseEngineProcess
        self.repository = repository
    }
}

public enum OnlineCollector {
    /// A verified native start and its definition catalog, established before starting any group members.
    public struct PreparedGRPO: Sendable {
        public let catalog: DefinitionCatalog
        fileprivate let options: OnlineCollectionOptions
        fileprivate let native: NativeRuntime
        fileprivate let sources: CatalogSources
        fileprivate let trajectoryMemoryByteBudget: Int
        fileprivate let effective: EffectiveStart
        fileprivate let preflightMilliseconds: Double
        fileprivate let preflightWorkerFailure: String?
        fileprivate let pool: GRPOWorkerPool
        fileprivate let id: UUID
    }

    /// Experiment-owned engine processes. A checked-out worker serves only one original group slot at a time.
    public actor GRPOWorkerPool {
        fileprivate let capacity: Int
        private var available: [LaneWorker] = []
        private var runtime: (key: LaunchEnvironment, native: NativeRuntime, sources: CatalogSources)?
        private var catalog: DefinitionCatalog?
        private var pendingGroup: UUID?
        private var operating = false
        private var closed = false
        private var closeTask: Task<Void, Never>?
        private var operationFinished: CheckedContinuation<Void, Never>?

        public init(rolloutConcurrency: Int) throws {
            guard rolloutConcurrency > 0 else {
                throw OnlineCollectionError.invalid("GRPO rollout concurrency must be positive")
            }
            capacity = rolloutConcurrency
        }

        fileprivate func prepare(
            _ options: OnlineCollectionOptions, expectedCatalogID: String?, trajectoryMemoryByteBudget: Int
        ) async throws -> PreparedGRPO {
            try beginOperation()
            defer { finishOperation() }
            guard pendingGroup == nil else {
                throw OnlineCollectionError.invalid("GRPO worker pool already has a prepared group")
            }
            let start = ContinuousClock.now
            let key = LaunchEnvironment(options)
            let native: NativeRuntime
            let sources: CatalogSources
            if let runtime {
                guard runtime.key == key else {
                    throw OnlineCollectionError.invalid("GRPO worker pool cannot change its launch environment")
                }
                native = runtime.native
                sources = runtime.sources
            } else {
                native = try NativeRuntime(options)
                sources = try CatalogSources(repository: options.repository)
                runtime = (key, native, sources)
            }
            try native.checkFiles()
            let (worker, effective, retiredWorker) = try await acquireProbe(options, native: native)
            do {
                let startProbe = await worker.process.lastTrace
                let shared: DefinitionCatalog
                if let catalog {
                    if await worker.process.catalog == nil {
                        try native.check(try await worker.process.loadIdentity())
                    }
                    shared = catalog
                } else {
                    shared = try await worker.process.loadCatalog(sources: sources)
                    try native.check(shared.runtimeIdentity)
                }
                if let expectedCatalogID { try checkCatalog(shared.id, expected: expectedCatalogID) }
                catalog = shared
                await worker.process.reuseCatalog(shared)
                if !worker.reused {
                    await worker.process.recordColdPreflight(startProbe)
                }
                await returnWorker(worker)
                guard !closed else { throw OnlineCollectionError.invalid("GRPO worker pool closed during preflight") }
                let id = UUID()
                pendingGroup = id
                return PreparedGRPO(catalog: shared, options: options, native: native, sources: sources,
                    trajectoryMemoryByteBudget: trajectoryMemoryByteBudget,
                    effective: effective, preflightMilliseconds: elapsed(since: start),
                    preflightWorkerFailure: retiredWorker, pool: self, id: id)
            } catch {
                await worker.process.transport.close()
                throw error
            }
        }

        fileprivate func collect(
            _ prepared: PreparedGRPO, policy: OnlinePolicy, scoreTarget: ArchiveScoreTarget,
            rolloutConcurrency: Int, preparationConcurrency: Int, preparationByteBudget: Int,
            onVerifiedRun: (@Sendable (Int, VerifiedLiveRun) async throws -> Void)?
        ) async throws -> GRPOCollection {
            try beginOperation()
            defer { finishOperation() }
            guard pendingGroup == prepared.id else {
                throw OnlineCollectionError.invalid("GRPO group is absent or was already attempted")
            }
            pendingGroup = nil
            do {
                return try await collectPreparedGRPO(prepared, policy: policy, scoreTarget: scoreTarget,
                    rolloutConcurrency: rolloutConcurrency, preparationConcurrency: preparationConcurrency,
                    preparationByteBudget: preparationByteBudget, onVerifiedRun: onVerifiedRun)
            } catch {
                // A primed but unused engine has already sent the first-start preflight commands.
                let unused = available.filter { !$0.reused }
                available.removeAll { !$0.reused }
                for worker in unused { await worker.process.transport.close() }
                throw error
            }
        }

        /// Release resident engines between groups while keeping the verified catalog.
        public func trimIdle() async throws {
            try beginOperation()
            defer { finishOperation() }
            guard pendingGroup == nil else {
                throw OnlineCollectionError.invalid("Finish the prepared group before trimming its workers")
            }
            let workers = available
            available.removeAll()
            for worker in workers { await worker.process.transport.close() }
        }

        private func acquireProbe(
            _ options: OnlineCollectionOptions, native: NativeRuntime
        ) async throws -> (LaneWorker, EffectiveStart, String?) {
            var retiredWorker: String?
            if let worker = try await takeWorker() {
                do {
                    return (worker, try await preflightStart(options, process: worker.process), nil)
                } catch {
                    await worker.process.transport.retire()
                    // This only retries a preflight probe. No original slot has sent start_run yet.
                    guard worker.reused, error is PreflightWorkerUnavailable ||
                        error is EngineTransportError || error is DecodingError else { throw error }
                    retiredWorker = describe(error)
                }
            }
            try Task.checkCancellation()
            guard !closed else { throw OnlineCollectionError.invalid("GRPO worker pool is closed") }
            let worker = LaneWorker(
                process: try LaneProcess(native: native, options: options, opportunisticTimings: true), reused: false)
            do {
                return (worker, try await preflightStart(options, process: worker.process), retiredWorker)
            } catch {
                await worker.process.transport.retire()
                throw error
            }
        }

        fileprivate func takeWorker() async throws -> LaneWorker? {
            while !closed, let worker = available.popLast() {
                if await worker.process.transport.isRunning, !closed { return worker }
                await worker.process.transport.close()
            }
            guard !closed else { throw OnlineCollectionError.invalid("GRPO worker pool is closed") }
            return nil
        }

        fileprivate func returnWorker(_ worker: LaneWorker) async {
            if closed { await worker.process.transport.close() }
            else { available.append(worker) }
        }

        public func close() async {
            if let closeTask { return await closeTask.value }
            closed = true
            let task = Task { await drain() }
            closeTask = task
            await task.value
        }

        private func drain() async {
            if operating {
                await withCheckedContinuation { operationFinished = $0 }
            }
            let workers = available
            available.removeAll()
            for worker in workers { await worker.process.transport.close() }
        }

        private func finishOperation() {
            operating = false
            operationFinished?.resume()
            operationFinished = nil
        }

        private func beginOperation() throws {
            try Task.checkCancellation()
            guard !closed, !operating else {
                throw OnlineCollectionError.invalid("GRPO worker pool is closed or busy")
            }
            operating = true
        }
    }

    public static func collect(
        _ options: OnlineCollectionOptions, policy: OnlinePolicy = .diagnostic, expectedCatalogID: String? = nil
    ) async throws -> JSONValue {
        guard options.allValid, !policy.id.isEmpty else {
            throw OnlineCollectionError.invalid("invalid online collection options")
        }
        let start = ContinuousClock.now
        let native = try NativeRuntime(options)
        let catalogSources = try CatalogSources(repository: options.repository)
        let preparedCatalog: DefinitionCatalog?
        if let expectedCatalogID {
            let (catalog, _) = try await preflight(options, native: native, sources: catalogSources)
            try checkCatalog(catalog.id, expected: expectedCatalogID)
            preparedCatalog = catalog
        } else {
            preparedCatalog = nil
        }
        try FileManager.default.createDirectory(at: options.output, withIntermediateDirectories: true)
        let assets = try GroupAssets(file: options.output.appending(path: LiveArchiveIdentity.assetsFilename))
        let catalogs = GroupCatalog(sources: catalogSources, runtime: native, archiveOutput: options.output)
        if let preparedCatalog { try await catalogs.install(preparedCatalog) }
        let batcher = PolicyBatcher(policy: policy, limit: options.batchSize,
                                    waitMilliseconds: options.batchWaitMilliseconds)
        let lanes = await collectLanes(options, native: native, catalogs: catalogs,
            storage: .archive(assets), policyID: policy.id, batcher: batcher)
        try assets.close()
        let manifest = makeManifest(
            lanes: lanes.map { $0.map(\.row) }, options: options, policy: policy, assetStats: assets.statistics,
            catalog: await catalogs.reference, batching: await batcher.statistics,
            readbacks: await policy.takeReadbackStatistics?(),
            wall: elapsed(since: start)
        )
        try writeManifest(manifest, output: options.output)
        return manifest
    }

    public static func collectMemory(
        _ options: OnlineCollectionOptions, policy: OnlinePolicy, trajectoryMemoryByteBudget: Int,
        expectedCatalogID: String? = nil
    ) async throws -> (manifest: JSONValue, runs: [VerifiedLiveRun]) {
        guard options.allValid, !policy.id.isEmpty, trajectoryMemoryByteBudget > 0 else {
            throw OnlineCollectionError.invalid("invalid in-memory collection options")
        }
        let start = ContinuousClock.now
        let native = try NativeRuntime(options)
        let sources = try CatalogSources(repository: options.repository)
        let catalogs = GroupCatalog(sources: sources, runtime: native)
        if let expectedCatalogID {
            let (catalog, _) = try await preflight(options, native: native, sources: sources)
            try checkCatalog(catalog.id, expected: expectedCatalogID)
            try await catalogs.install(catalog)
        }
        try FileManager.default.createDirectory(at: options.output, withIntermediateDirectories: true)
        let budget = MemoryTrajectoryBudget(limit: trajectoryMemoryByteBudget)
        let batcher = PolicyBatcher(policy: policy, limit: options.batchSize,
                                    waitMilliseconds: options.batchWaitMilliseconds)
        let lanes = await collectLanes(options, native: native, catalogs: catalogs, storage: .memory(budget),
                                      policyID: policy.id, batcher: batcher)
        try Task.checkCancellation()
        let manifest = makeManifest(
            lanes: lanes.map { $0.map(\.row) }, options: options, policy: policy,
            catalog: await catalogs.reference, batching: await batcher.statistics,
            readbacks: await policy.takeReadbackStatistics?(), wall: elapsed(since: start),
            trajectoryMemory: trajectoryMemoryStatistics(budget))
        try writeManifest(manifest, output: options.output)
        return (manifest, lanes.flatMap { $0.compactMap(\.memoryRun) })
    }

    public static func prepareGRPO(
        _ options: OnlineCollectionOptions, expectedCatalogID: String? = nil,
        trajectoryMemoryByteBudget: Int, pool: GRPOWorkerPool
    ) async throws -> PreparedGRPO {
        guard options.allValid, options.lanes >= 2, options.seeds.count == 1 else {
            throw OnlineCollectionError.invalid("GRPO collection requires one environment seed and at least two lanes")
        }
        guard trajectoryMemoryByteBudget > 0 else {
            throw OnlineCollectionError.invalid("GRPO in-memory trajectories require a positive byte budget")
        }
        return try await pool.prepare(
            options, expectedCatalogID: expectedCatalogID, trajectoryMemoryByteBudget: trajectoryMemoryByteBudget)
    }

    /// All lanes attempt the prepared environment seed, using independently seeded policy streams.
    /// A verified run can be consumed once its trajectory qualifies. The callback receives the
    /// original zero-based slot and may finish out of order. Its errors are separate from qualification.
    /// Setting preparation concurrency to zero qualifies in slot order after all captures finish.
    public static func collectGRPO(
        _ prepared: PreparedGRPO, policy: OnlinePolicy, scoreTarget: ArchiveScoreTarget = .remainingProgress,
        rolloutConcurrencyLimit: Int? = nil, preparationConcurrency: Int = 1,
        preparationByteBudget: Int = 64 * 1024 * 1024,
        onVerifiedRun: (@Sendable (Int, VerifiedLiveRun) async throws -> Void)? = nil
    ) async throws -> GRPOCollection {
        let rolloutConcurrency = rolloutConcurrencyLimit ?? prepared.pool.capacity
        guard (1...prepared.pool.capacity).contains(rolloutConcurrency), preparationConcurrency >= 0,
              preparationByteBudget > 0 else {
            throw OnlineCollectionError.invalid("invalid GRPO rollout or preparation limits")
        }
        return try await prepared.pool.collect(prepared, policy: policy, scoreTarget: scoreTarget,
            rolloutConcurrency: rolloutConcurrency, preparationConcurrency: preparationConcurrency,
            preparationByteBudget: preparationByteBudget, onVerifiedRun: onVerifiedRun)
    }

    private static func collectPreparedGRPO(
        _ prepared: PreparedGRPO, policy: OnlinePolicy, scoreTarget: ArchiveScoreTarget,
        rolloutConcurrency: Int, preparationConcurrency: Int, preparationByteBudget: Int,
        onVerifiedRun: (@Sendable (Int, VerifiedLiveRun) async throws -> Void)?
    ) async throws -> GRPOCollection {
        guard !policy.id.isEmpty else {
            throw OnlineCollectionError.invalid("GRPO collection requires a frozen policy identity")
        }
        let start = ContinuousClock.now
        try Task.checkCancellation()
        let options = prepared.options
        let native = prepared.native
        try native.checkFiles()
        let catalog = prepared.catalog
        let effective = prepared.effective
        let slots = (0..<options.lanes).map { index in
            GrpoGroupPlan.Slot(groupSlot: index, runID: UUID().uuidString, policySeed: onlinePolicySeed(
                base: options.policySeed, lane: index + 1, episode: 0, seed: effective.seed, revision: 0
            ))
        }
        let runtime = catalog.runtimeIdentity
        guard let profile = runtime.progressProfile else {
            throw OnlineCollectionError.invalid("preflight did not attest its progress profile")
        }
        let expected = try LiveArchiveIdentity(
            runID: slots[0].runID, engineSHA256: runtime.engineSHA256, gameSHA256: runtime.gameSHA256,
            seed: effective.seed, character: effective.character, ascension: effective.ascension, actPool: options.actPool,
            locale: options.locale, progressProfile: profile, crystalCacheSHA256: native.crystalDigest, policyID: policy.id
        )
        let plan = try GrpoGroupPlan(start: expected, catalogID: catalog.id, scoreTarget: scoreTarget, slots: slots)
        try FileManager.default.createDirectory(at: options.output, withIntermediateDirectories: true)
        let catalogs = GroupCatalog(sources: prepared.sources, runtime: native)
        try await catalogs.install(catalog)
        let budget = MemoryTrajectoryBudget(limit: prepared.trajectoryMemoryByteBudget)
        let batcher = PolicyBatcher(policy: policy, limit: options.batchSize,
                                    waitMilliseconds: options.batchWaitMilliseconds)
        let pool = prepared.pool
        let cleanup = GRPOPolicyCleanup(batcher: batcher)
        let result: GRPOPipelineResult
        do {
            result = try await collectGRPOSlots(plan: plan, captureConcurrency: rolloutConcurrency,
                preparationConcurrency: preparationConcurrency, preparationByteBudget: preparationByteBudget, capture: { slot in
                    let lane = slot.groupSlot + 1
                    let worker: LaneWorker?
                    do {
                        if budget.rejectedReservations > 0 {
                            throw OnlineCollectionError.invalid("GRPO trajectory memory budget already exhausted")
                        }
                        worker = try await pool.takeWorker()
                    }
                    catch {
                        return CapturedEpisode(row: .object(failedEpisode(
                            episodeRow(lane, episode: 1, seed: effective.seed,
                                       file: nil, reused: false, planned: (plan, slot)), error)))
                    }
                    let (episode, retained, runID) = await captureEpisode(
                        lane: lane, episode: 1, seed: effective.seed, file: nil,
                        worker: worker, retainOnCompletion: true, options: options, native: native,
                        catalogs: catalogs, storage: .memory(budget), policyID: policy.id, batcher: batcher, planned: (plan, slot))
                    if let retained { await pool.returnWorker(retained) }
                    await cleanup.schedule(runID: runID)
                    return episode
                }, verify: { slot, episode in
                    try verifyGRPOSlot(plan: plan, slot: slot, episode: episode)
                }, onVerifiedRun: onVerifiedRun)
        } catch {
            await cleanup.drain()
            throw error
        }
        await cleanup.drain()
        let qualification = result.qualification
        let manifest = makeManifest(
            lanes: result.episodes.map { [$0] }, options: options, policy: policy,
            catalog: await catalogs.reference, batching: await batcher.statistics,
            readbacks: await policy.takeReadbackStatistics?(),
            wall: prepared.preflightMilliseconds + elapsed(since: start),
            rolloutConcurrency: rolloutConcurrency, preflightMilliseconds: prepared.preflightMilliseconds,
            preflightWorkerFailure: prepared.preflightWorkerFailure,
            grpo: grpoSummary(plan: plan, group: qualification.group, slots: qualification.slots),
            grpoPipeline: result.telemetry, trajectoryMemory: trajectoryMemoryStatistics(budget)
        )
        try Task.checkCancellation()
        try writeManifest(manifest, output: options.output)
        return GRPOCollection(plan: plan, group: qualification.group, completeRuns: qualification.completeRuns,
            slots: qualification.slots, manifest: manifest, preparationFailures: result.preparationFailures)
    }

    private static func checkCatalog(_ actual: String, expected: String) throws {
        guard actual == expected else {
            throw OnlineCollectionError.invalid("native definition catalog \(actual) does not match checkpoint catalog \(expected)")
        }
    }

    private static func preflight(
        _ options: OnlineCollectionOptions, native: NativeRuntime, sources: CatalogSources
    ) async throws -> (DefinitionCatalog, EffectiveStart) {
        try Task.checkCancellation()
        let process = try LaneProcess(native: native, options: options)
        do {
            let effective = try await preflightStart(options, process: process)
            let catalog = try await process.loadCatalog(sources: sources)
            try native.check(catalog.runtimeIdentity)
            guard cleanExit(await process.transport.close()) else {
                throw OnlineCollectionError.invalid("native GRPO preflight did not exit cleanly")
            }
            return (catalog, effective)
        } catch {
            await process.transport.close()
            throw error
        }
    }

    private static func preflightStart(_ options: OnlineCollectionOptions, process: LaneProcess) async throws -> EffectiveStart {
        let seed = options.seeds[0]
        let frame = try await process.send(options.start(seed: seed, reused: false, command: "autospire_grpo_start"))
        if frame["type"] == .string("error"),
           frame["error_code"] == .string("grpo_preflight_unavailable") || frame["error_kind"] == .string("fault") {
            throw PreflightWorkerUnavailable(detail: frame["message"]?.stringValue ?? "native GRPO preflight failed")
        }
        guard frame["type"] == .string("grpo_start"), let runStart = frame["run_start"] else {
            throw OnlineCollectionError.invalid(frame["message"]?.stringValue ?? "native GRPO start preflight failed")
        }
        let effective = try options.effectiveStart(requestedSeed: seed, nativeStart: runStart)
        guard runStart["seed"] == .string(effective.seed), runStart["character"] == .string(effective.character),
              runStart["ascension"] == number(effective.ascension), runStart["act_pool"] == .string(options.actPool) else {
            throw OnlineCollectionError.invalid("native GRPO preflight disagrees with the effective start")
        }
        return effective
    }

    private static func collectLanes(
        _ options: OnlineCollectionOptions, native: NativeRuntime, catalogs: GroupCatalog, storage: TrajectoryStorage,
        policyID: String, batcher: PolicyBatcher
    ) async -> [[CapturedEpisode]] {
        await collectOnlineLanes(count: options.lanes, concurrency: options.lanes) { lane in
            await collectLane(lane, options: options, native: native, catalogs: catalogs,
                storage: storage, policyID: policyID, batcher: batcher)
        }
    }

    private static func collectLane(
        _ lane: Int, options: OnlineCollectionOptions, native: NativeRuntime,
        catalogs: GroupCatalog, storage: TrajectoryStorage, policyID: String, batcher: PolicyBatcher
    ) async -> [CapturedEpisode] {
        var worker: LaneWorker?
        var records: [CapturedEpisode] = []
        for (index, seed) in options.seeds.enumerated() {
            let episode = index + 1
            if case .memory(let budget) = storage, budget.rejectedReservations > 0 {
                let row = episodeRow(lane, episode: episode, seed: seed, file: nil,
                                     reused: false, planned: nil)
                records.append(CapturedEpisode(row: .object(failedEpisode(row,
                    OnlineCollectionError.invalid("trajectory memory budget already exhausted")))))
                continue
            }
            let file = storage.archiveFilename(lane: lane, episode: episode)
            let (captured, retained, runID) = await captureEpisode(
                lane: lane, episode: episode, seed: seed, file: file, worker: worker,
                retainOnCompletion: options.reuseEngineProcess && episode < options.seeds.count,
                options: options, native: native, catalogs: catalogs, storage: storage,
                policyID: policyID, batcher: batcher, planned: nil)
            await batcher.finish(runID: runID)
            worker = retained
            records.append(captured)
        }
        if let worker { await worker.process.transport.close() }
        return records
    }

    private static func episodeRow(
        _ lane: Int, episode: Int, seed: String, file: String?, reused: Bool,
        planned: (GrpoGroupPlan, GrpoGroupPlan.Slot)?
    ) -> [String: JSONValue] {
        var row: [String: JSONValue] = [
            "lane": number(lane), "episode": number(episode), "seed": .string(seed),
            "reuse_planned": .bool(reused)
        ]
        row["file"] = file.map(JSONValue.string)
        if let (plan, slot) = planned {
            row["run_id"] = .string(slot.runID)
            row["grpo_slot"] = plan.archiveSlot(slot).json
        }
        return row
    }

    private static func failedEpisode(_ row: [String: JSONValue], _ error: any Error) -> [String: JSONValue] {
        var row = row
        row["stop"] = .string("collection_failure")
        row["summary_missing"] = .bool(true)
        row["failed"] = .bool(true)
        row["failure"] = .string(describe(error))
        return row
    }

    private static func captureEpisode(
        lane: Int, episode: Int, seed: String, file: String?, worker: LaneWorker?, retainOnCompletion: Bool,
        options: OnlineCollectionOptions, native: NativeRuntime, catalogs: GroupCatalog, storage: TrajectoryStorage,
        policyID: String, batcher: PolicyBatcher, planned: (GrpoGroupPlan, GrpoGroupPlan.Slot)?
    ) async -> (CapturedEpisode, LaneWorker?, String) {
        let reused = worker?.reused ?? false
        let runID = planned?.1.runID ?? UUID().uuidString
        var row = episodeRow(lane, episode: episode, seed: seed, file: file,
                             reused: reused, planned: planned)
        var process = worker?.process
        var warm = reused
        var attemptBegan = false
        var retained: LaneWorker?
        var memoryRun: VerifiedLiveRun?
        while true {
            do {
                try Task.checkCancellation()
                let current = try process ?? LaneProcess(native: native, options: options, opportunisticTimings: planned != nil)
                process = current
                row["worker_id"] = .string(current.id.uuidString)
                await current.beginEpisode()
                attemptBegan = true
                let result = try await collectEpisode(
                    lane: lane, episode: episode, runID: runID, seed: seed, file: file, reused: warm, process: current,
                    retainOnCompletion: retainOnCompletion, options: options, native: native, catalogs: catalogs,
                    storage: storage, policyID: policyID, batcher: batcher, planned: planned)
                row.merge(result.row) { _, new in new }
                memoryRun = result.memoryRun
                if result.retained { retained = LaneWorker(process: current, reused: true) }
                break
            } catch let error as NativeStartFailure where error.mayRetryCold && warm {
                // Only this same-command proof guarantees that the original slot has not started.
                if let process {
                    let retirementStarted = ContinuousClock.now
                    let exit = await process.transport.retire()
                    let retiredWall = elapsed(since: retirementStarted)
                    let trace = await process.lastTrace
                    row["warm_start_failure"] = .object([
                        "worker_id": .string(process.id.uuidString), "error_code": .string("reuse_unavailable"),
                        "message": .string(error.detail), "reuse_reason": error.reuseReason.map(JSONValue.string) ?? .null,
                        "start_attempted": .bool(false), "command_sequence": trace["sequence"] ?? .null,
                        "start_round_trip_ms": trace["round_trip_ms"] ?? .null, "exit": exit,
                        "close_wall_ms": .number(retiredWall)
                    ])
                }
                process = nil
                warm = false
                attemptBegan = false
            } catch {
                if let process {
                    let started = attemptBegan ? await process.startedEpisode : false
                    let attempted = attemptBegan ? await process.attemptedStart : false
                    let readyMS = warm ? nil : await process.transport.launchToReady.map(milliseconds)
                    if let readyMS {
                        row["cold_process_ready"] = .bool(true)
                        row["ready_wall_ms"] = .number(readyMS)
                    }
                    row["reuse_started"] = .bool(warm && started)
                    row["cold_start_completed"] = .bool(!warm && started)
                    let verifiedInitialBoundary = attemptBegan ? await process.verifiedInitialReuseBoundary : false
                    let mayRetain = retainOnCompletion && verifiedInitialBoundary
                        && (try? native.checkFiles()) != nil
                    let keep = mayRetain ? await process.transport.isRunning : false
                    if keep { retained = LaneWorker(process: process, reused: true) }
                    let closingStarted = ContinuousClock.now
                    row["exit"] = keep ? .null : await process.transport.retire()
                    row["close_wall_ms"] = keep ? .number(0) : .number(elapsed(since: closingStarted))
                    row["worker_disposition"] = .string(keep ? "retained" : "retired")
                    row["worker_retirement_reason"] = keep ? nil : .string("bootstrap_failure")
                    if attempted && !started && (error as? NativeStartFailure)?.startUnknown != false {
                        row["start_outcome_unknown"] = .bool(true)
                    }
                }
                row = failedEpisode(row, error)
                break
            }
        }
        return (CapturedEpisode(row: .object(row), memoryRun: memoryRun), retained, runID)
    }

    private static func collectEpisode(
        lane: Int, episode: Int, runID: String, seed: String, file: String?, reused: Bool, process: LaneProcess,
        retainOnCompletion: Bool, options: OnlineCollectionOptions, native: NativeRuntime, catalogs: GroupCatalog,
        storage: TrajectoryStorage,
        policyID: String, batcher: PolicyBatcher, planned: (GrpoGroupPlan, GrpoGroupPlan.Slot)?
    ) async throws -> (row: [String: JSONValue], retained: Bool, memoryRun: VerifiedLiveRun?) {
        let bootstrapStart = ContinuousClock.now
        let ready = try await process.transport.ready()
        let readyMS = reused ? nil : await process.transport.launchToReady.map(milliseconds)
        guard ready["automatic_advance_version"] == .number(2) else {
            throw OnlineCollectionError.invalid("engine does not support automatic advance v2")
        }
        let supportsReuse = ready["run_reuse_version"] == .number(2) && ready["run_progress_scope"] == .string("per_run_v1")
        guard !reused || supportsReuse else {
            throw OnlineCollectionError.invalid("pooled worker lacks process reset and isolation capability")
        }
        await process.recordStartAttempt()
        let start = try await process.send(options.start(seed: seed, reused: reused))
        guard start["type"] == .string("decision") else {
            throw NativeStartFailure(frame: start, warm: reused)
        }
        await process.recordSuccessfulStart()
        let startTrace = await process.lastTrace
        let launch = try options.effectiveStart(requestedSeed: seed, nativeStart: start["run_start"])
        let catalogStart = ContinuousClock.now
        let catalog: DefinitionCatalog
        let boundRuntime: RuntimeIdentity
        if let existing = await process.catalog {
            catalog = existing
            boundRuntime = existing.runtimeIdentity
            try native.check(boundRuntime)
        } else {
            (catalog, boundRuntime) = try await catalogs.acquire(from: process)
            await process.reuseCatalog(catalog)
        }
        guard let profile = boundRuntime.progressProfile else {
            throw OnlineCollectionError.invalid("native runtime did not attest its progress profile")
        }
        let catalogMS = elapsed(since: catalogStart)
        let identity = try LiveArchiveIdentity(
            runID: runID, engineSHA256: boundRuntime.engineSHA256, gameSHA256: boundRuntime.gameSHA256,
            seed: launch.seed, character: launch.character, ascension: launch.ascension, actPool: options.actPool,
            locale: options.locale, progressProfile: profile, startup: reused ? .reusedProcess : .freshProcess,
            crystalCacheSHA256: native.crystalDigest, policyID: policyID,
            grpoSlot: planned.map { $0.0.archiveSlot($0.1) }
        )
        let publicationID = try identity.publicationID(catalogID: catalog.id)
        if let (plan, slot) = planned { try plan.check(identity, publicationID: publicationID, slot: slot) }
        let bindingStart = ContinuousClock.now
        let session = try GameSession(
            initialFrame: start, runID: identity.runID, catalogID: catalog.id,
            publicationID: publicationID, producerID: identity.engineSHA256,
            catalog: catalog, send: { try await process.send($0) }
        )
        await process.recordVerifiedInitialBoundary(reuseSupported: supportsReuse)
        let bindingMS = elapsed(since: bindingStart)
        let trajectory = try storage.open(output: options.output, filename: file)
        defer { trajectory.close() }
        var bootstrap: [String: JSONValue] = [
            "start": startTrace, "catalog_source": .string(reused ? "borrowed_from_same_process" : "verified_group_catalog"),
            "ready_ms": readyMS.map(JSONValue.number) ?? .null, "catalog_acquire_wall_ms": .number(catalogMS),
            "initial_binding_ms": .number(bindingMS)
        ]
        bootstrap["run_start"] = start["run_start"]
        if !reused {
            bootstrap["ready"] = ready
            bootstrap["preflight"] = await process.coldPreflight.map(JSONValue.array)
        }
        let bootstrapMS = elapsed(since: bootstrapStart)
        try trajectory.writeStart(identity: identity, initial: session.initial, bootstrap: .object(bootstrap))

        var stop = "budget"
        var failure: JSONValue?
        var attemptedSteps = 0
        var policyMS = 0.0
        let executionStart = ContinuousClock.now
        var commandBoundaryKnown = true
        var nativeInterruption: SessionInterruption?
        do {
            while attemptedSteps < options.decisionBudget {
                try Task.checkCancellation()
                guard let decision = await session.current, let space = decision.actions else { break }
                guard let input = await session.policyInput(), input.decision.ref == decision.ref else {
                    stop = "policy_failure"
                    failure = .string("policy history cannot represent the current decision")
                    break
                }
                if await session.canAdvance {
                    let lastSequence = await process.transport.sequence
                    commandBoundaryKnown = false
                    let advance = try await session.advance(
                        before: decision.ref, maxSteps: min(32, options.decisionBudget - attemptedSteps)
                    )
                    nativeInterruption = advance.interruption
                    commandBoundaryKnown = advance.interruption == nil
                    let sequence = await process.transport.sequence
                    if sequence > lastSequence {
                        try trajectory.recordAutomatic(
                            sequence: sequence, revision: decision.ref.revision,
                            steps: advance.steps.count, stop: advance.stop, responseType: advance.responseType
                        )
                    }
                    for (index, step) in advance.steps.enumerated() {
                        try trajectory.append(step, sequence: sequence, automaticIndex: index)
                    }
                    attemptedSteps += advance.steps.count
                    if let interruption = advance.interruption {
                        stop = "interrupted"
                        failure = .string(interruption.detail)
                        break
                    }
                    if let rejection = advance.rejection {
                        stop = "rejected"
                        failure = .string(rejection)
                        break
                    }
                    if advance.steps.last?.status == .terminal {
                        stop = "terminal"
                        break
                    }
                    if !advance.steps.isEmpty { continue }
                    guard advance.stop == "pending" else {
                        throw OnlineCollectionError.invalid("unexpected zero-step automatic boundary \(advance.stop)")
                    }
                }
                let choice: OnlineActionChoice
                let behavior: ArchiveBehavior?
                if space.hasChoice {
                    let beforeSelection = ContinuousClock.now
                    let rngSeed = planned?.1.seed(for: decision.ref.revision) ?? onlinePolicySeed(
                        base: options.policySeed, lane: lane, episode: episode, seed: seed,
                        revision: decision.ref.revision
                    )
                    do {
                        let receivedAt = planned != nil ? await process.lastReplyReceivedAt : nil
                        choice = try await batcher.choose(OnlinePolicyRequest(
                            input: input, randomSeed: rngSeed, replyReceivedAt: receivedAt))
                        guard space.root(for: choice.action) != nil else {
                            throw OnlineCollectionError.invalid("policy returned an illegal complete action")
                        }
                        behavior = try ArchiveBehavior(policyID: policyID, logProbability: choice.logProbability)
                    } catch {
                        stop = "policy_failure"
                        failure = .string(describe(error))
                        break
                    }
                    policyMS += elapsed(since: beforeSelection)
                } else {
                    var random = PolicyRandom(seed: 0)
                    choice = try OnlinePolicy.select(from: space, using: &random)
                    behavior = nil
                }
                try Task.checkCancellation()
                let step = await session.submit(.init(
                    before: decision.ref, requestID: UUID().uuidString, action: choice.action
                ))
                nativeInterruption = step.interruption
                commandBoundaryKnown = step.status != .interrupted
                let sequence = await process.transport.sequence
                try trajectory.append(step, sequence: sequence, behavior: step.substantive ? behavior : nil)
                attemptedSteps += 1
                if step.status != .advanced {
                    stop = step.status.rawValue
                    failure = (step.interruption?.detail ?? step.rejection?.detail).map(JSONValue.string)
                    break
                }
            }
        } catch {
            stop = "collection_failure"
            failure = .string(describe(error))
        }

        let issues = await session.collectionIssues
        trajectory.recordCollectionIssues(issues)
        let firstPolicyIssue = await session.firstPolicyIssue
        if let firstPolicyIssue { trajectory.recordCollectionIssues([firstPolicyIssue.code.rawValue]) }
        var runtimeIsCurrent = false
        if commandBoundaryKnown {
            do {
                try native.checkFiles()
                runtimeIsCurrent = true
            }
            catch { failure = .string(describe(error)) }
        }
        let (nativeTimings, missingTimings) = await process.episodeMetrics()
        let lastVerifiedNativeStep = await session.lastVerifiedNativeStep
        let collectionWallMS = elapsed(since: executionStart)
        let canReuse = retainOnCompletion && commandBoundaryKnown && runtimeIsCurrent && supportsReuse
        let retained = canReuse ? await process.transport.isRunning : false
        let closingStarted = ContinuousClock.now
        let exit: JSONValue
        if retained { exit = .null }
        else if commandBoundaryKnown && runtimeIsCurrent { exit = await process.transport.close() }
        else { exit = await process.transport.retire() }
        let closeWallMS = retained ? 0.0 : elapsed(since: closingStarted)
        let disposition = retained ? "retained" : commandBoundaryKnown && runtimeIsCurrent ? "cooperative" : "retired"
        let retirementReason = nativeInterruption?.code.rawValue
            ?? (commandBoundaryKnown ? (runtimeIsCurrent ? nil : "runtime_changed") : "unknown_native_boundary")
        var row: [String: JSONValue] = [
            "run_id": .string(identity.runID), "start_id": .string(identity.startID),
            "engine": .string(identity.engineSHA256), "game": .string(identity.gameSHA256),
            "rng_mode": .string(identity.rngMode), "rng_implementation": .string(identity.rngImplementation),
            "catalog_id": .string(catalog.id), "publication_id": .string(session.initial.publicationID),
            "stop": .string(stop), "failed": .bool(failure != nil || stop != "terminal" && !retained && !cleanExit(exit)),
            "failure": failure ?? .null, "exit": exit, "cold_process_ready": .bool(readyMS != nil),
            "cold_start_completed": .bool(!reused),
            "reuse_started": .bool(reused), "bootstrap_wall_ms": .number(bootstrapMS),
            "ready_wall_ms": readyMS.map(JSONValue.number) ?? .null, "start_round_trip_ms": startTrace["round_trip_ms"] ?? .null,
            "catalog_acquire_wall_ms": .number(catalogMS), "initial_binding_ms": .number(bindingMS),
            "collection_wall_ms": .number(collectionWallMS), "policy_wall_ms": .number(policyMS),
            "native_timing": nativeTimings, "missing_native_timings": number(missingTimings),
            "worker_disposition": .string(disposition), "close_wall_ms": .number(closeWallMS),
            "last_native_boundary_known": .bool(commandBoundaryKnown)
        ]
        row["worker_retirement_reason"] = retirementReason.map(JSONValue.string)
        row["last_verified_native_step"] = lastVerifiedNativeStep?.json
        row["native_interruption_code"] = nativeInterruption.map { .string($0.code.rawValue) }
        row["native_failure_diagnostic"] = nativeInterruption?.diagnostic
        var memoryRun: VerifiedLiveRun?
        do {
            let (summary, run, archiveBytes) = try trajectory.finalize(
                stop: stop, failure: failure, exit: exit, processRetained: retained,
                producer: native.producer, runProgressScope: ready["run_progress_scope"]?.stringValue,
                nativeInterruption: nativeInterruption)
            memoryRun = run
            row["archive_bytes"] = archiveBytes.map(number)
            for key in ["archive_prefix_sha256", "counts", "terminal_qualification", "training_qualification",
                        "native_progress", "verified_training_eligible_runs", "verified_training_eligible_decisions",
                        "memory_trajectory_bytes"] {
                row[key] = summary[key]
            }
        } catch {
            row = failedEpisode(row, error)
        }
        return (row, retained, memoryRun)
    }
}

private typealias EffectiveStart = (seed: String, character: String, ascension: Int)

private enum TrajectoryStorage: Sendable {
    case archive(GroupAssets)
    case memory(MemoryTrajectoryBudget)

    func archiveFilename(lane: Int, episode: Int) -> String? {
        if case .archive = self {
            return "lane-\(lane)" + (episode == 1 ? "" : "-run-\(episode)") + ".jsonl"
        }
        return nil
    }

    func open(output: URL, filename: String?) throws -> EpisodeTrajectory {
        switch self {
        case .archive(let assets):
            guard let filename else { throw OnlineCollectionError.invalid("diagnostic archive is missing its filename") }
            let store = try SharedAssetStore(readAsset: assets.read, writeAsset: assets.write)
            let handle = try newFile(output.appending(path: filename))
            return .archive(LiveArchiveWriter(assets: store) { try handle.write(contentsOf: $0) }, handle)
        case .memory(let budget):
            return .memory(MemoryTrajectory(budget: budget))
        }
    }
}

private enum EpisodeTrajectory {
    case archive(LiveArchiveWriter, FileHandle)
    case memory(MemoryTrajectory)

    func writeStart(identity: LiveArchiveIdentity, initial: DecisionSnapshot, bootstrap: JSONValue) throws {
        switch self {
        case .archive(let writer, _): try writer.writeStart(identity: identity, initial: initial, bootstrap: bootstrap)
        case .memory(let writer): try writer.writeStart(identity: identity, initial: initial, bootstrap: bootstrap)
        }
    }

    func recordAutomatic(sequence: Int, revision: Int, steps: Int, stop: String, responseType: String?) throws {
        switch self {
        case .archive(let writer, _):
            try writer.recordAutomatic(sequence: sequence, revision: revision, steps: steps, stop: stop, responseType: responseType)
        case .memory(let writer):
            try writer.recordAutomatic(sequence: sequence, revision: revision, steps: steps, stop: stop, responseType: responseType)
        }
    }

    func append(_ result: SessionResult, sequence: Int, automaticIndex: Int? = nil, behavior: ArchiveBehavior? = nil) throws {
        switch self {
        case .archive(let writer, _): try writer.append(result, sequence: sequence, automaticIndex: automaticIndex, behavior: behavior)
        case .memory(let writer): try writer.append(result, sequence: sequence, automaticIndex: automaticIndex, behavior: behavior)
        }
    }

    func recordCollectionIssues(_ issues: [String]) {
        switch self {
        case .archive(let writer, _): writer.recordCollectionIssues(issues)
        case .memory(let writer): writer.recordCollectionIssues(issues)
        }
    }

    func finalize(
        stop: String, failure: JSONValue?, exit: JSONValue, processRetained: Bool, producer: JSONValue?,
        runProgressScope: String?, nativeInterruption: SessionInterruption?
    ) throws -> (JSONValue, VerifiedLiveRun?, Int?) {
        switch self {
        case .archive(let writer, let handle):
            let summary = try writer.finalize(stop: stop, failure: failure, exit: exit, processRetained: processRetained,
                producer: producer, runProgressScope: runProgressScope, nativeInterruption: nativeInterruption)
            let bytes = try handle.offset()
            try handle.close()
            return (summary, nil, Int(clamping: bytes))
        case .memory(let writer):
            let result = try writer.finalize(stop: stop, failure: failure, producer: producer, runProgressScope: runProgressScope)
            return (result.summary, result.run, nil)
        }
    }

    func close() {
        if case .archive(_, let handle) = self { try? handle.close() }
    }
}

struct NativeStartFailure: LocalizedError {
    let detail: String
    let reuseReason: String?
    let mayRetryCold: Bool
    let startUnknown: Bool
    var errorDescription: String? { detail }

    init(frame: JSONValue, warm: Bool) {
        detail = frame["message"]?.nonemptyWireString ?? "expected initial native decision"
        reuseReason = frame["reuse_reason"]?.nonemptyWireString
        mayRetryCold = warm && frame["type"] == .string("error") && frame["error_kind"] == .string("fault")
            && frame["error_code"] == .string("reuse_unavailable") && frame["start_attempted"] == .bool(false)
        startUnknown = !mayRetryCold && !(frame["type"] == .string("error") && frame["error_kind"] == .string("rejection"))
    }
}

private struct PreflightWorkerUnavailable: LocalizedError {
    let detail: String
    var errorDescription: String? { detail }
}

private struct LaneWorker: Sendable {
    let process: LaneProcess
    let reused: Bool
}

private struct LaunchEnvironment: Equatable {
    let fork: URL
    let dotnet: URL
    let repository: URL
    let locale: String
    let actPool: String
    let timeout: TimeInterval

    init(_ options: OnlineCollectionOptions) {
        fork = options.fork
        dotnet = options.dotnet
        repository = options.repository
        locale = options.locale
        actPool = options.actPool
        timeout = options.timeout
    }
}

private extension OnlineCollectionOptions {
    var allValid: Bool {
        !seeds.isEmpty && seeds.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            && lanes > 0 && decisionBudget > 0 && !character.isEmpty && !locale.isEmpty
            && ["legacy_default", "standard_unlocked", "native_profile"].contains(actPool)
            && (ascension.map { (0...10).contains($0) } ?? true)
            && timeout.isFinite && timeout > 0 && batchSize > 0 && batchWaitMilliseconds >= 0
    }

    func start(seed: String, reused: Bool, command: String = "start_run") -> JSONValue {
        var fields: [String: JSONValue] = [
            "cmd": .string(command), "character": .string(character), "seed": .string(seed),
            "act_pool": .string(actPool), "lang": .string(locale), "rng_mode": .string(LiveArchiveIdentity.exactRNGMode)
        ]
        if let ascension { fields["ascension"] = number(ascension) }
        if reused { fields["reuse_process"] = .bool(true) }
        return .object(fields)
    }

    func effectiveStart(
        requestedSeed: String, nativeStart: JSONValue?
    ) throws -> EffectiveStart {
        let characterID = character.uppercased()
        let canonical = characterID.hasPrefix("CHARACTER.") ? characterID : "CHARACTER." + characterID
        guard nativeStart?["rng_mode"] == .string(LiveArchiveIdentity.exactRNGMode),
              nativeStart?["rng_implementation"] == .string(LiveArchiveIdentity.nativeRNGImplementation) else {
            throw OnlineCollectionError.invalid("native engine published a different RNG mode or implementation")
        }
        guard nativeStart?["act_pool"] == .string(actPool), let seed = nativeStart?["seed"]?.nonemptyWireString,
              nativeStart?["character"] == .string(canonical),
              let level = nativeStart?["ascension"]?.intValue, (0...10).contains(level) else {
            throw OnlineCollectionError.invalid("native engine did not publish its effective start")
        }
        guard actPool == "native_profile" || seed == requestedSeed && level == (ascension ?? 0) else {
            throw OnlineCollectionError.invalid("native engine started with a different seed or ascension")
        }
        return (seed, canonical, level)
    }
}

private struct NativeFile: Sendable, Equatable {
    let path: String
    private let device: Int32
    private let inode: UInt64
    let size: Int64
    private let modified: Int
    private let modifiedNanos: Int
    private let changed: Int
    private let changedNanos: Int

    init(_ url: URL) throws {
        path = url.standardizedFileURL.resolvingSymlinksInPath().path
        var info = stat()
        guard lstat(path, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else {
            throw OnlineCollectionError.invalid("could not verify native file at \(path)")
        }
        device = info.st_dev
        inode = info.st_ino
        size = info.st_size
        modified = info.st_mtimespec.tv_sec
        modifiedNanos = info.st_mtimespec.tv_nsec
        changed = info.st_ctimespec.tv_sec
        changedNanos = info.st_ctimespec.tv_nsec
    }

    func verifyUnchanged() throws {
        guard try NativeFile(URL(fileURLWithPath: path)) == self else {
            throw OnlineCollectionError.invalid("native file changed during collection at \(path)")
        }
    }

    func digest() throws -> String {
        let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
        defer { try? file.close() }
        var hash = SHA256()
        while let chunk = try file.read(upToCount: 1024 * 1024), !chunk.isEmpty { hash.update(data: chunk) }
        try verifyUnchanged()
        return archiveDigestHex(hash.finalize())
    }
}

private struct NativeRuntime: Sendable {
    private let host: NativeFile
    private let engine: NativeFile
    private let release: NativeFile
    private let game: NativeFile
    private let progress: NativeFile?
    private let progressDigest: String?
    private let crystal: NativeFile?
    private let engineDigest: String
    let crystalDigest: String?
    let environment: [String: String]

    var producer: JSONValue {
        .object([
            "producer": .string("local_fork_release_v1"), "game_build": .string(LiveArchiveIdentity.gameBuild),
            "game_sha256": .string(LiveArchiveIdentity.originalGameSHA256), "engine_sha256": .string(engineDigest)
        ])
    }

    var executable: URL { URL(fileURLWithPath: host.path) }
    var assembly: String { engine.path }

    init(_ options: OnlineCollectionOptions) throws {
        let suffix = "src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
        let manager = FileManager.default
        var environment = ProcessInfo.processInfo.environment
        let home = manager.homeDirectoryForCurrentUser
        let candidates = [
            options.repository.appending(path: ".local/runtime/dotnet/dotnet"),
            home.appending(path: ".dotnet/dotnet")
        ] + ["/usr/bin/dotnet", "/usr/share/dotnet/dotnet", "/usr/local/share/dotnet/dotnet",
             "/opt/homebrew/bin/dotnet", "/usr/local/bin/dotnet"].map { URL(fileURLWithPath: $0) }
        let nativeHost = try NativeFile(options.dotnet)
        guard candidates.contains(where: { (try? NativeFile($0)) == nativeHost }),
              manager.isExecutableFile(atPath: nativeHost.path) else {
            throw OnlineCollectionError.invalid("dotnet is outside the approved native runtime locations")
        }
        host = nativeHost
        engine = try NativeFile(options.fork.appending(path: suffix))
        release = try NativeFile(options.repository.appending(path: "vendor/sts2-cli/\(suffix)"))
        engineDigest = try engine.digest()
        let releaseDigest = engine == release ? engineDigest : try release.digest()
        guard releaseDigest == engineDigest else {
            throw OnlineCollectionError.invalid("running assembly differs from the local Swift collector Release build")
        }
        let lib = options.fork.appending(path: "lib")
        let saved = lib.appending(path: "sts2.dll.original")
        let installed = environment["STS2_GAME_DIR"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        let steamGame = installed.flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0).appending(path: "sts2.dll") }
        let paths = [saved] + (steamGame.map { [$0] } ?? []) + [lib.appending(path: "sts2.dll")]
        guard let gameURL = paths.first(where: { manager.fileExists(atPath: $0.path) }) else {
            throw OnlineCollectionError.invalid("could not locate the configured native game assembly")
        }
        game = try NativeFile(gameURL)
        guard try game.digest() == LiveArchiveIdentity.originalGameSHA256 else {
            throw OnlineCollectionError.invalid("native game assembly differs from the original game build")
        }
        var inputs: [String: NativeFile] = [:]
        for key in ["AUTOSPIRE_PROGRESS_FILE", "AUTOSPIRE_CRYSTAL_APPEARANCE"] {
            if let value = environment[key], !value.isEmpty {
                let file = try NativeFile(URL(fileURLWithPath: value))
                inputs[key] = file
                environment[key] = file.path
            }
        }
        progress = inputs["AUTOSPIRE_PROGRESS_FILE"]
        crystal = inputs["AUTOSPIRE_CRYSTAL_APPEARANCE"]
        progressDigest = try progress?.digest()
        crystalDigest = try crystal?.digest()
        environment["STS2_LIB"] = lib.path
        environment["AUTOSPIRE_COMMAND_TIMING"] = "1"
        self.environment = environment
    }

    func checkFiles() throws {
        try host.verifyUnchanged()
        try engine.verifyUnchanged()
        if release != engine { try release.verifyUnchanged() }
        try game.verifyUnchanged()
        try progress?.verifyUnchanged()
        try crystal?.verifyUnchanged()
    }

    func check(_ identity: RuntimeIdentity) throws {
        try checkFiles()
        guard let headlessPath = identity.value["headless"]?["path"]?.nonemptyWireString,
              let gamePath = identity.value["game"]?["path"]?.nonemptyWireString,
              try NativeFile(URL(fileURLWithPath: headlessPath)) == engine,
              try NativeFile(URL(fileURLWithPath: gamePath)) == game,
              identity.engineSHA256 == engineDigest, identity.gameSHA256 == LiveArchiveIdentity.originalGameSHA256
        else { throw OnlineCollectionError.invalid("native channel did not attest the launched assemblies") }
        let expectedProfile: JSONValue
        if let progressDigest {
            expectedProfile = .object(["source": .string("native_progress_copy"), "sha256": .string(progressDigest)])
        } else {
            expectedProfile = .object(["source": .string("isolated_default")])
        }
        guard identity.progressProfile == expectedProfile else {
            throw OnlineCollectionError.invalid("native channel did not attest the requested progress profile")
        }
    }
}

private actor LaneProcess {
    private struct TimingCommand {
        let name: JSONValue
        let responseType: JSONValue
        let bytes: Int
    }

    nonisolated let transport: EngineTransport
    nonisolated let id = UUID()
    private(set) var catalog: DefinitionCatalog?
    private(set) var lastTrace: JSONValue = .null
    private(set) var lastReplyReceivedAt: ContinuousClock.Instant?
    private(set) var coldPreflight: [JSONValue]?
    private(set) var startedEpisode = false
    private(set) var attemptedStart = false
    private(set) var verifiedInitialReuseBoundary = false
    private let opportunisticTimings: Bool
    private var missingTimings = 0
    private var pendingTimings: [Int: TimingCommand] = [:]
    private var metrics: [String: (count: Int, sum: Double, max: Double)] = [:]

    init(native: NativeRuntime, options: OnlineCollectionOptions, opportunisticTimings: Bool = false) throws {
        try native.checkFiles()
        self.opportunisticTimings = opportunisticTimings
        transport = try EngineTransport(
            executable: native.executable, arguments: [native.assembly, "--protobuf"], currentDirectory: options.fork,
            environment: native.environment, timeout: .seconds(options.timeout)
        )
    }

    func reuseCatalog(_ catalog: DefinitionCatalog) { self.catalog = catalog }

    func recordSuccessfulStart() { startedEpisode = true }
    func recordStartAttempt() { attemptedStart = true }
    func recordVerifiedInitialBoundary(reuseSupported: Bool) { verifiedInitialReuseBoundary = reuseSupported }

    func recordColdPreflight(_ startProbe: JSONValue) {
        coldPreflight = [startProbe, lastTrace]
    }

    func send(_ command: JSONValue) async throws -> JSONValue {
        let start = ContinuousClock.now
        let data = try await transport.sendRaw(command)
        let receivedAt = ContinuousClock.now
        let roundTrip = milliseconds(start.duration(to: receivedAt))
        let response = try EngineTransport.decodeReply(data)
        record("response_decode_ms", milliseconds(receivedAt.duration(to: .now)))
        let responseType = response["type"]
        if responseType == .string("decision") || responseType == .string("advance_result") {
            lastReplyReceivedAt = receivedAt
        }
        await trace(command: command, responseType: responseType,
                    bytes: EngineTransport.framedByteCount(payloadByteCount: data.count), roundTrip: roundTrip)
        return response
    }

    func loadCatalog(sources: CatalogSources) async throws -> DefinitionCatalog {
        let command: JSONValue = .object(["cmd": .string("autospire_static_catalog")])
        let start = ContinuousClock.now
        let data = try await transport.sendRaw(command)
        let roundTrip = elapsed(since: start)
        let response = try EngineTransport.decodeReply(data)
        let catalog = try DefinitionCatalog(nativeResponse: response, sourceID: sha256Hex(data), sources: sources,
                                            gameSHA256: LiveArchiveIdentity.originalGameSHA256)
        await trace(command: command, responseType: .string("static_catalog"),
                    bytes: EngineTransport.framedByteCount(payloadByteCount: data.count), roundTrip: roundTrip)
        return catalog
    }

    func loadIdentity() async throws -> RuntimeIdentity {
        let frame = try await send(.object(["cmd": .string("autospire_runtime_identity")]))
        guard frame["type"] == .string("runtime_identity"), let body = frame["runtime_identity"] else {
            throw OnlineCollectionError.invalid("expected native runtime identity")
        }
        return try RuntimeIdentity(body)
    }

    func beginEpisode() {
        startedEpisode = false
        attemptedStart = false
        verifiedInitialReuseBoundary = false
        metrics.removeAll(keepingCapacity: true)
        pendingTimings.removeAll(keepingCapacity: true)
        missingTimings = 0
    }

    func episodeMetrics() async -> (JSONValue, Int) {
        if opportunisticTimings { _ = await collectAvailableTimings() }
        let records = JSONValue.object(metrics.mapValues {
            .object(["count": number($0.count), "sum_ms": .number($0.sum), "max_ms": .number($0.max)])
        })
        return (records, missingTimings + pendingTimings.count)
    }

    private func trace(command: JSONValue, responseType: JSONValue?, bytes: Int, roundTrip: Double) async {
        let sequence = await transport.sequence
        let name = command["cmd"] ?? .null
        let type = responseType ?? .null
        record("round_trip_ms", roundTrip)
        var fields: [String: JSONValue] = [
            "command": name, "sequence": number(sequence), "response_type": type,
            "response_bytes": number(bytes), "round_trip_ms": .number(roundTrip)
        ]
        let details = TimingCommand(name: name, responseType: type, bytes: bytes)
        if opportunisticTimings {
            // Late diagnostics can fill a recent metric without delaying the next command.
            if pendingTimings.removeValue(forKey: sequence - 64) != nil { missingTimings += 1 }
            pendingTimings[sequence] = details
            let timings = await collectAvailableTimings()
            fields["native"] = timings[sequence]
        } else if let timing = try? await transport.nativeTiming(for: sequence, timeout: .milliseconds(250)),
                  recordTiming(timing, for: details) {
            fields["native"] = timing
        } else {
            missingTimings += 1
        }
        lastTrace = .object(fields)
    }

    private func collectAvailableTimings() async -> [Int: JSONValue] {
        let available = await transport.takeAvailableNativeTimings()
        var matched: [Int: JSONValue] = [:]
        for (sequence, timing) in available {
            guard let details = pendingTimings.removeValue(forKey: sequence) else { continue }
            if recordTiming(timing, for: details) { matched[sequence] = timing }
            else { missingTimings += 1 }
        }
        return matched
    }

    private func recordTiming(_ timing: JSONValue, for details: TimingCommand) -> Bool {
        guard timing["command"] == details.name, timing["response_type"] == details.responseType,
              timing["response_bytes"] == number(details.bytes) else { return false }
        for key in [
            "parse_ms", "handler_including_display_ms", "observation_extension_ms",
            "response_preparation_ms", "encoding_and_serialization_ms", "stdout_write_ms",
            "startup_initialization_ms", "startup_cleanup_ms"
        ] {
            if case let .number(milliseconds) = timing[key] { record(key, milliseconds) }
        }
        return true
    }

    private func record(_ key: String, _ milliseconds: Double) {
        let current = metrics[key] ?? (0, 0, 0)
        metrics[key] = (current.count + 1, current.sum + milliseconds, max(current.max, milliseconds))
    }
}

private actor GroupCatalog {
    private let archiveOutput: URL?
    private let sources: CatalogSources
    private let runtime: NativeRuntime
    private var pending: (id: UUID, task: Task<DefinitionCatalog, any Error>)?
    private(set) var reference: JSONValue = .null
    private var catalog: DefinitionCatalog?

    init(sources: CatalogSources, runtime: NativeRuntime, archiveOutput: URL? = nil) {
        self.archiveOutput = archiveOutput
        self.sources = sources
        self.runtime = runtime
    }

    func install(_ value: DefinitionCatalog) throws {
        if let archiveOutput {
            let filename = LiveArchiveIdentity.catalogFilename
            let bytes = try JSONEncoder().encode(value.catalog)
            try bytes.write(to: archiveOutput.appending(path: filename), options: .withoutOverwriting)
            reference = .object(["file": .string(filename), "id": .string(value.id), "bytes": number(bytes.count)])
        } else {
            reference = .object(["id": .string(value.id)])
        }
        catalog = value
    }

    func acquire(from process: LaneProcess) async throws -> (DefinitionCatalog, RuntimeIdentity) {
        while catalog == nil {
            if let pending {
                do {
                    _ = try await pending.task.value
                } catch {
                    if self.pending?.id == pending.id { self.pending = nil }
                }
            } else {
                let id = UUID()
                let task = Task {
                    let value = try await process.loadCatalog(sources: sources)
                    try runtime.check(value.runtimeIdentity)
                    try install(value)
                    return value
                }
                pending = (id, task)
                do {
                    let value = try await task.value
                    if pending?.id == id { pending = nil }
                    return (value, value.runtimeIdentity)
                } catch {
                    if pending?.id == id { pending = nil }
                    throw error
                }
            }
        }
        guard let catalog else { throw OnlineCollectionError.invalid("shared catalog is unavailable") }
        let identity = try await process.loadIdentity()
        try runtime.check(identity)
        guard identity.engineSHA256 == catalog.runtimeIdentity.engineSHA256,
              identity.gameSHA256 == catalog.runtimeIdentity.gameSHA256,
              identity.progressProfile == catalog.runtimeIdentity.progressProfile else {
            throw OnlineCollectionError.invalid("lane runtime differs from the shared catalog publisher")
        }
        return (catalog, identity)
    }
}

/// One durable block per content ID. Lanes keep only their ordinary bounded working caches.
final class GroupAssets: @unchecked Sendable {
    private struct Location {
        let offset: UInt64
        let length: Int
    }

    private let lock = NSLock()
    private let writer: FileHandle
    private let reader: FileHandle
    private var index: [String: Location] = [:]
    private var bytes: UInt64 = 0
    private var failure: String?

    init(file: URL) throws {
        writer = try newFile(file)
        reader = try FileHandle(forReadingFrom: file)
    }

    func read(_ id: String) throws -> SharedAsset? {
        guard let location = lock.withLock({ index[id] }) else { return nil }
        var data = Data(count: location.length)
        // Locations are published after a successful append. Positional reads and decoding do not
        // share the writer's lock or mutate the reader's file offset. The group owns both handles.
        try data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            var read = 0
            while read < location.length {
                let count = pread(reader.fileDescriptor, bytes.baseAddress!.advanced(by: read),
                    location.length - read, off_t(location.offset) + off_t(read))
                guard count != 0 else { throw OnlineCollectionError.invalid("shared archive asset is truncated") }
                if count < 0 {
                    if errno == EINTR { continue }
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                read += count
            }
        }
        return try JSONDecoder().decode(SharedAsset.self, from: data)
    }

    func write(_ asset: SharedAsset) throws {
        try lock.withLock {
            if let failure { throw OnlineCollectionError.invalid(failure) }
            guard index[asset.id] == nil else { return }
            do {
                var data = try JSONEncoder().encode(asset)
                let length = data.count
                data.append(0x0A)
                try writer.write(contentsOf: data)
                index[asset.id] = Location(offset: bytes, length: length)
                bytes += UInt64(data.count)
            } catch {
                let detail = describe(error)
                failure = detail
                throw error
            }
        }
    }

    func close() throws {
        try writer.close()
        try reader.close()
    }

    var statistics: JSONValue {
        lock.withLock {
            .object([
                "file": .string(LiveArchiveIdentity.assetsFilename), "count": number(index.count),
                "bytes": .number(Double(bytes)), "write_failure": failure.map(JSONValue.string) ?? .null
            ])
        }
    }
}

/// Schedule each original lane once and return its result in lane order.
func collectOnlineLanes<Episode: Sendable>(
    count: Int, concurrency: Int, collect: @escaping @Sendable (Int) async -> [Episode]
) async -> [[Episode]] {
    await withTaskGroup(of: (Int, [Episode]).self) { tasks in
        let initialCount = min(count, concurrency)
        for lane in 1...initialCount {
            tasks.addTask { (lane, await collect(lane)) }
        }
        var results = Array(repeating: [Episode](), count: count)
        var remaining = (1...count).dropFirst(initialCount).makeIterator()
        while let (lane, episodes) = await tasks.next() {
            results[lane - 1] = episodes
            if let next = remaining.next() {
                tasks.addTask { (next, await collect(next)) }
            }
        }
        return results
    }
}

private func trajectoryMemoryStatistics(_ budget: MemoryTrajectoryBudget) -> JSONValue {
    .object([
        "budget_bytes": number(budget.limit),
        "peak_estimated_bytes": number(budget.peakBytes),
        "rejected_reservations": number(budget.rejectedReservations),
    ])
}

private func makeManifest(
    lanes: [[JSONValue]], options: OnlineCollectionOptions, policy: OnlinePolicy, assetStats: JSONValue? = nil,
    catalog: JSONValue, batching: PolicyBatcher.Statistics, readbacks: (calls: Int, elapsed: Duration)?, wall: Double,
    rolloutConcurrency: Int? = nil, preflightMilliseconds: Double? = nil, preflightWorkerFailure: String? = nil,
    grpo: JSONValue? = nil, grpoPipeline: JSONValue? = nil, trajectoryMemory: JSONValue? = nil
) -> JSONValue {
    let rows = lanes.flatMap { $0 }
    let reported = rows.filter { $0["summary_missing"] != .bool(true) }
    let failureCount = rows.filter { $0["failed"] == .bool(true) }.count
    let warmStartFailures = rows.compactMap { $0["warm_start_failure"] }
    let nativeUnknown = rows.filter {
        $0["start_outcome_unknown"] == .bool(true) || $0["native_interruption_code"] == .string("result_unconfirmed")
    }
    var retirementReasons: [String: Int] = [:]
    for row in rows {
        if let reason = row["worker_retirement_reason"]?.stringValue {
            retirementReasons[reason, default: 0] += 1
        }
    }
    if !warmStartFailures.isEmpty { retirementReasons["reuse_unavailable"] = warmStartFailures.count }
    if preflightWorkerFailure != nil { retirementReasons["preflight_failure", default: 0] += 1 }
    var counts: [String: Int] = [:]
    var qualifiedRuns = 0
    var qualifiedDecisions = 0
    for row in reported {
        for (key, value) in row["counts"]?.objectValue ?? [:] {
            counts[key, default: 0] += value.intValue ?? 0
        }
        qualifiedRuns += row["verified_training_eligible_runs"]?.intValue ?? 0
        qualifiedDecisions += row["verified_training_eligible_decisions"]?.intValue ?? 0
    }
    var manifest: [String: JSONValue] = [
        "type": .string("online_group_summary"),
        "rng_mode": .string(LiveArchiveIdentity.exactRNGMode),
        "rng_implementation": .string(LiveArchiveIdentity.nativeRNGImplementation),
        "failed": .bool(failureCount > 0 || assetStats?["write_failure"]?.stringValue != nil),
        "requested_lanes": number(options.lanes),
        "seed": .string(options.seeds[0]), "seeds": .array(options.seeds.map(JSONValue.string)),
        "per_lane_submission_cap": number(options.decisionBudget),
        "planned_episodes": number(rows.count), "reported_episodes": number(reported.count),
        "failed_episodes": number(failureCount), "episodes_without_summary": number(rows.count - reported.count),
        "cold_processes_ready": number(rows.filter { $0["cold_process_ready"] == .bool(true) }.count),
        "reused_starts": number(rows.filter { $0["reuse_started"] == .bool(true) }.count),
        "warm_start_failures": number(warmStartFailures.count),
        "cold_fallback_starts": number(rows.filter {
            $0["warm_start_failure"] != nil && $0["cold_start_completed"] == .bool(true)
        }.count),
        "unknown_native_outcomes": number(nativeUnknown.count),
        "worker_retirements": .object(retirementReasons.mapValues(number)),
        "close_wall_ms": .number(rows.reduce(0) { $0 + ($1["close_wall_ms"]?.numberValue ?? 0) }
            + warmStartFailures.reduce(0) { $0 + ($1["close_wall_ms"]?.numberValue ?? 0) }),
        "counts": .object(counts.mapValues(number)), "wall_ms": .number(wall),
        "trusted_substantive_decisions_per_second": .number(wall > 0 ? Double(counts["substantive"] ?? 0) * 1000 / wall : 0),
        "model": .object(["policy_id": .string(policy.id), "history_schema": .string(LiveArchiveIdentity.historySchema)]),
        "verified_training_target": .string(LiveArchiveIdentity.scoreTarget),
        "verified_training_eligible_runs": number(qualifiedRuns),
        "verified_training_eligible_decisions": number(qualifiedDecisions),
        "catalog": catalog,
        "batching": .object([
            "calls": number(batching.calls), "rows": number(batching.rows), "max_batch": number(batching.largest),
            "configured_cap": number(options.batchSize), "wait_ms": number(options.batchWaitMilliseconds),
            "batch_widths": .object(batching.batchWidths.mapValues(number)),
            "queue_wait_total_ms": .number(milliseconds(batching.queueWait)),
            "queue_wait_max_ms": .number(milliseconds(batching.maxQueueWait)),
            "preparation_calls": number(batching.preparationCalls),
            "preparation_wait_total_ms": .number(milliseconds(batching.preparationWait)),
            "preparation_service_ms": .number(milliseconds(batching.preparationElapsed)),
            "reply_to_input_samples": number(batching.replyToInputCount),
            "reply_to_input_p50_ms": batching.replyToInputP50.map { .number(milliseconds($0)) } ?? .null,
            "reply_to_input_p95_ms": batching.replyToInputP95.map { .number(milliseconds($0)) } ?? .null,
            "peak_preparation_workers": number(batching.peakPreparations),
            "peak_in_flight": number(batching.peakInFlight),
            "peak_ready": number(batching.peakReady),
            "peak_prepared_bytes": number(batching.peakPreparedBytes),
            "peak_admitted_prepared_bytes": number(batching.peakAdmittedPreparedBytes),
            "peak_reserved_preparation_bytes": number(batching.peakReservedBytes),
            "ready_wait_total_ms": .number(milliseconds(batching.readyWait)),
            "device_service_ms": .number(milliseconds(batching.deviceElapsed)),
            "response_p50_ms": batching.responseP50.map { .number(milliseconds($0)) } ?? .null,
            "response_p95_ms": batching.responseP95.map { .number(milliseconds($0)) } ?? .null,
            "work_total": number(batching.workTotal),
            "peak_batch_work": number(batching.peakBatchWork),
            "oversize_batches": number(batching.oversizeBatches),
            "readback_calls": readbacks.map { number($0.calls) } ?? .null,
            "evaluation_and_readback_ms": readbacks.map { .number(milliseconds($0.elapsed)) } ?? .null,
        ]),
        "lanes": .array(lanes.enumerated().map { index, rows in
            if rows.count == 1 { return rows[0] }
            return .object(["lane": number(index + 1), "episodes": .array(rows)])
        })
    ]
    manifest["assets"] = assetStats
    manifest["rollout_concurrency"] = rolloutConcurrency.map(number)
    manifest["preflight_wall_ms"] = preflightMilliseconds.map(JSONValue.number)
    manifest["preflight_worker_failure"] = preflightWorkerFailure.map(JSONValue.string)
    manifest["grpo"] = grpo
    manifest["grpo_pipeline"] = grpoPipeline
    if let trajectoryMemory {
        manifest["trajectory_memory"] = trajectoryMemory
    }
    return .object(manifest)
}

private func grpoSummary(
    plan: GrpoGroupPlan, group: GrpoGroup?, slots: [GrpoSlotReport]
) -> JSONValue {
    var failures: [String: Int] = [:]
    for slot in slots {
        if let code = slot.failureCode {
            let reason = code == "collection_failure" && slot.stop != "terminal" ? slot.stop : code
            failures[reason, default: 0] += 1
        }
    }
    return .object([
        "attempted_groups": .number(1), "complete_groups": .number(group == nil ? 0 : 1),
        "plan_id": .string(plan.planID),
        "score_target": .string(plan.scoreTarget.rawValue),
        "victories": number(slots.filter { $0.outcome?.result == "victory" }.count),
        "defeats": number(slots.filter { $0.outcome?.result == "defeat" }.count),
        "failures": .object(failures.mapValues(number)), "slots": .array(slots.map(\.json)),
        "group": group?.json ?? .null,
    ])
}

private func writeManifest(_ manifest: JSONValue, output: URL) throws {
    let bytes = try JSONEncoder().encode(manifest)
    try bytes.write(to: output.appending(path: "summary.json"), options: .atomic)
}

private func newFile(_ url: URL) throws -> FileHandle {
    let descriptor = open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
    guard descriptor >= 0 else {
        let detail = String(cString: strerror(errno))
        throw OnlineCollectionError.invalid("could not create \(url.lastPathComponent) (\(detail))")
    }
    return FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
}

private func number(_ value: Int) -> JSONValue { .number(Double(value)) }

private func elapsed(since start: ContinuousClock.Instant) -> Double {
    milliseconds(start.duration(to: .now))
}

func milliseconds(_ duration: Duration) -> Double {
    let components = duration.components
    return Double(components.seconds) * 1_000 + Double(components.attoseconds) / 1_000_000_000_000_000
}

private func cleanExit(_ value: JSONValue) -> Bool {
    value["code"] == .number(0) && value["signal"] == .null
}

private func describe(_ error: any Error) -> String { (error as? any LocalizedError)?.errorDescription ?? String(describing: error) }

func onlinePolicySeed(base: UInt64, lane: Int, episode: Int, seed: String, revision: Int) -> UInt64 {
    let digest = SHA256.hash(data: Data("\(base):\(lane):\(episode):\(revision):\(seed)".utf8))
    return digest.prefix(8).reduce(0) { ($0 << 8) | UInt64($1) }
}
