import Foundation

public struct OnlineActionChoice: Sendable {
    public let action: CompleteAction
    public let logProbability: Double

    public init(action: CompleteAction, logProbability: Double) {
        self.action = action
        self.logProbability = logProbability
    }
}

public struct OnlinePolicyRequest: Sendable {
    public let input: PolicyInput
    public let randomSeed: UInt64
    package let recordedAction: CompleteAction?
    let replyReceivedAt: ContinuousClock.Instant?

    public init(input: PolicyInput, randomSeed: UInt64) {
        self.init(input: input, randomSeed: randomSeed, replyReceivedAt: nil)
    }

    init(input: PolicyInput, randomSeed: UInt64, replyReceivedAt: ContinuousClock.Instant?) {
        self.input = input
        self.randomSeed = randomSeed
        self.replyReceivedAt = replyReceivedAt
        recordedAction = nil
    }

    package init(input: PolicyInput, evaluating action: CompleteAction) {
        self.input = input
        randomSeed = 0
        recordedAction = action
        replyReceivedAt = nil
    }
}

public struct OnlinePolicyScheduling: Sendable {
    public let preparationWorkers: Int
    public let batchWorkLimit: Int
    public let maxInFlightRequests: Int
    public let maxPreparedBytes: Int
    public let historyCacheBytes: Int

    public init(
        preparationWorkers: Int = 2, batchWorkLimit: Int = 65_536, maxInFlightRequests: Int = 16,
        maxPreparedBytes: Int = 64 * 1024 * 1024, historyCacheBytes: Int = 0
    ) {
        precondition(preparationWorkers >= 0 && batchWorkLimit > 0 && maxInFlightRequests > 0)
        precondition(maxPreparedBytes > 0 && historyCacheBytes >= 0)
        self.preparationWorkers = preparationWorkers
        self.batchWorkLimit = batchWorkLimit
        self.maxInFlightRequests = maxInFlightRequests
        self.maxPreparedBytes = maxPreparedBytes
        self.historyCacheBytes = historyCacheBytes
    }
}

package struct OnlinePreparedRequest: Sendable {
    package let payload: any Sendable
    let work: Int
    let attentionPairs: Int
    let bytes: Int

    package init(payload: any Sendable, work: Int, bytes: Int, attentionPairs: Int = 0) {
        self.payload = payload
        self.work = work
        self.attentionPairs = attentionPairs
        self.bytes = bytes
    }
}

public struct OnlinePolicy: Sendable {
    public typealias Choose = @Sendable (OnlinePolicyRequest) async throws -> OnlineActionChoice
    public typealias ChooseBatch = @Sendable ([OnlinePolicyRequest]) async throws -> [Result<OnlineActionChoice, any Error>]
    public typealias RunFinished = @Sendable (String) async -> Void
    public typealias ReadbackStatistics = @Sendable () async -> (calls: Int, elapsed: Duration)

    package struct Pipeline: Sendable {
        let scheduling: OnlinePolicyScheduling
        let estimateBytes: @Sendable (OnlinePolicyRequest) -> Int
        let prepare: @Sendable (OnlinePolicyRequest) async throws -> OnlinePreparedRequest
        let execute: @Sendable ([OnlinePreparedRequest]) async throws -> [Result<OnlineActionChoice, any Error>]

        package init(
            scheduling: OnlinePolicyScheduling,
            estimateBytes: @escaping @Sendable (OnlinePolicyRequest) -> Int = { _ in 0 },
            prepare: @escaping @Sendable (OnlinePolicyRequest) async throws -> OnlinePreparedRequest,
            execute: @escaping @Sendable ([OnlinePreparedRequest]) async throws -> [Result<OnlineActionChoice, any Error>]
        ) {
            self.scheduling = scheduling
            self.estimateBytes = estimateBytes
            self.prepare = prepare
            self.execute = execute
        }
    }

    public let id: String
    let choose: Choose
    let chooseBatch: ChooseBatch?
    let runFinished: RunFinished?
    let takeReadbackStatistics: ReadbackStatistics?
    let pipeline: Pipeline?

    public init(
        id: String, choose: @escaping Choose, chooseBatch: ChooseBatch? = nil, runFinished: RunFinished? = nil,
        takeReadbackStatistics: ReadbackStatistics? = nil
    ) {
        self.init(id: id, choose: choose, chooseBatch: chooseBatch, runFinished: runFinished,
            takeReadbackStatistics: takeReadbackStatistics, pipeline: nil)
    }

    package init(
        id: String, choose: @escaping Choose, chooseBatch: ChooseBatch?, runFinished: RunFinished?,
        takeReadbackStatistics: ReadbackStatistics?, pipeline: Pipeline?
    ) {
        self.id = id
        self.choose = choose
        self.chooseBatch = chooseBatch
        self.runFinished = runFinished
        self.takeReadbackStatistics = takeReadbackStatistics
        self.pipeline = pipeline
    }

    public static let diagnostic = Self(id: "swift-diagnostic-uniform-root-prefix-v1", choose: { request in
        guard let space = request.input.decision.actions else {
            throw OnlineCollectionError.invalid("diagnostic policy received a terminal decision")
        }
        var rng = PolicyRandom(seed: request.randomSeed)
        return try select(from: space, using: &rng)
    })

    static func select(from space: ActionSpace, using rng: inout PolicyRandom) throws -> OnlineActionChoice {
        guard !space.roots.isEmpty else { throw OnlineCollectionError.invalid("empty action domain") }
        var logProbability = 0.0
        func choose<T>(_ values: [T]) -> T {
            if values.count == 1 { return values[0] }
            logProbability -= log(Double(values.count))
            return values[Int.random(in: values.indices, using: &rng)]
        }
        let root = choose(space.roots)
        if case let .finite(action) = root {
            return OnlineActionChoice(action: action, logProbability: logProbability)
        }
        var prefix = root.prefix
        while true {
            switch space.inspect(root: root, prefix: prefix) {
            case let .complete(action):
                guard space.root(for: action) == root else {
                    throw OnlineCollectionError.invalid("completed prefix escaped its canonical action root")
                }
                return OnlineActionChoice(action: action, logProbability: logProbability)
            case let .branch(tokens) where !tokens.isEmpty:
                prefix.append(choose(tokens))
            default:
                throw OnlineCollectionError.invalid("action root has no legal completion")
            }
        }
    }
}

package struct PolicyRandom: RandomNumberGenerator {
    private var state: UInt64

    package init(seed: UInt64) { state = seed }

    package mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var value = state
        value = (value ^ (value >> 30)) &* 0xbf58476d1ce4e5b9
        value = (value ^ (value >> 27)) &* 0x94d049bb133111eb
        return value ^ (value >> 31)
    }
}

package actor PolicyBatcher {
    private typealias Choice = Result<OnlineActionChoice, any Error>
    private typealias ID = UInt64

    private struct Pending {
        let id: ID
        let request: OnlinePolicyRequest
        let enqueued: ContinuousClock.Instant
        let reservedBytes: Int
        var complete: (@Sendable (Choice) -> Void)?

        var runID: String { request.input.decision.ref.runID }
    }

    private struct Ready {
        let id: ID
        let prepared: OnlinePreparedRequest?
        let readyAt = ContinuousClock.now

        var work: Int { prepared?.work ?? 1 }
        var attentionPairs: Int { prepared?.attentionPairs ?? 0 }
        var bytes: Int { prepared?.bytes ?? 0 }
    }

    private struct LatencyHistogram: Sendable {
        // Four bounds per doubling, plus an overflow bucket.
        private static let bounds = (0..<65).map {
            Duration.microseconds(Int(250 * pow(2, Double($0) / 4)))
        }
        private var buckets = Array(repeating: 0, count: bounds.count + 1)
        private(set) var count = 0
        private var maximum = Duration.zero

        mutating func record(_ elapsed: Duration) {
            let bucket = Self.bounds.firstIndex { elapsed <= $0 } ?? Self.bounds.count
            buckets[bucket] += 1
            count += 1
            maximum = max(elapsed, maximum)
        }

        func percentile(_ percentile: Int) -> Duration? {
            guard count > 0 else { return nil }
            var rank = (count * percentile + 99) / 100
            for (index, count) in buckets.enumerated() {
                rank -= count
                if rank <= 0 { return index < Self.bounds.count ? Self.bounds[index] : maximum }
            }
            preconditionFailure("Policy latency histogram did not contain every recorded sample")
        }
    }

    struct Statistics: Sendable {
        private var response = LatencyHistogram()
        private var replyToInput = LatencyHistogram()

        var calls = 0
        var rows = 0
        var largest = 0
        var batchWidths: [String: Int] = [:]
        var queueWait = Duration.zero
        var maxQueueWait = Duration.zero
        var preparationCalls = 0
        var preparationWait = Duration.zero
        var preparationElapsed = Duration.zero
        var peakPreparations = 0
        var peakInFlight = 0
        var peakReady = 0
        var peakPreparedBytes = 0
        var peakAdmittedPreparedBytes = 0
        var peakReservedBytes = 0
        var preparationBudgetStalls = 0
        var readyWait = Duration.zero
        var deviceElapsed = Duration.zero
        var workTotal = 0
        var peakBatchWork = 0
        var oversizeBatches = 0

        var responseP50: Duration? { response.percentile(50) }
        var responseP95: Duration? { response.percentile(95) }
        var replyToInputCount: Int { replyToInput.count }
        var replyToInputP50: Duration? { replyToInput.percentile(50) }
        var replyToInputP95: Duration? { replyToInput.percentile(95) }

        mutating func recordResponse(_ elapsed: Duration) { response.record(elapsed) }
        mutating func recordReplyToInput(_ elapsed: Duration) { replyToInput.record(elapsed) }
    }

    private let policy: OnlinePolicy
    private let limit: Int
    private let wait: Duration
    private let scheduling: OnlinePolicyScheduling
    private let pipeline: OnlinePolicy.Pipeline?
    private var nextID: ID = 0
    private var rows: [ID: Pending] = [:]
    private var waiting: [ID] = []
    private var activeRuns: Set<String> = []
    private var preparing: [ID: Task<Void, Never>] = [:]
    private var reservedBytes = 0
    private var staged: [Ready] = []
    private var stagedBytes = 0
    private var ready: [Ready] = []
    private var preparedBytes = 0
    private var timer: Task<Void, Never>?
    private var running = false
    private var finishing: [String: [CheckedContinuation<Void, Never>]] = [:]
    private var drains: [String: CheckedContinuation<Void, Never>] = [:]
    private(set) var statistics = Statistics()

    package init(policy: OnlinePolicy, limit: Int, waitMilliseconds: Int) {
        self.policy = policy
        self.limit = policy.chooseBatch == nil ? 1 : max(limit, 1)
        wait = .milliseconds(waitMilliseconds)
        scheduling = policy.pipeline?.scheduling ?? OnlinePolicyScheduling(
            preparationWorkers: 0, maxInFlightRequests: self.limit)
        pipeline = scheduling.preparationWorkers > 0 ? policy.pipeline : nil
    }

    package nonisolated func choose(_ request: OnlinePolicyRequest) async throws -> OnlineActionChoice {
        try await choose(request, enqueued: .now)
    }

    private func choose(_ request: OnlinePolicyRequest, enqueued: ContinuousClock.Instant) async throws -> OnlineActionChoice {
        try Task.checkCancellation()
        let id = allocateID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                enqueue(id, request, at: enqueued) { continuation.resume(with: $0) }
                schedule()
            }
        } onCancel: {
            Task { await self.cancel([id]) }
        }
    }

    package func chooseBatch(_ requests: [OnlinePolicyRequest]) async -> [Result<OnlineActionChoice, any Error>] {
        guard !requests.isEmpty else { return [] }
        let enqueued = ContinuousClock.now
        let ids = requests.map { _ in allocateID() }
        let (stream, continuation) = AsyncStream.makeStream(of: (Int, Choice).self)
        return await withTaskCancellationHandler {
            var results = Array<Choice>(repeating: .failure(CancellationError()), count: requests.count)
            guard !Task.isCancelled else { return results }
            for (index, request) in requests.enumerated() {
                enqueue(ids[index], request, at: enqueued) { continuation.yield((index, $0)) }
            }
            schedule()
            var remaining = requests.count
            for await (index, result) in stream {
                results[index] = result
                remaining -= 1
                if remaining == 0 { break }
            }
            return results
        } onCancel: {
            Task { await self.cancel(ids) }
        }
    }

    package func finish(runID: String) async {
        if finishing[runID] != nil {
            await withCheckedContinuation { finishing[runID, default: []].append($0) }
            return
        }
        finishing[runID] = []
        cancel(rows.values.filter { $0.runID == runID }.map(\.id))
        if activeRuns.contains(runID) {
            await withCheckedContinuation { drains[runID] = $0 }
        }
        await policy.runFinished?(runID)
        let waiters = finishing.removeValue(forKey: runID) ?? []
        waiters.forEach { $0.resume() }
    }

    private func allocateID() -> ID {
        defer { nextID += 1 }
        return nextID
    }

    private func enqueue(
        _ id: ID, _ request: OnlinePolicyRequest, at enqueued: ContinuousClock.Instant,
        complete: @escaping @Sendable (Choice) -> Void
    ) {
        let row = Pending(id: id, request: request, enqueued: enqueued,
            reservedBytes: pipeline?.estimateBytes(request) ?? 0, complete: complete)
        guard finishing[row.runID] == nil else {
            respond(to: row, with: .failure(CancellationError()))
            return
        }
        rows[id] = row
        waiting.append(id)
    }

    private func cancel(_ ids: [ID]) {
        let cancelled = Set(ids)
        waiting.removeAll { id in
            guard cancelled.contains(id) else { return false }
            if let row = rows.removeValue(forKey: id) { respond(to: row, with: .failure(CancellationError())) }
            return true
        }
        ready.removeAll { item in
            guard cancelled.contains(item.id) else { return false }
            preparedBytes -= item.bytes
            complete(item.id, with: .failure(CancellationError()))
            return true
        }
        staged.removeAll { item in
            guard cancelled.contains(item.id) else { return false }
            stagedBytes -= item.bytes
            complete(item.id, with: .failure(CancellationError()))
            return true
        }
        for id in ids {
            if let row = rows[id] { respond(to: row, with: .failure(CancellationError())) }
            rows[id]?.complete = nil
            preparing[id]?.cancel()
        }
        resetTimer()
        schedule()
    }

    private func complete(_ id: ID, with result: Choice) {
        guard let row = rows.removeValue(forKey: id) else { return }
        activeRuns.remove(row.runID)
        respond(to: row, with: result)
        drains.removeValue(forKey: row.runID)?.resume()
    }

    private func respond(to row: Pending, with result: Choice) {
        guard let complete = row.complete else { return }
        statistics.recordResponse(row.enqueued.duration(to: .now))
        complete(result)
    }

    private func schedule() {
        admitReady()
        let admissionBlocked = admit()
        guard !running, let oldest = ready.first else { return }
        var width = 1
        var work = oldest.work
        var attentionPairs = oldest.attentionPairs
        var bytes = oldest.bytes
        while width < min(ready.count, limit) {
            let next = ready[width]
            guard next.work <= scheduling.batchWorkLimit - work,
                  next.attentionPairs <= Int(Int32.max) - attentionPairs else { break }
            work += next.work
            attentionPairs += next.attentionPairs
            bytes += next.bytes
            width += 1
        }
        let deadline = oldest.readyAt + wait
        if width == limit || width < ready.count || work >= scheduling.batchWorkLimit || !staged.isEmpty || admissionBlocked
            || preparedBytes >= scheduling.maxPreparedBytes || deadline <= .now {
            start(width: width, work: work, bytes: bytes)
        } else if timer == nil {
            timer = Task {
                do {
                    try await Task.sleep(until: deadline, clock: .continuous)
                    try Task.checkCancellation()
                    timer = nil
                    schedule()
                } catch is CancellationError {
                    // Replaced by the next oldest ready request.
                } catch {
                    preconditionFailure("continuous clock sleep failed: \(error)")
                }
            }
        }
    }

    private func admitReady() {
        // Prepared requests awaiting space retain their CPU worker slot. A single
        // oversized request can use the ready/device budget by itself.
        while let next = staged.first,
              preparedBytes == 0 || next.bytes <= scheduling.maxPreparedBytes - preparedBytes {
            staged.removeFirst()
            stagedBytes -= next.bytes
            preparedBytes += next.bytes
            ready.append(next)
            statistics.peakReady = max(statistics.peakReady, ready.count)
            statistics.peakAdmittedPreparedBytes = max(statistics.peakAdmittedPreparedBytes, preparedBytes)
        }
    }

    private func admit() -> Bool {
        let workerLimit = pipeline == nil ? scheduling.maxInFlightRequests : scheduling.preparationWorkers
        while activeRuns.count < scheduling.maxInFlightRequests, preparing.count + staged.count < workerLimit,
              let index = waiting.firstIndex(where: { !activeRuns.contains(rows[$0]!.runID) }) {
            let id = waiting[index]
            let row = rows[id]!
            let occupied = reservedBytes + stagedBytes + preparedBytes
            let fits = occupied < scheduling.maxPreparedBytes
                && row.reservedBytes <= scheduling.maxPreparedBytes - occupied
            let alone = occupied == 0 && preparing.isEmpty && ready.isEmpty && !running
            guard fits || alone else {
                statistics.preparationBudgetStalls += 1
                return true
            }
            waiting.remove(at: index)
            activeRuns.insert(row.runID)
            statistics.peakInFlight = max(statistics.peakInFlight, activeRuns.count)
            guard let pipeline else {
                ready.append(Ready(id: id, prepared: nil))
                statistics.peakReady = max(statistics.peakReady, ready.count)
                continue
            }
            reservedBytes += row.reservedBytes
            statistics.peakReservedBytes = max(statistics.peakReservedBytes, occupied + row.reservedBytes)
            statistics.preparationCalls += 1
            statistics.preparationWait += row.enqueued.duration(to: .now)
            let request = row.request
            preparing[id] = Task.detached {
                let started = ContinuousClock.now
                let result: Result<OnlinePreparedRequest, any Error>
                do {
                    try Task.checkCancellation()
                    result = .success(try await pipeline.prepare(request))
                } catch {
                    result = .failure(error)
                }
                let readyAt = ContinuousClock.now
                await self.didPrepare(id, result: result, elapsed: started.duration(to: readyAt),
                                      replyToInput: request.replyReceivedAt?.duration(to: readyAt))
            }
            statistics.peakPreparations = max(statistics.peakPreparations, preparing.count)
        }
        return false
    }

    private func didPrepare(_ id: ID, result: Result<OnlinePreparedRequest, any Error>, elapsed: Duration,
                            replyToInput: Duration?) {
        preparing.removeValue(forKey: id)
        reservedBytes -= rows[id]!.reservedBytes
        statistics.preparationElapsed += elapsed
        switch result {
        case .success(let prepared) where rows[id]?.complete != nil:
            if let replyToInput { statistics.recordReplyToInput(replyToInput) }
            stagedBytes += prepared.bytes
            statistics.peakPreparedBytes = max(statistics.peakPreparedBytes, preparedBytes + stagedBytes)
            staged.append(Ready(id: id, prepared: prepared))
        case .success:
            complete(id, with: .failure(CancellationError()))
        case .failure(let error):
            complete(id, with: .failure(error))
        }
        schedule()
    }

    private func resetTimer() {
        timer?.cancel()
        timer = nil
    }

    private func start(width: Int, work: Int, bytes: Int) {
        resetTimer()
        let batch = Array(ready.prefix(width))
        ready.removeFirst(width)
        running = true
        statistics.calls += 1
        statistics.rows += width
        statistics.largest = max(statistics.largest, width)
        statistics.batchWidths[String(width), default: 0] += 1
        statistics.workTotal += work
        statistics.peakBatchWork = max(statistics.peakBatchWork, work)
        if work > scheduling.batchWorkLimit || bytes > scheduling.maxPreparedBytes {
            statistics.oversizeBatches += 1
        }
        let started = ContinuousClock.now
        let requests = batch.map { rows[$0.id]!.request }
        for item in batch {
            let elapsed = rows[item.id]!.enqueued.duration(to: started)
            statistics.queueWait += elapsed
            statistics.maxQueueWait = max(statistics.maxQueueWait, elapsed)
            statistics.readyWait += item.readyAt.duration(to: started)
        }
        Task { await run(batch, requests: requests, bytes: bytes, started: started) }
    }

    private func run(
        _ batch: [Ready], requests: [OnlinePolicyRequest], bytes: Int, started: ContinuousClock.Instant
    ) async {
        do {
            let output: [Choice]
            if let pipeline {
                output = try await pipeline.execute(batch.map { $0.prepared! })
            } else if let chooseBatch = policy.chooseBatch, limit > 1 {
                output = try await chooseBatch(requests)
            } else {
                output = [.success(try await policy.choose(requests[0]))]
            }
            guard output.count == batch.count else {
                throw OnlineCollectionError.invalid("policy batch returned the wrong number of choices")
            }
            for (item, choice) in zip(batch, output) {
                complete(item.id, with: choice)
            }
        } catch {
            for item in batch { complete(item.id, with: .failure(error)) }
        }
        statistics.deviceElapsed += started.duration(to: .now)
        preparedBytes -= bytes
        running = false
        schedule()
    }
}
