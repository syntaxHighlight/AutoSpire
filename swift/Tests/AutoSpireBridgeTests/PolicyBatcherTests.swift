import Foundation
import Testing
@testable import AutoSpireBridge

struct PolicyBatcherTests {
    @Test func preparationOverlapsTheDeviceAndCancelledRunsDrainInOrder() async throws {
        let probe = PolicyPipelineProbe()
        let batcher = makeBatcher(probe, limit: 2, waitMilliseconds: 0,
            scheduling: OnlinePolicyScheduling(preparationWorkers: 2, maxInFlightRequests: 2))
        let first = try request(1, runID: "same")
        let lead = Task { try await batcher.choose(first) }
        defer { Task { await probe.releaseDevice() } }
        try #require(await eventually { await probe.deviceBatches == [[1]] })

        let queued = try [request(2, runID: "same"), request(3), request(4)]
        let followers = Task { await batcher.chooseBatch(queued) }
        try #require(await eventually { await probe.prepared.contains(3) })
        #expect(await probe.prepared == [1, 3])
        #expect(await probe.deviceBatches == [[1]])
        #expect(await batcher.statistics.peakInFlight == 2)

        lead.cancel()
        await #expect(throws: CancellationError.self) { try await lead.value }
        #expect(await probe.prepared == [1, 3])

        await probe.releaseDevice()
        let results = try await followers.value.map { try $0.get().logProbability }
        #expect(results == [-2, -3, -4])
        #expect(await probe.prepared.sorted() == [1, 2, 3, 4])
        #expect(await batcher.statistics.rows == 4)
        let stats = await batcher.statistics
        #expect(try #require(stats.responseP95) >= #require(stats.responseP50))
    }

    @Test func readinessUsesTheWorkLimitAndDispatchesOversizeRowsByThemselves() async throws {
        let probe = PolicyPipelineProbe(work: [1: 9, 2: 5, 3: 5, 4: 2, 5: 12, 6: 2])
        let batcher = makeBatcher(probe, limit: 3, waitMilliseconds: 30,
            scheduling: OnlinePolicyScheduling(preparationWorkers: 1, batchWorkLimit: 8))
        let requests = try (1...6).map { try request(UInt64($0)) }
        let responses = Task { await batcher.chooseBatch(requests) }
        defer { Task { await probe.releaseDevice() } }
        try #require(await eventually { await batcher.statistics.peakReady == 5 })
        await probe.releaseDevice()

        #expect(try await responses.value.map { try $0.get().logProbability } == [-1, -2, -3, -4, -5, -6])
        #expect(await probe.deviceBatches == [[1], [2], [3, 4], [5], [6]])
        #expect(await batcher.statistics.oversizeBatches == 2)
    }

    @Test func packedBytePressureHoldsCompletedCpuWorkUntilThereIsRoom() async throws {
        let probe = PolicyPipelineProbe(work: [1: 9], bytes: [1: 2, 2: 4, 3: 4, 4: 2])
        let batcher = makeBatcher(probe, limit: 3, waitMilliseconds: 20,
            scheduling: OnlinePolicyScheduling(preparationWorkers: 1, batchWorkLimit: 8, maxPreparedBytes: 7))
        let requests = try (1...4).map { try request(UInt64($0)) }
        let responses = Task { await batcher.chooseBatch(requests) }
        defer { Task { await probe.releaseDevice() } }
        try #require(await eventually { await batcher.statistics.peakPreparedBytes == 10 })
        #expect(await probe.prepared == [1, 2, 3])
        #expect(await batcher.statistics.peakAdmittedPreparedBytes == 6)

        await probe.releaseDevice()
        #expect(try await responses.value.map { try $0.get().logProbability } == [-1, -2, -3, -4])
        #expect(await batcher.statistics.peakAdmittedPreparedBytes == 6)
    }

    @Test func oversizedPreparationWaitsUntilItsReservationCanRunAlone() async throws {
        let probe = PolicyPipelineProbe(work: [1: 9], bytes: [1: 2])
        let batcher = makeBatcher(probe, limit: 3, waitMilliseconds: 20,
            scheduling: OnlinePolicyScheduling(preparationWorkers: 2, batchWorkLimit: 8, maxPreparedBytes: 7),
            estimate: { $0.randomSeed == 2 ? 8 : 2 })
        let lead = try request(1)
        let started = Task { try await batcher.choose(lead) }
        defer { Task { await probe.releaseDevice() } }
        try #require(await eventually { await probe.deviceBatches == [[1]] })
        let requests = try [request(2), request(3)]
        let responses = Task { await batcher.chooseBatch(requests) }
        try #require(await eventually { await batcher.statistics.preparationBudgetStalls > 0 })
        #expect(await probe.prepared == [1])

        await probe.releaseDevice()
        #expect(try await started.value.logProbability == -1)
        #expect(try await responses.value.map { try $0.get().logProbability } == [-2, -3])
        #expect(await probe.prepared == [1, 2, 3])
        #expect(await batcher.statistics.peakReservedBytes == 8)
    }

    private func makeBatcher(
        _ probe: PolicyPipelineProbe, limit: Int, waitMilliseconds: Int, scheduling: OnlinePolicyScheduling,
        estimate: @escaping @Sendable (OnlinePolicyRequest) -> Int = { _ in 0 }
    ) -> PolicyBatcher {
        PolicyBatcher(policy: OnlinePolicy(id: "pipeline-probe", choose: { _ in throw ProbeError.inline },
            chooseBatch: { _ in throw ProbeError.inline }, runFinished: nil, takeReadbackStatistics: nil,
            pipeline: OnlinePolicy.Pipeline(scheduling: scheduling, estimateBytes: estimate, prepare: { await probe.prepare($0) },
                execute: { await probe.execute($0) })), limit: limit, waitMilliseconds: waitMilliseconds)
    }

    private func request(_ seed: UInt64, runID: String? = nil) throws -> OnlinePolicyRequest {
        let space = try ActionSpace(roots: [.finite(.endTurn)])
        let decision = DecisionSnapshot(
            ref: DecisionRef(runID: runID ?? "R\(seed)", revision: 0), nativeRevision: "revision",
            catalogID: "catalog", publicationID: "publication",
            observation: .object(["scene": .object(["type": .string("test")])]), actions: space)
        return OnlinePolicyRequest(input: try #require(try PolicyHistory(initial: decision).policyInput()), randomSeed: seed)
    }

    private func eventually(_ predicate: () async -> Bool) async -> Bool {
        let deadline = ContinuousClock.now + .seconds(2)
        while ContinuousClock.now < deadline {
            if await predicate() { return true }
            try? await Task.sleep(for: .milliseconds(2))
        }
        return false
    }

    private enum ProbeError: Error { case inline }
}

private actor PolicyPipelineProbe {
    let work: [UInt64: Int]
    let bytes: [UInt64: Int]
    private(set) var prepared: [UInt64] = []
    private(set) var deviceBatches: [[UInt64]] = []
    private var released = false
    private var blocked: CheckedContinuation<Void, Never>?

    init(work: [UInt64: Int] = [:], bytes: [UInt64: Int] = [:]) {
        self.work = work
        self.bytes = bytes
    }

    func prepare(_ request: OnlinePolicyRequest) -> OnlinePreparedRequest {
        let seed = request.randomSeed
        prepared.append(seed)
        return OnlinePreparedRequest(payload: seed, work: work[seed, default: 1], bytes: bytes[seed, default: 1])
    }

    func execute(_ input: [OnlinePreparedRequest]) async -> [Result<OnlineActionChoice, any Error>] {
        let seeds = input.map { $0.payload as! UInt64 }
        deviceBatches.append(seeds)
        if seeds.contains(1), !released {
            await withCheckedContinuation { blocked = $0 }
        }
        return seeds.map { .success(OnlineActionChoice(action: .endTurn, logProbability: -Double($0))) }
    }

    func releaseDevice() {
        released = true
        blocked?.resume()
        blocked = nil
    }
}
