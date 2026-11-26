import AutoSpireCore
import Foundation
import Testing
@testable import AutoSpireBridge

@Suite struct CollectorTests {
    @Test func diagnosticChoosesCanonicalCompositionWithExactProbability() throws {
        let composition = ActionRoot.composition(.pendingCards)
        let finite = CompleteAction.endTurn
        let selection = try CardSelection(candidates: ["a", "b"], minimum: 0, maximum: 2, ordered: false)
        let space = try ActionSpace(roots: [.finite(finite), composition], selections: [.pendingCards: selection])
        let expected: [CompleteAction: Double] = [
            finite: 1.0 / 2,
            .choose(selected: [], cards: nil): 1.0 / 6,
            .choose(selected: ["a"], cards: nil): 1.0 / 12,
            .choose(selected: ["b"], cards: nil): 1.0 / 6,
            .choose(selected: ["a", "b"], cards: nil): 1.0 / 12
        ]
        var covered: Set<CompleteAction> = []
        for seed in 0..<128 {
            var first = PolicyRandom(seed: UInt64(seed))
            var repeatSeed = PolicyRandom(seed: UInt64(seed))
            let choice = try OnlinePolicy.select(from: space, using: &first)
            let replay = try OnlinePolicy.select(from: space, using: &repeatSeed)
            let probability = try #require(expected[choice.action])
            #expect(abs(choice.logProbability - log(probability)) < 1e-12)
            #expect(choice.action == replay.action)
            #expect(choice.logProbability == replay.logProbability)
            covered.insert(choice.action)
        }
        #expect(covered == Set(expected.keys))
    }

    @Test func diagnosticDoesNotSampleSingletonAndLaneSeedsAreIndependent() throws {
        let single = try ActionSpace(roots: [.finite(.endTurn)])
        var rng = PolicyRandom(seed: 17)
        var untouched = PolicyRandom(seed: 17)
        let choice = try OnlinePolicy.select(from: single, using: &rng)
        #expect(choice.action == .endTurn)
        #expect(choice.logProbability == 0)
        #expect(rng.next() == untouched.next())
        let base = onlinePolicySeed(base: 2, lane: 1, episode: 1, seed: "abc", revision: 4)
        #expect(base == onlinePolicySeed(base: 2, lane: 1, episode: 1, seed: "abc", revision: 4))
        #expect(base != onlinePolicySeed(base: 2, lane: 2, episode: 1, seed: "abc", revision: 4))
        #expect(base != onlinePolicySeed(base: 2, lane: 1, episode: 2, seed: "abc", revision: 4))
        #expect(base != onlinePolicySeed(base: 2, lane: 1, episode: 1, seed: "abc", revision: 5))
    }

    @Test func rolloutReleasesCapacityForUnstartedSlotsAndReportsInPlanOrder() async {
        let probe = RolloutProbe()
        let rows = await collectOnlineLanes(count: 5, concurrency: 2) { lane in
            await probe.collect(lane)
        }
        let started = await probe.started
        let completed = await probe.completed
        #expect(started.sorted() == [1, 2, 3, 4, 5])
        #expect(await probe.peak == 2)
        #expect(await probe.thirdOverlappedFirst)
        #expect(completed.first == 2)
        #expect(rows.map { $0.first?["lane"]?.intValue } == [1, 2, 3, 4, 5])
        #expect(rows[1].first?["stop"] == .string("budget"))
    }

    @Test func grpoPolicyCleanupLetsCaptureContinueAndDrainsAfterCancellation() async throws {
        let probe = PolicyCleanupProbe()
        let batcher = PolicyBatcher(policy: OnlinePolicy(id: "cleanup", choose: { _ in
            throw ProbeError.unexpectedSingle
        }, runFinished: { runID in
            await probe.finish(runID)
        }), limit: 1, waitMilliseconds: 0)
        let cleanup = GRPOPolicyCleanup(batcher: batcher)
        let collection = Task {
            await cleanup.schedule(runID: "original-run")
            await probe.record("receipt")
            await cleanup.drain()
            await probe.record("drained")
        }
        defer { collection.cancel() }
        try await probe.waitFor("receipt")
        try await probe.waitFor("start:original-run")
        collection.cancel()
        #expect(await probe.events.contains("drained") == false)
        await probe.record("release")
        await collection.value
        #expect(await probe.events.suffix(3) == ["release", "finish:original-run", "drained"])
    }

    @Test func batchPairsResultsAndIsolatesFailureBeforeContinuing() async throws {
        let batcher = PolicyBatcher(
            policy: OnlinePolicy(id: "batch-test", choose: { _ in throw ProbeError.unexpectedSingle }, chooseBatch: { requests in
                if requests.contains(where: { $0.randomSeed == 4 }) { throw ProbeError.batch }
                return requests.map { request in
                    switch request.randomSeed {
                    case 2: .failure(ProbeError.row)
                    default: .success(OnlineActionChoice(action: .endTurn, logProbability: -Double(request.randomSeed)))
                    }
                }
            }),
            limit: 3, waitMilliseconds: 50
        )
        let first = try request(1)
        let second = try request(2)
        let third = try request(3)
        async let firstResult = result(batcher, first)
        async let secondResult = result(batcher, second)
        async let thirdResult = result(batcher, third)
        let completed = await (firstResult, secondResult, thirdResult)
        #expect(completed.0 == .success(-1))
        #expect(completed.1 == .failure(.row))
        #expect(completed.2 == .success(-3))

        let stats = await batcher.statistics
        #expect(stats.calls == 1)
        #expect(stats.rows == 3)
        #expect(stats.largest == 3)
        #expect(await result(batcher, try request(4)) == .failure(.batch))
        #expect(await result(batcher, try request(5)) == .success(-5))
    }

    @Test func missingTimingUsesItsOwnDeadlineAndLeavesStdoutUsable() async throws {
        let transport = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand())
            \(emitFrame("reply"))
            \(readCommand())
            \(emitFrame("second_reply"))
            \(readCommand("quit"))
            \(emitFrame("quit_result"))
            """, timeout: .seconds(5))
        let command: JSONValue = .object(["cmd": .string("probe")])
        _ = try await transport.send(command)
        await #expect(throws: EngineTransportError.missingTiming(1)) {
            try await transport.nativeTiming(for: 1, timeout: .milliseconds(10))
        }
        let second = try await transport.send(command)
        #expect(second["type"] == .string("second_reply"))
        #expect(await transport.close()["code"] == .number(0))
    }

    @Test func opportunisticDiagnosticsKeepLaterTimingsAfterAMissingCommand() async throws {
        let transport = try shellTransport(#"""
            \#(emitFrame("ready"))
            \#(readCommand())
            \#(emitFrame("reply"))
            \#(readCommand())
            printf '%s\n' '[AUTOSPIRE_TIMING] {"sequence":2,"command":"probe","handler_including_display_ms":1}' >&2
            \#(emitFrame("second_reply"))
            \#(readCommand("quit"))
            \#(emitFrame("quit_result"))
            """#, timeout: .seconds(5))
        let command: JSONValue = .object(["cmd": .string("probe")])
        #expect(try await transport.send(command)["type"] == .string("reply"))
        #expect(await transport.takeAvailableNativeTimings().isEmpty)
        #expect(try await transport.send(command)["type"] == .string("second_reply"))
        let records = await transport.takeAvailableNativeTimings()
        #expect(records.count == 1)
        #expect(records[2]?["handler_including_display_ms"] == .number(1))
        #expect(await transport.takeAvailableNativeTimings().isEmpty)
        #expect(await transport.close()["code"] == .number(0))
    }

    @Test func coldFallbackRequiresTheTypedWarmPreStartProof() {
        let proof: [String: JSONValue] = [
            "type": .string("error"), "error_kind": .string("fault"),
            "error_code": .string("reuse_unavailable"), "start_attempted": .bool(false),
        ]
        #expect(NativeStartFailure(frame: .object(proof), warm: true).mayRetryCold)
        #expect(!NativeStartFailure(frame: .object(proof), warm: false).mayRetryCold)

        for (key, detail): (String, JSONValue) in [
            ("type", .string("notice")), ("error_kind", .string("rejection")),
            ("error_code", .string("runtime_error")), ("start_attempted", .bool(true)),
            ("start_attempted", .number(0)), ("start_attempted", .null)
        ] {
            var unproven = proof
            unproven[key] = detail
            #expect(!NativeStartFailure(frame: .object(unproven), warm: true).mayRetryCold)
        }
        let parameters: JSONValue = .object(["type": .string("error"), "error_kind": .string("rejection")])
        #expect(!NativeStartFailure(frame: parameters, warm: true).startUnknown)
        let fault: JSONValue = .object(["type": .string("error"), "error_kind": .string("fault")])
        #expect(NativeStartFailure(frame: fault, warm: true).startUnknown)
    }

    @Test func uncooperativeRetirementDoesNotSendQuitOrWaitForCommandTimeout() async throws {
        let transport = try shellTransport("""
            trap '' TERM
            \(emitFrame("ready"))
            while :; do :; done
            """, timeout: .seconds(5))
        _ = try await transport.ready()
        let start = ContinuousClock.now
        let exit = await transport.retire()
        #expect(start.duration(to: .now) < .seconds(2))
        #expect(exit["signal"] == .string("SIGKILL"))
        #expect(await transport.sequence == 0)
        #expect(await !transport.isRunning)
    }

    private func request(_ seed: UInt64) throws -> OnlinePolicyRequest {
        let space = try ActionSpace(roots: [.finite(.endTurn)])
        let decision = DecisionSnapshot(
            ref: DecisionRef(runID: "R\(seed)", revision: 0), nativeRevision: "test",
            catalogID: "test", publicationID: "test",
            observation: .object(["scene": .object(["type": .string("test")])]), actions: space
        )
        return OnlinePolicyRequest(input: try #require(try PolicyHistory(initial: decision).policyInput()), randomSeed: seed)
    }

    private func result(
        _ batcher: PolicyBatcher, _ request: OnlinePolicyRequest
    ) async -> Result<Double, ProbeError> {
        do { return .success(try await batcher.choose(request).logProbability) }
        catch { return .failure(error as? ProbeError ?? .unexpectedSingle) }
    }

    private enum ProbeError: Error, Equatable, Sendable { case row, batch, unexpectedSingle }
}

private actor RolloutProbe {
    private(set) var started: [Int] = []
    private(set) var completed: [Int] = []
    private(set) var peak = 0
    private(set) var thirdOverlappedFirst = false

    func collect(_ lane: Int) async -> [JSONValue] {
        started.append(lane)
        peak = max(peak, started.count - completed.count)
        if lane == 3 {
            thirdOverlappedFirst = started.contains(1) && !completed.contains(1)
        }
        // Hold lane 1 until lane 2 releases its slot and lane 3 takes over.
        if lane == 1 { await waitForStart(3) }
        if lane == 2 { await waitForStart(1) }
        completed.append(lane)
        return [.object(["lane": .number(Double(lane)), "stop": .string(lane == 2 ? "budget" : "terminal")])]
    }

    private func waitForStart(_ lane: Int) async {
        let deadline = ContinuousClock.now + .seconds(2)
        while !started.contains(lane), ContinuousClock.now < deadline, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(1))
        }
    }
}

private actor PolicyCleanupProbe {
    private(set) var events: [String] = []

    func record(_ event: String) { events.append(event) }

    func finish(_ runID: String) async {
        record("start:\(runID)")
        do { try await waitFor("release") }
        catch { record("cleanup cancelled or timed out") }
        record("finish:\(runID)")
    }

    func waitFor(_ event: String) async throws {
        let deadline = ContinuousClock.now + .seconds(2)
        while !events.contains(event) {
            guard ContinuousClock.now < deadline else { throw CancellationError() }
            try await Task.sleep(for: .milliseconds(1))
        }
    }
}
