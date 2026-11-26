@testable import AutoSpireBridge
import AutoSpireCore
import Foundation
import Testing

struct SessionTests {
    @Test func transportReadsReadyAndAReplyLargerThanOneRead() async throws {
        let payload = String(repeating: "a", count: 70000)
        let transport = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand())
            \(emitFrame("reply", fields: ["payload": .string(payload)]))
            \(readCommand("quit"))
            \(emitFrame("quit_result"))
            """)
        let ready = try await transport.ready()
        #expect(ready["type"] == .string("ready"))
        let reply = try await transport.send(.object(["cmd": .string("probe")]))
        #expect(reply["payload"] == .string(payload))
        let exit = await transport.close()
        #expect(exit["code"] == .number(0))
        #expect(exit["signal"] == .null)
        #expect(await !transport.isRunning)
        await #expect(throws: EngineTransportError.closed) { try await transport.ready() }
    }

    @Test func rawReplyPreservesProtobufPayloadAndTracksNativeWrites() async throws {
        let reply: [String: JSONValue] = ["type": .string("catalog"), "number": .number(0.000000001)]
        let payload = try EngineProtobuf.encodePayload(reply)
        let transport = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand("catalog"))
            \(emitBytes(EngineProtobuf.frame(payload)))
            \(readCommand("quit"))
            \(emitFrame("quit_result"))
            """)
        _ = try await transport.ready()
        #expect(await transport.sequence == 0)
        let bytes = try await transport.sendRaw(.object(["cmd": .string("catalog")]))
        #expect(bytes == payload)
        #expect(try EngineTransport.decodeReply(bytes) == .object(reply))
        #expect(await transport.sequence == 1)
        await transport.close()
        #expect(await transport.sequence == 2)
    }

    @Test func drainsStderrAndReturnsTimingAgainstTheWrittenCommand() async throws {
        let transport = try shellTransport(#"""
            \#(emitFrame("ready"))
            \#(readCommand())
            /usr/bin/head -c 40000 /dev/zero | /usr/bin/tr '\000' 'a' >&2
            printf '\n' >&2
            \#(emitFrame("reply"))
            printf '%s\n' '[AUTOSPIRE_TIMING] {"sequence":1,"command":"probe","response_type":"reply"}' >&2
            \#(readCommand("quit"))
            \#(emitFrame("quit_result"))
            printf '%s\n' '[AUTOSPIRE_TIMING] {"sequence":2,"command":"quit","response_type":"quit_result"}' >&2
            """#)
        _ = try await transport.send(.object(["cmd": .string("probe")]))
        let timing = try await transport.nativeTiming(for: 1)
        #expect(timing["command"] == .string("probe"))
        #expect(timing["response_type"] == .string("reply"))
        await #expect(throws: EngineTransportError.missingTiming(1)) { try await transport.nativeTiming(for: 1) }
        #expect(await transport.diagnosticTail.first?.utf8.count == 40000)
        #expect(await transport.close()["code"] == .number(0))
    }

    @Test func truncatedReplyAndTimeoutEachCloseTheChannel() async throws {
        let incompletePayload = Data([0x02, 0x0a])
        let truncated = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand())
            \(emitBytes(incompletePayload))
            """)
        let command: JSONValue = .object(["cmd": .string("probe")])
        await #expect(throws: EngineTransportError.incompleteReply) { try await truncated.send(command) }
        await #expect(throws: EngineTransportError.closed) { try await truncated.send(command) }
        await truncated.close()

        let silent = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand())
            \(readCommand())
            """, timeout: .milliseconds(300))
        _ = try await silent.ready()
        await #expect(throws: EngineTransportError.timedOut) { try await silent.send(command) }
        await #expect(throws: EngineTransportError.closed) { try await silent.send(command) }
        await silent.close()
    }

    @Test func concurrentRetriesShareOneNativeWrite() async throws {
        let engine = MockEngine(replies: [try frame("after")])
        let session = try makeSession(engine)
        let before = session.initial.ref
        let request = ActionSubmission(before: before, requestID: "first", action: .endTurn)
        async let first = session.submit(request)
        async let retry = session.submit(request)
        let (left, right) = await (first, retry)
        #expect(left.status == .advanced)
        #expect(right.status == .advanced)
        #expect(left.next?.ref == right.next?.ref)
        #expect(left.next?.nativeRevision == "after")
        #expect(await engine.commands == [endTurnCommand])
        #expect(await session.executionHistory.count == 1)
        #expect(await session.policyHistory.count == 0)

        let conflict = await session.submit(ActionSubmission(before: before, requestID: "first", action: .openChest))
        #expect(conflict.rejection?.code == .requestIDConflict)
        let stale = await session.submit(ActionSubmission(before: before, requestID: "stale", action: .endTurn))
        #expect(stale.rejection?.code == .staleDecision)
        #expect(await engine.commands == [endTurnCommand])
    }

    @Test func nativeRejectionLeavesDecisionAvailableAndUnknownOutcomeSeals() async throws {
        let engine = MockEngine(replies: [.object(["type": .string("error"), "error_kind": .string("rejection")]),
            try frame("before")])
        let session = try makeSession(engine)
        let before = session.initial.ref
        let illegal = await session.submit(ActionSubmission(before: before, requestID: "local-illegal", action: .openChest))
        #expect(illegal.rejection?.code == .illegalAction)
        #expect(await engine.commands.isEmpty)
        let rejected = await session.submit(ActionSubmission(before: before, requestID: "native-rejected", action: .endTurn))
        #expect(rejected.rejection?.code == .illegalAction)
        #expect(await session.current?.ref == before)

        let request = ActionSubmission(before: before, requestID: "unknown", action: .endTurn)
        let uncertain = await session.submit(request)
        #expect(uncertain.interruption?.code == .resultUnconfirmed)
        #expect(await session.current == nil)
        #expect(await session.policyInput() == nil)
        #expect(await session.submit(request).interruption == uncertain.interruption)
        let subsequent = await session.submit(ActionSubmission(before: before, requestID: "late", action: .endTurn))
        #expect(subsequent.rejection?.code == .staleDecision)
        #expect(await engine.commands == [endTurnCommand, endTurnCommand])
    }

    @Test func terminalRequiresMatchingEvidenceFromAVerifiedProducer() async throws {
        let frame = try frame("game-over", phase: "game_over", legal: [])
        var terminal = try #require(frame.objectValue)
        terminal["victory"] = .bool(false)
        terminal["outcome_source"] = .string("player_death_completed")
        for trusted in [false, true] {
            let engine = MockEngine(replies: [.object(terminal)])
            let session = try makeSession(engine, producerID: trusted ? String(repeating: "3", count: 64) : nil)
            let outcome = await session.submit(ActionSubmission(before: session.initial.ref, requestID: "end", action: .endTurn))
            #expect(outcome.status == (trusted ? .terminal : .interrupted))
            #expect(outcome.outcomeSource == (trusted ? "player_death_completed" : nil))
            #expect(await session.executionHistory.count == (trusted ? 1 : 0))
            #expect(await session.policyInput() == nil)
        }
    }

    @Test func verifiedTerminalEvidenceSurvivesArchiveWriteFailure() async throws {
        var terminal = try #require(frame("game-over", phase: "game_over", legal: []).objectValue)
        terminal["victory"] = .bool(false)
        terminal["outcome_source"] = .string("player_death_completed")
        let engine = MockEngine(replies: [.object(terminal)])
        let producer = String(repeating: "3", count: 64)
        let catalog = String(repeating: "1", count: 64)
        let identity = try LiveArchiveIdentity(runID: "run", engineSHA256: producer,
            gameSHA256: LiveArchiveIdentity.originalGameSHA256, seed: "TEST", character: "CHARACTER.IRONCLAD",
            ascension: 0, actPool: "legacy_default", locale: "en",
            progressProfile: .object(["source": .string("isolated_default")]))
        let session = try GameSession(initialFrame: frame("before"), runID: identity.runID, catalogID: catalog,
            publicationID: identity.publicationID(catalogID: catalog), producerID: producer, send: { try await engine.send($0) })
        var failNextWrite = false
        let writer = LiveArchiveWriter(assets: try SharedAssetStore(writeAsset: { _ in })) { _ in
            if failNextWrite { throw CancellationError() }
        }
        try writer.writeStart(identity: identity, initial: session.initial, bootstrap: .object([:]))
        let step = await session.submit(.init(before: session.initial.ref, requestID: "terminal", action: .endTurn))
        failNextWrite = true
        #expect(throws: CancellationError.self) { try writer.append(step, sequence: 2) }
        #expect(await session.lastVerifiedNativeStep?.json == .object([
            "status": .string("terminal"), "revision": .number(1), "native_revision": .string("game-over")
        ]))
        #expect(throws: LiveArchiveError.invalid("invalid archive finalization")) {
            try writer.finalize(stop: "terminal", exit: .null, processRetained: true)
        }
    }

    @Test(arguments: ["fault", "unconfirmed"])
    func interruptedAdvanceKeepsItsConfirmedPrefix(_ errorKind: String) async throws {
        let leave: JSONValue = .object(["cmd": .string("action"), "action": .string("leave_rewards"), "args": .object([:])])
        let begin = try frame("reward", phase: "reward_screen", extras: ["rewards": .array([])],
            legal: [native(leave)])
        let travel: JSONValue = .object(["cmd": .string("action"), "action": .string("select_map_node"),
            "args": .object(["row": .number(1), "col": .number(2)])])
        let map = try frame("map", phase: "map_select", extras: ["map": .array([
            .object(["ref": .string("node"), "kind": .string("Monster"), "row": .number(1), "col": .number(2),
                "visited": .bool(false), "current": .bool(false), "children": .array([])]),
        ])], legal: [native(travel, parameters: [.object(["role": .string("map_node"), "ref": .string("node")])])])
        let response: JSONValue = .object(["type": .string("advance_result"), "version": .number(2),
            "start_revision": .string("reward"), "stop": .string("interrupted"),
            "steps": .array([.object(["command": leave, "after": map, "completed": .bool(true)])]),
            "failure": .object(["type": .string("error"), "error_kind": .string(errorKind), "message": .string("travel failed"),
                "diagnostic": .object(["stage": .string("decision_detection"), "native_outcome_confirmed": .bool(false),
                    "executor_task": .string("RanToCompletion"),
                    "unrecognized": .string("unbounded native payload")])]),
        ])
        let engine = MockEngine(replies: [response])
        let session = try makeSession(engine, initial: begin)
        let original = await session.executionHistory
        #expect(await session.canAdvance)
        let result = try await session.advance(before: session.initial.ref, maxSteps: 2)
        #expect(result.stop == "interrupted")
        #expect(result.responseType == "advance_result")
        #expect(result.interruption?.code == (errorKind == "unconfirmed" ? .resultUnconfirmed : .engineFailure))
        #expect(result.interruption?.diagnostic == .object([
            "stage": .string("decision_detection"), "native_outcome_confirmed": .bool(false),
            "executor_task": .string("RanToCompletion")
        ]))
        #expect(result.steps.first?.next?.nativeRevision == "map")
        #expect(result.steps.first?.substantive == false)
        #expect(original.count == 0)
        #expect(await session.executionHistory.count == 1)
        #expect(await session.current == nil)
        let committed = try #require(result.steps.first)
        let retry = await session.submit(committed.submission)
        #expect(retry.next?.ref == committed.next?.ref)
        let sent = await engine.commands
        #expect(sent.count == 1)
        #expect(sent.first?["cmd"] == .string("advance"))
    }

    @Test(arguments: [true, false])
    func advanceRejectionAndMissingReplyKeepDifferentWireEvidence(_ hasRejection: Bool) async throws {
        let leave: JSONValue = .object(["cmd": .string("action"), "action": .string("leave_rewards"), "args": .object([:])])
        let begin = try frame("reward", phase: "reward_screen", extras: ["rewards": .array([])], legal: [native(leave)])
        let rejected: JSONValue = .object(["type": .string("error"), "error_kind": .string("rejection"),
            "message": .string("explicit rejection before execution")])
        let engine = MockEngine(replies: hasRejection ? [rejected] : [])
        let session = try makeSession(engine, initial: begin)
        let result = try await session.advance(before: session.initial.ref, maxSteps: 1)
        #expect(result.stop == (hasRejection ? "rejected" : "interrupted"))
        #expect(result.responseType == (hasRejection ? "error" : nil))
        #expect(result.rejection == (hasRejection ? "explicit rejection before execution" : nil))
        #expect(result.interruption?.code == (hasRejection ? nil : .resultUnconfirmed))
        #expect(result.steps.isEmpty)
        #expect(await session.current?.ref == (hasRejection ? session.initial.ref : nil))
        #expect(await engine.commands.count == 1)
    }

    @Test func historyFoldsForcedSettlementAndRejectsInconsistentReplay() throws {
        let choice = try ActionSpace(roots: [.finite(.endTurn), .finite(.openChest)])
        let forced = try ActionSpace(roots: [.finite(.endTurn)])
        let before = snapshot("0", revision: 0, actions: choice)
        let interim = snapshot("1", revision: 1, actions: forced)
        let next = snapshot("2", revision: 2, actions: choice)
        var history = try PolicyHistory(initial: before)
        let prefix = try #require(history.policyInput())
        let first = try committed(before: before, next: interim, request: "first", substantive: true)
        let firstContinuity = ArchiveContinuity(hand: true, play: false, enemies: true)
        #expect(try history.apply(first, continuity: firstContinuity) == .committed)
        #expect(history.policyInput()?.history.count == 0)
        #expect(try history.apply(first, continuity: firstContinuity) == .duplicate)
        #expect(throws: PolicyHistoryError.self) { try history.apply(first) }

        let second = try committed(before: interim, next: next, request: "forced", substantive: false, automatic: true)
        let secondContinuity = ArchiveContinuity(hand: false, play: true, enemies: true)
        #expect(try history.apply(second, continuity: secondContinuity) == .committed)
        let output = try #require(history.policyInput())
        #expect(output.history.count == 1)
        #expect(prefix.history.count == 0)
        let event = try #require(output.history.entries(after: 0).first)
        #expect(event.before == before.ref)
        #expect(event.action == .endTurn)
        #expect(event.actionSpace.roots == choice.roots)
        #expect(event.after == next.ref)
        #expect(event.nextObservation == next.observation)
        #expect(event.continuity == ArchiveContinuity(hand: false, play: false, enemies: true))
        #expect(try output.history.entries(after: 1).isEmpty)

        let altered = try committed(before: interim, next: next, request: "forced", substantive: false, automatic: false)
        #expect(throws: PolicyHistoryError.self) { try history.apply(altered, continuity: secondContinuity) }
        #expect(history.execution.count == 2)
    }

    private var endTurnCommand: JSONValue {
        .object(["cmd": .string("action"), "action": .string("end_turn"), "args": .object([:])])
    }

    private func native(_ command: JSONValue, parameters: [JSONValue] = []) -> JSONValue {
        .object(["command": command, "parameters": .array(parameters)])
    }

    private func frame(
        _ revision: String,
        phase: String = "combat_play",
        extras: [String: JSONValue] = [:],
        legal: [JSONValue]? = nil
    ) throws -> JSONValue {
        var publication: [String: JSONValue] = ["schema": .string("autospire-observation-v5"),
            "action_ir_schema": .string("autospire-action-ir-v2"), "revision": .string(revision),
            "character": .string("CHARACTER.IRONCLAD"), "cards": .array([]), "choices": .array([]),
            "legal_actions": .array(legal ?? [native(endTurnCommand)]),
        ]
        if phase == "combat_play" {
            publication["enemies"] = .array([])
            publication["combat_pile_inspection"] = .string("available")
        }
        publication.merge(extras) { _, new in new }
        return .object(["type": .string("decision"), "decision": .string(phase),
            "context": .object(["ascension": .number(0), "act": .number(1), "floor": .number(1), "room_type": .string("Monster")]),
            "player": .object(["hp": .number(50), "max_hp": .number(80), "deck": .array([])]),
            "autospire": .object(publication),
        ])
    }

    private func makeSession(_ engine: MockEngine, initial: JSONValue? = nil, producerID: String? = nil) throws -> GameSession {
        try GameSession(initialFrame: initial ?? frame("before"), runID: "run",
            catalogID: String(repeating: "1", count: 64), publicationID: String(repeating: "2", count: 64),
            producerID: producerID, send: { try await engine.send($0) })
    }

    private func snapshot(_ nativeRevision: String, revision: Int, actions: ActionSpace) -> DecisionSnapshot {
        DecisionSnapshot(ref: DecisionRef(runID: "run", revision: revision), nativeRevision: nativeRevision,
            catalogID: "catalog", publicationID: "publication",
            observation: .object(["scene": .object(["type": .string("event"), "value": .number(Double(revision))])]),
            actions: actions)
    }

    private func committed(
        before: DecisionSnapshot, next: DecisionSnapshot, request: String, substantive: Bool, automatic: Bool = false
    ) throws -> SessionResult {
        let evidence = try ExecutionEvidence(before: Publication(frame: frame(before.nativeRevision)),
            command: endTurnCommand, after: Publication(frame: frame(next.nativeRevision)))
        return SessionResult(submission: ActionSubmission(before: before.ref, requestID: request, action: .endTurn),
            status: .advanced, previousNativeRevision: before.nativeRevision, next: next, nativeCommand: endTurnCommand,
            evidence: evidence, substantive: substantive, automatic: automatic)
    }
}

private actor MockEngine {
    private var replies: ArraySlice<JSONValue>
    private(set) var commands: [JSONValue] = []

    init(replies: [JSONValue]) {
        self.replies = replies[...]
    }

    func send(_ command: JSONValue) throws -> JSONValue {
        commands.append(command)
        guard let reply = replies.popFirst() else { throw EngineTransportError.incompleteReply }
        return reply
    }
}
