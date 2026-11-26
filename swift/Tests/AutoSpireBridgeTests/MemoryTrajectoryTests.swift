import AutoSpireCore
import Foundation
import Testing
@testable import AutoSpireBridge

struct MemoryTrajectoryTests {
    @Test func memoryAndArchiveProduceTheSameCausalInputsAndExecution() throws {
        let fixture = try TrajectoryFixture()
        let budget = MemoryTrajectoryBudget(limit: 1 << 20)
        let (summary, memoryRun) = try fixture.capture(budget: budget)
        let (archiveSummary, archive) = try fixture.archive()
        let memory = try #require(memoryRun)
        for key in ["counts", "native_progress", "terminal", "training_qualification",
                    "verified_training_eligible_runs", "verified_training_eligible_decisions"] {
            #expect(summary[key] == archiveSummary[key])
        }
        #expect(summary["archive_prefix_sha256"] == nil)
        #expect(summary["memory_trajectory_bytes"]?.intValue == budget.peakBytes)
        #expect(memory.identity == archive.identity)
        #expect(memory.outcome == archive.outcome)
        #expect(try memory.score() == archive.score())
        #expect(try memory.score() == 1.0 / 191.0)
        #expect(memory.transitions.count == archive.transitions.count)
        for (live, stored) in zip(memory.transitions, archive.transitions) {
            #expect(live.sequence == stored.sequence)
            #expect(live.automaticIndex == stored.automaticIndex)
            #expect(live.before.observation == stored.before.observation)
            #expect(live.after.observation == stored.after.observation)
            #expect(live.before.nativeRevision == stored.before.nativeRevision)
            #expect(live.after.nativeRevision == stored.after.nativeRevision)
            #expect(live.before.actions?.json == stored.before.actions?.json)
            #expect(live.execution.submission == stored.execution.submission)
            #expect(live.execution.evidence == stored.execution.evidence)
            #expect(live.behavior?.logProbability.bitPattern == stored.behavior?.logProbability.bitPattern)
            #expect(live.continuity == stored.continuity)
        }
        #expect(memory.policyDecisions.count == 2)
        for (live, stored) in zip(memory.policyDecisions, archive.policyDecisions) {
            #expect(live.input.decision.observation == stored.input.decision.observation)
            #expect(live.input.history.count == stored.input.history.count)
            #expect(live.action == stored.action)
            #expect(live.behavior?.logProbability.bitPattern == stored.behavior?.logProbability.bitPattern)
        }
        let liveHistory = Array(memory.settledHistory)
        let archivedHistory = Array(archive.settledHistory)
        #expect(liveHistory.count == 2)
        #expect(liveHistory.count == archivedHistory.count)
        for (live, stored) in zip(liveHistory, archivedHistory) {
            #expect(live.before == stored.before)
            #expect(live.after == stored.after)
            #expect(live.observation == stored.observation)
            #expect(live.nextObservation == stored.nextObservation)
            #expect(live.action == stored.action)
            #expect(live.actionSpace.hasSameDomain(as: stored.actionSpace))
            #expect(live.disclosures == stored.disclosures)
            #expect(live.continuity == stored.continuity)
        }
        #expect(liveHistory.first?.before.revision == 0)
        #expect(liveHistory.first?.after.revision == 2)
        #expect(liveHistory.first?.disclosures.count == 1)
    }

    @Test func quotaFollowsTheQualifiedRunAndFailedAttemptReleasesItsPrefix() throws {
        let fixture = try TrajectoryFixture()
        let (probeSummary, _) = try fixture.capture(budget: MemoryTrajectoryBudget(limit: 1 << 20))
        let runSize = try #require(probeSummary["memory_trajectory_bytes"]?.intValue)
        let budget = MemoryTrajectoryBudget(limit: runSize)
        var retained = try fixture.capture(budget: budget).run
        #expect(retained != nil)
        #expect(throws: LiveArchiveError.self) { try fixture.capture(budget: budget) }
        #expect(budget.rejectedReservations == 1)
        retained = nil

        let stopped = MemoryTrajectory(budget: budget)
        try fixture.writeStart(stopped)
        try stopped.append(fixture.steps[0], sequence: 2, behavior: fixture.behaviors[0])
        let failed = try stopped.finalize(stop: "budget")
        #expect(failed.run == nil)
        #expect(failed.summary["counts"]?["trusted_successors"] == .number(1))
        #expect(try fixture.capture(budget: budget).run != nil)
    }

    @Test func repeatedInlineMapAndDeckShareStorageAndChargeOnlyChangedPayloads() throws {
        let repeated = try TrajectoryFixture(inlineAssets: .repeated)
        let changing = try TrajectoryFixture(inlineAssets: .changing)
        let budget = MemoryTrajectoryBudget(limit: 1 << 20)
        let compact = try repeated.capture(budget: budget)
        let expanded = try changing.capture(budget: budget)
        let run = try #require(compact.run)
        let changedRun = try #require(expanded.run)
        let compactBytes = try #require(compact.summary["memory_trajectory_bytes"]?.intValue)
        let expandedBytes = try #require(expanded.summary["memory_trajectory_bytes"]?.intValue)
        #expect(compactBytes * 2 < expandedBytes)
        let (_, archiveRun) = try repeated.archive()

        func nodes(_ snapshot: DecisionSnapshot) throws -> [JSONValue] {
            try #require(snapshot.observation["scene"]?["map"]?["value"]?["layout"]?["value"]?["nodes"]?.arrayValue)
        }
        func groups(_ snapshot: DecisionSnapshot) throws -> [JSONValue] {
            try #require(snapshot.observation["player"]?["deck"]?["value"]?["value"]?["groups"]?.arrayValue)
        }
        func sharesStorage(_ first: [JSONValue], _ second: [JSONValue]) -> Bool {
            first.withUnsafeBufferPointer { left in second.withUnsafeBufferPointer { left.baseAddress == $0.baseAddress } }
        }
        let before = run.initial
        let after = try #require(run.transitions.first?.after)
        #expect(try sharesStorage(nodes(before), nodes(after)))
        #expect(try sharesStorage(groups(before), groups(after)))
        let changed = try #require(changedRun.transitions.first?.after)
        #expect(try nodes(changedRun.initial) != nodes(changed))
        #expect(try groups(changedRun.initial) != groups(changed))
        #expect(after.observation["scene"]?["map"]?["value"]?["current"] == known(.number(1)))
        #expect(run.transitions.map { $0.after.observation } == archiveRun.transitions.map { $0.after.observation })
    }

    @Test func producerContinuityAndCollectionExclusionsGateQualification() throws {
        let fixture = try TrajectoryFixture()
        let budget = MemoryTrajectoryBudget(limit: 1 << 20)
        let recorder = MemoryTrajectory(budget: budget)
        try fixture.writeStart(recorder)
        let first = fixture.steps[0]
        let wrongProducer = SessionResult(submission: first.submission, status: first.status,
            previousNativeRevision: first.previousNativeRevision, next: first.next, nativeCommand: first.nativeCommand,
            evidence: first.evidence, substantive: true, producerID: "other-engine")
        #expect(throws: LiveArchiveError.self) { try recorder.append(wrongProducer, sequence: 2) }
        #expect(try recorder.finalize(stop: "collection_failure").run == nil)
        #expect(try fixture.capture(budget: budget, collectionIssue: true).run == nil)
        #expect(try fixture.capture(budget: budget, missingProducer: true).run == nil)
        let interrupted = MemoryTrajectory(budget: budget)
        try fixture.writeStart(interrupted)
        try interrupted.append(first, sequence: 2, behavior: fixture.behaviors[0])
        try interrupted.recordAutomatic(sequence: 3, revision: 1, steps: 1, stop: "interrupted", responseType: "advance_result")
        try interrupted.append(fixture.steps[1], sequence: 3, automaticIndex: 0)
        let result = try interrupted.finalize(stop: "interrupted", failure: .string("unconfirmed successor"))
        #expect(result.run == nil)
        #expect(result.summary["counts"]?["interrupted"] == .number(1))
        #expect(result.summary["counts"]?["trusted_successors"] == .number(2))
    }

    @Test func cancelledFinalizationReleasesItsReservation() async throws {
        let fixture = try TrajectoryFixture()
        let (probeSummary, _) = try fixture.capture(budget: MemoryTrajectoryBudget(limit: 1 << 20))
        let runSize = try #require(probeSummary["memory_trajectory_bytes"]?.intValue)
        let budget = MemoryTrajectoryBudget(limit: runSize)
        let collection = Task {
            let recorder = try fixture.record(budget: budget)
            withUnsafeCurrentTask { $0?.cancel() }
            return try recorder.finalize(stop: "terminal", producer: fixture.producer).run
        }
        await #expect(throws: CancellationError.self) { try await collection.value }
        #expect(try fixture.capture(budget: budget).run != nil)
    }
}

private struct TrajectoryFixture: Sendable {
    enum InlineAssets { case none, repeated, changing }

    let identity: LiveArchiveIdentity
    let initial: DecisionSnapshot
    let steps: [SessionResult]
    let behaviors: [ArchiveBehavior?]
    let catalog: JSONValue

    init(inlineAssets: InlineAssets = .none) throws {
        let policy = "fixture-policy"
        let id = try LiveArchiveIdentity(runID: "memory-fixture", engineSHA256: String(repeating: "e", count: 64),
            gameSHA256: LiveArchiveIdentity.originalGameSHA256, seed: "TEST", character: "IRONCLAD",
            ascension: 0, actPool: "legacy_default", locale: "en",
            progressProfile: .object(["source": .string("isolated_default")]), policyID: policy,
            grpoSlot: GrpoArchiveSlot(planID: String(repeating: "b", count: 64), groupSlot: 0))
        identity = id
        var catalogFields: [String: JSONValue] = [
            "game_build": .string(LiveArchiveIdentity.gameBuild), "definitions": .array([]), "categories": .array([]),
            "parameter_sources_id": .string(String(repeating: "a", count: 64)), "accepted_tag_vocabulary": .array([]),
        ]
        let catalogID = try contentID(kind: "definition_catalog", value: .object(catalogFields))
        catalogFields["id"] = .string(catalogID)
        catalog = .object(catalogFields)
        let publicationID = try id.publicationID(catalogID: catalogID)
        func snapshot(_ revision: Int, scene: JSONValue, actions: [CompleteAction]) throws -> DecisionSnapshot {
            var scene = try #require(scene.objectValue)
            var player: [String: JSONValue] = ["character": known(.string("CHARACTER.IRONCLAD")),
                "ascension": known(.number(0)), "act": known(.number(1)), "signed_value": known(.number(-0.0))]
            if inlineAssets != .none {
                let version = JSONValue.number(Double(inlineAssets == .changing ? revision : 0))
                let zero = JSONValue.number(revision.isMultiple(of: 2) ? 0 : -0.0)
                let unavailable = JSONValue.object(["state": .string("not_applicable")])
                let nodes = (0..<32).map { index in JSONValue.object([
                    "position": .object(["row": .number(Double(index / 7)), "col": .number(Double(index % 7))]),
                    "kind": known(.string("Monster")), "children": .array([]),
                    "encounter": unavailable, "signed_value": zero, "version": version,
                ]) }
                let groups = (0..<24).map { index in JSONValue.object([
                    "description": .object(["definition": known(.string("CARD.FIXTURE_\(index)")),
                        "signed_value": zero, "version": version]), "views": unavailable, "count": .number(1),
                ]) }
                scene["map"] = known(.object([
                    "layout": .object(["kind": .string("inline"), "value": .object(["act": .number(1), "nodes": .array(nodes)])]),
                    "current": known(.number(Double(revision))), "visited": known(.array([])), "quest_markers": unavailable,
                ]))
                player["deck"] = known(.object(["kind": .string("inline"), "value": .object([
                    "groups": .array(groups), "display_order": unavailable, "sequence": unavailable,
                ])]))
            }
            return DecisionSnapshot(ref: .init(runID: id.runID, revision: revision), nativeRevision: "native-\(revision)",
                catalogID: catalogID, publicationID: publicationID, observation: .object([
                    "scene": .object(scene), "player": .object(player),
                ]), actions: actions.isEmpty ? nil : try ActionSpace(roots: actions.map(ActionRoot.finite)),
                cardRefScope: "combat_decision_v1")
        }
        let combat = JSONValue.object(["type": .string("combat"), "room_type": known(.string("Monster"))])
        let start = try snapshot(0, scene: combat, actions: [.endTurn, .openChest])
        let travel = CompleteAction.travel(row: 1, col: 2)
        let map = try snapshot(1, scene: .object(["type": .string("map")]), actions: [travel])
        let attack = try snapshot(2, scene: combat, actions: [.endTurn, .openChest])
        let terminal = try snapshot(3, scene: .object(["type": .string("terminal"), "result": .string("victory")]), actions: [])
        initial = start
        let none = NativeProgress.known(.init(floorsByAct: [0, 0, 0], bossesByAct: [0, 0, 0]))
        let floor = NativeProgress.known(.init(floorsByAct: [1, 0, 0], bossesByAct: [0, 0, 0]))
        func step(_ before: DecisionSnapshot, _ after: DecisionSnapshot, action: CompleteAction, progress: NativeProgress,
                  disclosures: [JSONValue] = []) -> SessionResult {
            let automatic = action == travel
            let terminal = after.actions == nil
            let evidence = ExecutionEvidence(archiveProgress: progress, disclosures: disclosures,
                disclosureCoverage: disclosures.isEmpty ? .notProvided : .partial)
            let command = JSONValue.object(["cmd": .string("action"),
                "action": .string(automatic ? "select_map_node" : "end_turn"), "args": .object(automatic
                    ? ["row": .number(1), "col": .number(2)] : [:])])
            return SessionResult(submission: .init(before: before.ref, requestID: "step-\(before.ref.revision)", action: action),
                status: terminal ? .terminal : .advanced, previousNativeRevision: before.nativeRevision, next: after,
                nativeCommand: command, evidence: evidence, substantive: !automatic, automatic: automatic,
                outcomeSource: terminal ? "run_ended_victory" : nil, producerID: id.engineSHA256)
        }
        steps = [step(start, map, action: .endTurn, progress: none),
                 step(map, attack, action: travel, progress: floor, disclosures: [
                    .object(["kind": .string("dialogue"), "source": .string("RELIC.TEST"), "content": .string("presentation")]),
                    .object(["kind": .string("notice"), "content": .string("presentation")]),
                 ]), step(attack, terminal, action: .endTurn, progress: none)]
        behaviors = [try ArchiveBehavior(policyID: policy, logProbability: -0.0), nil,
                     try ArchiveBehavior(policyID: policy, logProbability: -0.519)]
    }

    private var bootstrap: JSONValue {
        .object([
            "ready": .object(["type": .string("ready")]),
            "start": .object(["command": .string("start_run"), "sequence": .number(1), "response_type": .string("decision")]),
            "run_start": identity.startReceipt,
        ])
    }

    var producer: JSONValue {
        .object(["producer": .string("local_fork_release_v1"), "game_build": .string(LiveArchiveIdentity.gameBuild),
            "engine_sha256": .string(identity.engineSHA256), "game_sha256": .string(identity.gameSHA256)])
    }

    func writeStart(_ recorder: MemoryTrajectory) throws {
        try recorder.writeStart(identity: identity, initial: initial, bootstrap: bootstrap)
    }

    func record(budget: MemoryTrajectoryBudget) throws -> MemoryTrajectory {
        let recorder = MemoryTrajectory(budget: budget)
        try writeStart(recorder)
        try recorder.append(steps[0], sequence: 2, behavior: behaviors[0])
        try recorder.recordAutomatic(sequence: 3, revision: 1, steps: 1, stop: "external", responseType: "advance_result")
        try recorder.append(steps[1], sequence: 3, automaticIndex: 0)
        try recorder.append(steps[2], sequence: 4, behavior: behaviors[2])
        return recorder
    }

    func capture(budget: MemoryTrajectoryBudget, collectionIssue: Bool = false,
                 missingProducer: Bool = false) throws -> (summary: JSONValue, run: VerifiedLiveRun?) {
        let recorder = try record(budget: budget)
        if collectionIssue { recorder.recordCollectionIssues(["fixture_issue"]) }
        return try recorder.finalize(stop: "terminal", producer: missingProducer ? nil : producer)
    }

    func archive() throws -> (JSONValue, VerifiedLiveRun) {
        var lines: [Data] = []
        var assets: [String: SharedAsset] = [:]
        let writer = LiveArchiveWriter(assets: try SharedAssetStore(writeAsset: { assets[$0.id] = $0 })) { lines.append($0) }
        try writer.writeStart(identity: identity, initial: initial, bootstrap: bootstrap)
        try writer.append(steps[0], sequence: 2, behavior: behaviors[0])
        try writer.recordAutomatic(sequence: 3, revision: 1, steps: 1, stop: "external", responseType: "advance_result")
        try writer.append(steps[1], sequence: 3, automaticIndex: 0)
        try writer.append(steps[2], sequence: 4, behavior: behaviors[2])
        let summary = try writer.finalize(stop: "terminal", exit: .null, producer: producer)
        let digest = try #require(summary["archive_prefix_sha256"]?.stringValue)
        let source = try ArchiveSource(gameBuild: LiveArchiveIdentity.gameBuild, gameSHA256: identity.gameSHA256,
            engineSHA256: identity.engineSHA256, runID: identity.runID, startID: identity.startID,
            catalogID: initial.catalogID, publicationID: initial.publicationID, initialProcessProfile: .freshProcess,
            prefixSHA256: digest, terminalQualification: summary["terminal_qualification"])
        let reader = try LiveArchiveReader(catalog: catalog) { [assets] in assets[$0] }
        return (summary, try reader.read(lines: lines, source: source))
    }
}

private func known(_ value: JSONValue) -> JSONValue { .object(["state": .string("known"), "value": value]) }
