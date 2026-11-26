import AutoSpireCore
import Foundation
import Testing
@testable import AutoSpireBridge

@Suite struct ArchiveTests {
    @Test func grpoRetainsTiesAndReportsEveryOriginalSlot() throws {
        let (plan, fixtures) = try grpoFixture(scoreTarget: .victoryBinary)
        let qualified = try zip(plan.slots, fixtures).map { slot, fixture in
            try verifyGRPOSlot(plan: plan, slot: slot,
                episode: CapturedEpisode(row: fixture.episode, memoryRun: fixture.read()))
        }
        let result = assembleGRPOGroup(plan: plan, qualifications: qualified)
        #expect(result.slots.map(\.slot.groupSlot) == [0, 1])
        #expect(result.group?.planID == plan.planID)
        #expect(result.group?.scores == [1, 1])
        #expect(result.group?.runs.map(\.identity.runID) == plan.slots.map(\.runID))
        #expect(result.slots.map { $0.outcome?.result } == ["victory", "victory"])
        #expect(result.slots.map(\.steps) == [2, 2])
    }

    @Test func grpoVerificationOverlapsLaterCaptureAndCommitsInOriginalOrder() async throws {
        let (plan, fixtures) = try grpoFixture(scoreTarget: .victoryBinary, mixedStarts: true, slotCount: 3)
        let episodes = fixtures.map(\.episode)
        let captured = try fixtures.enumerated().map { index, fixture in
            try CapturedEpisode(row: fixture.episode, memoryRun: index == 2 ? nil : fixture.read())
        }
        let probe = GRPOPipelineProbe()
        let result = try await collectGRPOSlots(plan: plan, captureConcurrency: 1, preparationConcurrency: 2,
            preparationByteBudget: 1024, capture: { slot in
                if slot.groupSlot == 1 { try? await probe.waitForVerification(0) }
                await probe.recordCapture(slot.groupSlot)
                return captured[slot.groupSlot]
            }, verify: { slot, episode in
                await probe.recordVerification(slot.groupSlot)
                if slot.groupSlot == 0 { try await probe.waitForPreparation(1) }
                return try verifyGRPOSlot(plan: plan, slot: slot, episode: episode)
            }, onVerifiedRun: { index, run in
                #expect(run.identity.runID == plan.slots[index].runID)
                await probe.recordPreparation(index)
                if index == 1 { throw GRPOPipelineProbe.Failure.preparation }
            })
        let baseline = try zip(plan.slots, captured).map { slot, episode in
            try verifyGRPOSlot(plan: plan, slot: slot, episode: episode)
        }
        #expect(await probe.captured == [0, 1, 2])
        #expect(await probe.verified.sorted() == [0, 1, 2])
        #expect(await probe.prepared == [1, 0])
        #expect(result.episodes == episodes)
        #expect(result.qualification.completeRuns.map(\.identity.runID) == ["planned-0", "planned-1"])
        #expect(result.qualification.slots.map(\.failureCode) == [nil, nil, "invalid_receipt"])
        #expect(result.qualification.slots.map(\.json) == baseline.map(\.report.json))
        #expect(result.qualification.group == nil)
        #expect(result.preparationFailures == [1: "preparation"])
        #expect(result.telemetry["peak_preparation_workers"] == .number(2))
        #expect(result.telemetry["verification_jobs"] == .number(3))
        #expect(result.telemetry["preparation_jobs"] == .number(2))
        let telemetry = try #require(result.telemetry["slots"]?.arrayValue)
        let firstVerification = try #require(telemetry[0]["verification_started_ms"]?.numberValue)
        let secondCapture = try #require(telemetry[1]["capture_finished_ms"]?.numberValue)
        #expect(firstVerification < secondCapture)
    }

    @Test func grpoCancellationStopsIssuingSlotsWithBoundedPendingReceipts() async throws {
        let (plan, fixtures) = try grpoFixture(scoreTarget: .victoryBinary, slotCount: 4)
        let episodes = fixtures.map(\.episode)
        let probe = GRPOPipelineProbe()
        let collection = Task {
            try await collectGRPOSlots(plan: plan, captureConcurrency: 1, preparationConcurrency: 1,
                preparationByteBudget: 1024, capture: { slot in
                    await probe.recordCapture(slot.groupSlot)
                    return CapturedEpisode(row: episodes[slot.groupSlot])
                }, verify: { slot, _ in
                    await probe.recordVerification(slot.groupSlot)
                    try await Task.sleep(for: .seconds(3))
                    throw GRPOPipelineProbe.Failure.deadline
                }, onVerifiedRun: nil)
        }
        defer { collection.cancel() }
        try await probe.waitForCapture(1)
        try await probe.waitForVerification(0)
        collection.cancel()
        await #expect(throws: CancellationError.self) { try await collection.value }
        #expect(await probe.captured == [0, 1])
        #expect(await probe.verified == [0])
    }

    @Test func grpoOversizeTrajectoryRunsAloneAndSerialBaselineWaitsForCaptures() async throws {
        let (plan, fixtures) = try grpoFixture(scoreTarget: .victoryBinary)
        let episodes = try fixtures.enumerated().map { index, fixture in
            try CapturedEpisode(row: set(fixture.episode, "memory_trajectory_bytes", .number(index == 0 ? 12 : 4)),
                memoryRun: fixture.read())
        }
        for concurrency in [0, 2] {
            let probe = GRPOPipelineProbe()
            let result = try await collectGRPOSlots(plan: plan, captureConcurrency: concurrency == 0 ? 2 : 1,
                preparationConcurrency: concurrency, preparationByteBudget: 8, capture: { slot in
                    if concurrency == 0 && slot.groupSlot == 0 { try? await probe.waitForCapture(1) }
                    await probe.recordCapture(slot.groupSlot)
                    return episodes[slot.groupSlot]
                }, verify: { slot, episode in
                    await probe.recordVerification(slot.groupSlot)
                    if concurrency == 0 { #expect(await probe.captured == [1, 0]) }
                    if slot.groupSlot == 0 { try await probe.waitForCapture(1) }
                    return try verifyGRPOSlot(plan: plan, slot: slot, episode: episode)
                }, onVerifiedRun: { index, _ in
                    if index == 1 { throw GRPOPipelineProbe.Failure.preparation }
                })
            #expect(await probe.verified == [0, 1])
            #expect(result.qualification.group?.scores == [1, 1])
            #expect(result.preparationFailures == [1: "preparation"])
            #expect(result.telemetry["peak_preparation_workers"] == .number(1))
            #expect(result.telemetry["peak_preparation_bytes"] == .number(12))
        }
    }

    @Test func sharedAssetReadersSeePublishedRowsOnceAndRejectShortReads() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appending(path: "assets.jsonl")
        let assets = try GroupAssets(file: file)
        let fixture = try ArchiveFixture()
        let rows = Array(fixture.capture.assets.values)
        let first = try #require(rows.first)
        try assets.write(first)
        try await withThrowingTaskGroup(of: Void.self) { tasks in
            for _ in 0..<4 {
                tasks.addTask {
                    let stored = try assets.read(first.id)
                    #expect(stored == first)
                }
            }
            for row in rows {
                tasks.addTask { try assets.write(row) }
            }
            try await tasks.waitForAll()
        }
        #expect(assets.statistics["count"]?.intValue == rows.count)
        for row in rows { #expect(try assets.read(row.id) == row) }
        let truncated = try FileHandle(forWritingTo: file)
        try truncated.truncate(atOffset: 1)
        try truncated.close()
        #expect(throws: OnlineCollectionError.self) { try assets.read(first.id) }
        try assets.close()
    }

    @Test func grpoDropsWholeGroupForUnpredictableScoreOrMissingBehavior() throws {
        let (plan, fixtures) = try grpoFixture(scoreTarget: .remainingProgress, secondBehavior: false)
        let qualified = try zip(plan.slots, fixtures).map { slot, fixture in
            try verifyGRPOSlot(plan: plan, slot: slot,
                episode: CapturedEpisode(row: fixture.episode, memoryRun: fixture.read()))
        }
        let result = assembleGRPOGroup(plan: plan, qualifications: qualified)
        #expect(result.group == nil)
        #expect(result.slots.map(\.failureCode) == ["unknown_score", "missing_behavior_probability"])
        #expect(result.completeRuns.map(\.identity.runID) == plan.slots.map(\.runID))
    }

    @Test func grpoRejectsARunFromAnotherPlanEvenWithSameStartAndRunID() throws {
        let (plan, fixtures) = try grpoFixture(scoreTarget: .victoryBinary)
        let (otherPlan, otherFixtures) = try grpoFixture(scoreTarget: .remainingProgress)
        #expect(plan.startID == otherPlan.startID)
        #expect(plan.publicationID == otherPlan.publicationID)
        #expect(plan.policyID == otherPlan.policyID)
        #expect(plan.planID != otherPlan.planID)
        let replacement = otherFixtures[1]
        let editedEpisode = set(replacement.episode, "grpo_slot", plan.archiveSlot(plan.slots[1]).json)
        let episodes = [
            CapturedEpisode(row: fixtures[0].episode, memoryRun: try fixtures[0].read()),
            CapturedEpisode(row: editedEpisode, memoryRun: try replacement.read()),
        ]
        let qualified = try zip(plan.slots, episodes).map { slot, episode in
            try verifyGRPOSlot(plan: plan, slot: slot, episode: episode)
        }
        let result = assembleGRPOGroup(plan: plan, qualifications: qualified)
        #expect(result.group == nil)
        #expect(result.slots.map(\.failureCode) == [nil, "invalid_receipt"])
        #expect(result.completeRuns.count == 1)
    }

    @Test func coldGRPOProbeMustContainOnlyAttestedPreflightCommands() throws {
        let archive = try ArchiveFixture(preflight: true)
        #expect(try archive.read().identity.startup == .freshProcess)
        var rows = try archive.capture.records()
        let last = rows.index(before: rows.endIndex)
        let bootstrap = try #require(rows[last]["bootstrap"])
        var preflight = try #require(bootstrap["preflight"]?.arrayValue)
        preflight[1] = set(preflight[1], "command", .string("action"))
        rows[last] = set(rows[last], "bootstrap", set(bootstrap, "preflight", .array(preflight)))
        let reattested = try archive.rebind(rows)
        #expect(throws: LiveArchiveError.invalid("fresh process has commands preceding start without verified preflight")) {
            try archive.reader().read(lines: reattested.lines, source: reattested.source)
        }
    }

    @Test func restoresPolicyInputsAndFoldsForcedSettlement() throws {
        let archive = try ArchiveFixture()
        let run = try archive.read()
        #expect(run.initial.observation == archive.snapshots[0].observation)
        #expect(run.initial.inventoryValuesSource == "native_inventory_tooltip_v1")
        #expect(run.policyDecisions.count == 1)
        let decision = try #require(run.policyDecisions.first)
        #expect(decision.input.decision.ref.revision == 0)
        #expect(decision.input.history.count == 0)
        #expect(decision.input.decision.actions?.roots == [.finite(.endTurn), .finite(.openChest)])
        #expect(decision.action == .endTurn)
        #expect(decision.behavior?.logProbability == -0.5)
        #expect(run.transitions.map(\.execution.substantive) == [true, false])
        #expect(run.transitions.map(\.execution.automatic) == [false, false])
        #expect(run.transitions.map(\.before.ref.revision) == [0, 1])
        #expect(run.transitions.map(\.after.ref.revision) == [1, 2])
        #expect(run.transitions.map(\.continuity) == [.unobserved, .unobserved])
        #expect(run.settledHistory.count == 1)
        let settled = try #require(run.settledHistory.entries(after: 0).first)
        #expect(settled.before.revision == 0)
        #expect(settled.after.revision == 2)
        #expect(settled.nextObservation == archive.snapshots[2].observation)
        #expect(settled.disclosures.map { $0["kind"] } == [.string("notice"), .string("dialogue")])
        #expect(settled.disclosures.first?["event_page"]?["event_id"] == .string("EVENT.SAMPLE"))
        #expect(settled.disclosures.last?["source"] == .string("RELIC.WHISPERING_EARRING"))
        #expect(settled.disclosures.last?["loc_key"] == .string("WHISPERING_EARRING.approval"))
        #expect(try run.score(.victoryBinary) == 1)
        #expect(try run.score() == nil)
        #expect(archive.capture.assets.count == 1)
    }

    @Test func trainingArchiveOmitsDisplayContentAndVerifiesAtReplay() throws {
        let archive = try ArchiveFixture()
        #expect(archive.capture.assets.values.map(\.kind) == [.deck])
        #expect(!archive.capture.lines.contains { String(decoding: $0, as: UTF8.self).contains("Human-only") })
        #expect(try archive.reader().catalog == archive.catalog)
        var rows = try archive.capture.records()
        #expect(rows[0]["model_observation"] == .string(ModelObservationProjection.schema))
        let snapshot = try #require(rows[2]["snapshot"])
        let observation = try #require(snapshot["observation"])
        let scene = try #require(observation["scene"])
        let edited = set(observation, "scene", set(scene, "title", known(.string("Human-only forged scene"))))
        rows[2] = set(rows[2], "snapshot", set(snapshot, "observation", edited))
        let reattested = try archive.rebind(rows)
        #expect(throws: LiveArchiveError.invalid("archive snapshot does not use the structured model observation")) {
            try archive.reader().read(lines: reattested.lines, source: reattested.source)
        }
    }

    @Test func restoresOrderedAutomaticBatchWithKnownProgress() throws {
        let archive = try ArchiveFixture(automatic: true)
        let run = try archive.read()
        #expect(run.transitions.map(\.sequence) == [2, 2])
        #expect(run.transitions.map(\.automaticIndex) == [0, 1])
        #expect(run.transitions.map(\.execution.automatic) == [true, true])
        #expect(run.policyDecisions.isEmpty)
        #expect(run.settledHistory.count == 0)
        #expect(try run.score() == 1 / 191.0)
        #expect(archive.summary["native_progress"]?["measured"]?["floors_by_act"] == .array([.number(1), .number(0), .number(0)]))
        let original = try archive.capture.records()
        var rows = original
        rows[4] = set(rows[4], "automatic_index", .number(2))
        let reattested = try archive.rebind(rows)
        #expect(throws: LiveArchiveError.invalid("broken native command or revision attribution")) {
            try archive.reader().read(lines: reattested.lines, source: reattested.source)
        }

        rows = original
        let summaryIndex = rows.count - 1
        let batches = try #require(rows[summaryIndex]["automatic_advance_batches"]?.arrayValue)
        rows[summaryIndex] = set(rows[summaryIndex], "automatic_advance_batches", .array([
            set(batches[0], "revision", .number(1))
        ]))
        #expect(throws: LiveArchiveError.invalid("summary disagrees with the completed action stream")) {
            try archive.read(rows.map(line))
        }

        rows = original
        let wire = try #require(batches[0]["wire"])
        rows[summaryIndex] = set(rows[summaryIndex], "automatic_advance_batches", .array([
            set(batches[0], "wire", set(wire, "response_type", .string("error")))
        ]))
        #expect(throws: LiveArchiveError.invalid("summary has an invalid automatic advance batch")) {
            try archive.read(rows.map(line))
        }
    }

    @Test(arguments: ["error", nil] as [String?])
    func unqualifiedAutomaticWritesRecordTheActualReply(_ responseType: String?) throws {
        let archive = try ArchiveFixture(automatic: true)
        let writer = LiveArchiveWriter(assets: try SharedAssetStore(writeAsset: { _ in }), write: { _ in })
        try writer.writeStart(identity: archive.identity, initial: archive.snapshots[0], bootstrap: .object([:]))
        let stop = responseType == nil ? "interrupted" : "rejected"
        try writer.recordAutomatic(sequence: 2, revision: 0, steps: 0, stop: stop, responseType: responseType)
        let summary = try writer.finalize(stop: stop, exit: .null, processRetained: responseType != nil)
        let batch = try #require(summary["automatic_advance_batches"]?.arrayValue?.first)
        #expect(batch["wire"]?["response_type"] == (responseType.map(JSONValue.string) ?? .null))
        #expect(summary["terminal_qualification"] == nil)
    }

    @Test func verifiesTheIndependentDigestOfExactLineBytes() throws {
        let archive = try ArchiveFixture()
        var lines = archive.capture.lines
        lines[2].insert(0x20, at: 0)
        #expect(throws: LiveArchiveError.invalid("archive prefix digest disagrees with independent source")) {
            try archive.read(lines)
        }

        var rows = try archive.capture.records()
        rows[rows.count - 1] = set(rows[rows.count - 1], "archive_prefix_sha256", .string(String(repeating: "0", count: 64)))
        #expect(throws: LiveArchiveError.invalid("summary archive prefix digest disagrees with persisted rows")) {
            try archive.read(rows.map(line))
        }

        lines = archive.capture.lines
        lines[lines.count - 1].removeLast()
        #expect(throws: LiveArchiveError.invalid("expected exact LF-delimited JSONL row bytes")) {
            try archive.read(lines)
        }
        #expect(throws: LiveArchiveError.invalid("archive has extra data or does not end at a confirmed terminal")) {
            try archive.read(archive.capture.lines + [lines[0]])
        }
    }

    @Test func streamsFilesAcrossReadBoundariesAndRejectsTruncation() throws {
        let archive = try ArchiveFixture()
        var rows = try archive.capture.records()
        rows[2] = set(rows[2], "observation_gaps", .array([.string(String(repeating: "q", count: 72 * 1024))]))
        let reattested = try archive.rebind(rows)
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        let data = reattested.lines.reduce(into: Data()) { $0.append($1) }
        try data.write(to: file)
        let reader = try archive.reader()
        #expect(try reader.read(file: file, source: reattested.source).transitions.count == 2)
        try data.dropLast().write(to: file)
        #expect(throws: LiveArchiveError.invalid("truncated JSONL row")) {
            try reader.read(file: file, source: reattested.source)
        }
    }

    @Test func validatesCatalogAndSharedAssetContent() throws {
        let archive = try ArchiveFixture()
        #expect(throws: LiveArchiveError.invalid("definition catalog content disagrees with its identity")) {
            _ = try LiveArchiveReader(catalog: set(archive.catalog, "categories", .array([.null]))) { _ in nil }
        }
        let missingAssets = try LiveArchiveReader(catalog: archive.catalog) { _ in nil }
        #expect(throws: SharedAssetError.self) {
            try missingAssets.read(lines: archive.capture.lines, source: archive.source())
        }
        let entry = try #require(archive.capture.assets.values.first)
        let swapped = SharedAsset(id: entry.id, kind: entry.kind, value: set(entry.value, "groups", .array([.null])))
        let substituted = try LiveArchiveReader(catalog: archive.catalog) { _ in swapped }
        #expect(throws: SharedAssetError.self) {
            try substituted.read(lines: archive.capture.lines, source: archive.source())
        }
    }

    @Test func validatesActionsRevisionsAndNativeReceiptAttribution() throws {
        let archive = try ArchiveFixture()
        let original = try archive.capture.records()
        var rows = original
        rows[4] = set(rows[4], "action", CompleteAction.openChest.json)
        let illegal = try archive.rebind(rows)
        #expect(throws: LiveArchiveError.invalid("action is outside the preceding published legal domain")) {
            try archive.reader().read(lines: illegal.lines, source: illegal.source)
        }

        rows = original
        let evidence = try #require(rows[4]["evidence"])
        rows[4] = set(rows[4], "evidence", set(evidence, "after_cli_revision", .string("native-0")))
        let repeated = try archive.rebind(rows)
        #expect(throws: PolicyHistoryError.invalidReceipt("Successor did not bind a new decision in this run")) {
            try archive.reader().read(lines: repeated.lines, source: repeated.source)
        }

        rows = original
        rows[4] = set(rows[4], "evidence", set(evidence, "producer_id", .string(String(repeating: "f", count: 64))))
        let wrongProducer = try archive.rebind(rows)
        #expect(throws: LiveArchiveError.invalid("broken native command or revision attribution")) {
            try archive.reader().read(lines: wrongProducer.lines, source: wrongProducer.source)
        }
    }

    @Test func reusedProcessRequiresIndependentPerRunIsolationProof() throws {
        let archive = try ArchiveFixture(reused: true)
        let source = try archive.source()
        #expect(source.initialProcessProfile == .verifiedProfileReset)
        #expect(try archive.read().transitions.first?.sequence == 22)
        #expect(source.terminalQualification?["run_progress_scope"] == .string("per_run_v1"))

        let unverified = try ArchiveFixture(reused: true, perRunScope: false)
        #expect(unverified.summary["terminal_qualification"] == nil)
        #expect(throws: LiveArchiveError.self) { try unverified.source() }
        let withoutScope = try unverified.rebind(unverified.capture.records())
        #expect(throws: LiveArchiveError.invalid("reused process lacks attested per-run progress isolation")) {
            try unverified.reader().read(lines: withoutScope.lines, source: withoutScope.source)
        }
    }

    @Test func abandonedReceiptsReuseObservationAndRemainNontraining() throws {
        let archive = try ArchiveFixture(abandoned: true)
        let rows = try archive.capture.records()
        #expect(rows[3]["receipt"]?["observed"]?["kind"] == .string("before_observation"))
        #expect(rows[3]["receipt"]?["observed"]?["revision"] == .number(0))
        #expect(archive.summary["terminal_qualification"] == nil)
        #expect(archive.summary["counts"]?["abandoned"] == .number(1))
        #expect(archive.summary["continuous_terminal_runs"] == .number(0))
        let reattested = try archive.rebind(rows)
        #expect(throws: LiveArchiveError.invalid("expected a committed action before the unique final terminal")) {
            try archive.reader().read(lines: reattested.lines, source: reattested.source)
        }
    }

    @Test func confirmedTerminalSurvivesShutdownFailureAndBudgetStillCannotQualify() throws {
        let terminated = try ArchiveFixture(abnormalExit: true)
        #expect(terminated.summary["exit"]?["signal"] == .string("SIGKILL"))
        #expect(terminated.summary["verified_training_eligible_runs"] == .number(1))
        #expect(try terminated.read().outcome.result == "victory")

        let discarded = try ArchiveFixture(budget: true)
        #expect(discarded.summary["process_retained"] == .bool(true))
        #expect(discarded.summary["stop"] == .string("budget"))
        #expect(discarded.summary["terminal_qualification"] == nil)
        #expect(discarded.summary["verified_training_eligible_runs"] == .number(0))
    }

    @Test func retainsHeldInterruptionWithoutAnotherNativeWrite() throws {
        let archive = try ArchiveFixture(interrupted: true)
        let rows = try archive.capture.records()
        #expect(rows[4]["receipt"]?["observed"]?["revision"] == .number(1))
        #expect(rows[4]["receipt"]?["reason"]?["code"] == .string("unsupported_decision"))
        #expect(archive.summary["counts"]?["attempts"] == .number(2))
        #expect(archive.summary["counts"]?["native_action_writes"] == .number(1))
        #expect(archive.summary["counts"]?["interrupted"] == .number(1))
        #expect(archive.summary["terminal_qualification"] == nil)
    }
}

private final class ArchiveFixtureCapture {
    var lines: [Data] = []
    var assets: [String: SharedAsset] = [:]

    func records() throws -> [JSONValue] {
        let decoder = JSONDecoder()
        return try lines.map { try decoder.decode(JSONValue.self, from: $0) }
    }
}

private struct ArchiveFixture {
    let capture = ArchiveFixtureCapture()
    let catalog: JSONValue
    let identity: LiveArchiveIdentity
    let snapshots: [DecisionSnapshot]
    let summary: JSONValue

    init(automatic: Bool = false, reused: Bool = false, perRunScope: Bool = true, preflight: Bool = false,
         abandoned: Bool = false, interrupted: Bool = false, abnormalExit: Bool = false, budget: Bool = false,
         run: String = "archive-fixture",
         grpoSlot: GrpoArchiveSlot? = nil, recordBehavior: Bool = true) throws {
        let catalogContents = JSONValue.object([
            "game_build": .string(LiveArchiveIdentity.gameBuild), "definitions": .array([]), "categories": .array([]),
            "parameter_sources_id": .string(String(repeating: "a", count: 64)), "accepted_tag_vocabulary": .array([]),
        ])
        let catalogID = try contentID(kind: "definition_catalog", value: catalogContents)
        catalog = set(catalogContents, "id", .string(catalogID))
        let startup: ArchiveStartup = reused ? .reusedProcess : .freshProcess
        let engine = String(repeating: "e", count: 64)
        let game = LiveArchiveIdentity.originalGameSHA256
        let policy = "fixture-policy"
        let runIdentity = try LiveArchiveIdentity(runID: run, engineSHA256: engine, gameSHA256: game,
            seed: "TEST", character: "Ironclad", ascension: 0, actPool: "legacy_default", locale: "en",
            progressProfile: .object(["source": .string("isolated_default")]), startup: startup, policyID: policy,
            grpoSlot: grpoSlot)
        identity = runIdentity
        let publication = try runIdentity.publicationID(catalogID: catalogID)
        let unknown = JSONValue.object(["state": .string("unknown")])
        let display = JSONValue.object(["kind": .string("inline"), "value": .object([
            "title": known(.array([.object(["kind": .string("text"), "text": .string("Human-only audit text")])])),
            "description": unknown, "notes": unknown,
        ])])
        let deck = known(.object(["kind": .string("inline"), "value": .object([
            "groups": .array([.object([
                "description": .object(["definition": known(.string("CARD.BASH")), "face": known(display)]),
                "views": unknown, "count": .number(1),
            ])]), "display_order": unknown, "sequence": unknown,
        ])]))
        func snapshot(_ revision: Int, scene: JSONValue, legal: [CompleteAction] = []) throws -> DecisionSnapshot {
            let observation = JSONValue.object([
                "scene": scene, "player": .object(["character": known(.string("CHARACTER.IRONCLAD")),
                    "ascension": known(.number(0)), "act": known(.number(1)), "deck": deck]),
            ])
            return DecisionSnapshot(ref: .init(runID: run, revision: revision), nativeRevision: "native-\(revision)",
                catalogID: catalogID, publicationID: publication, observation: observation,
                actions: legal.isEmpty ? nil : try ActionSpace(roots: legal.map(ActionRoot.finite)),
                cardRefScope: "combat_decision_v1", inventoryValuesSource: "native_inventory_tooltip_v1")
        }
        let combat = JSONValue.object(["type": .string("combat"), "room_type": known(.string("Monster"))])
        let before = try automatic
            ? snapshot(0, scene: .object(["type": .string("rewards"), "entries": known(.array([]))]),
                       legal: [.leave(.rewards)])
            : snapshot(0, scene: combat, legal: [.endTurn, .openChest])
        let middle = try automatic
            ? snapshot(1, scene: .object(["type": .string("map")]), legal: [.travel(row: 1, col: 2)])
            : snapshot(1, scene: combat, legal: [.endTurn])
        let terminal = try snapshot(2, scene: .object(["type": .string("terminal"), "result": .string("victory")]))
        snapshots = [before, middle, terminal]

        let sink = capture
        let store = try SharedAssetStore(writeAsset: { sink.assets[$0.id] = $0 })
        let writer = LiveArchiveWriter(assets: store) { sink.lines.append($0) }
        let start = reused ? 21 : preflight ? 3 : 1
        var evidence: [String: JSONValue] = [
            "ready": .object(["type": .string("ready")]),
            "start": .object(["command": .string("start_run"), "sequence": .number(Double(start)),
                             "response_type": .string("decision")]),
        ]
        evidence["run_start"] = runIdentity.startReceipt
        if preflight {
            evidence["preflight"] = .array([
                .object(["sequence": .number(1), "command": .string("autospire_grpo_start"),
                         "response_type": .string("grpo_start")]),
                .object(["sequence": .number(2), "command": .string("autospire_static_catalog"),
                         "response_type": .string("static_catalog")]),
            ])
        }
        let exit = JSONValue.object(abnormalExit
            ? ["code": .null, "signal": .string("SIGKILL")]
            : ["code": .number(0), "signal": .null])
        try writer.writeStart(identity: runIdentity, initial: before, bootstrap: .object(evidence))
        let first = ActionSubmission(before: before.ref, requestID: "step-0", action: automatic ? .leave(.rewards) : .endTurn)
        if abandoned {
            try writer.append(.init(submission: first, status: .abandoned, previousNativeRevision: before.nativeRevision,
                 observed: before.observation), sequence: start + 1)
            summary = try writer.finalize(stop: "abandoned", exit: exit)
            return
        }

        let zero = NativeProgress.known(.init(floorsByAct: [0, 0, 0], bossesByAct: [0, 0, 0]))
        let floor = NativeProgress.known(.init(floorsByAct: [1, 0, 0], bossesByAct: [0, 0, 0]))
        let firstEvidence = ExecutionEvidence(archiveProgress: automatic ? zero : .unknown, disclosures: [],
            disclosureCoverage: .notProvided)
        let secondEvidence = ExecutionEvidence(archiveProgress: automatic ? floor : .unknown,
            disclosures: [
                .object(["kind": .string("notice"), "content": display, "event_page": .object([
                    "event_id": .string("EVENT.SAMPLE"), "page_key": .string("SAMPLE.page"), "language": .string("en"),
                ])]),
                .object(["kind": .string("dialogue"), "content": display]),
                .object(["kind": .string("dialogue"), "content": display,
                    "source": .string("RELIC.WHISPERING_EARRING"), "speaker": .string("player"), "loc_table": .string("relics"),
                    "loc_key": .string("WHISPERING_EARRING.approval"), "language": .string("en")]),
            ], disclosureCoverage: .partial)
        try writer.append(.init(submission: first, status: .advanced, previousNativeRevision: before.nativeRevision,
             next: middle, nativeCommand: .object([:]), evidence: firstEvidence,
             substantive: !automatic, automatic: automatic, producerID: engine), sequence: start + 1,
             automaticIndex: automatic ? 0 : nil,
             behavior: automatic || !recordBehavior ? nil : ArchiveBehavior(policyID: policy, logProbability: -0.5))
        if budget {
            summary = try writer.finalize(stop: "budget", exit: .null, processRetained: true)
            return
        }
        let last = ActionSubmission(before: middle.ref, requestID: "step-1",
            action: automatic ? .travel(row: 1, col: 2) : .endTurn)
        if interrupted {
            let reason = SessionInterruption(code: .unsupportedDecision, detail: "missing native route")
            try writer.append(.init(submission: last, status: .interrupted, previousNativeRevision: middle.nativeRevision,
                 observed: middle.observation, interruption: reason), sequence: start + 1)
            summary = try writer.finalize(stop: "interrupted", failure: .string(reason.detail), exit: exit)
            return
        }
        try writer.append(.init(submission: last, status: .terminal, previousNativeRevision: middle.nativeRevision,
             next: terminal, nativeCommand: .object([:]), evidence: secondEvidence, automatic: automatic,
             outcomeSource: "run_ended_victory", producerID: engine), sequence: start + (automatic ? 1 : 2),
             automaticIndex: automatic ? 1 : nil)
        if automatic {
            try writer.recordAutomatic(sequence: start + 1, revision: 0, steps: 2, stop: "terminal",
                responseType: "advance_result")
        }
        summary = try writer.finalize(stop: "terminal", exit: reused ? .null : exit, processRetained: reused,
            producer: .object(["producer": .string("local_fork_release_v1"), "game_build": .string(LiveArchiveIdentity.gameBuild),
                               "engine_sha256": .string(engine), "game_sha256": .string(game)]),
            runProgressScope: reused && perRunScope ? "per_run_v1" : nil)
    }

    var episode: JSONValue {
        let reused = identity.startup == .reusedProcess
        var fields: [String: JSONValue] = [
            "run_id": .string(identity.runID), "start_id": .string(identity.startID),
            "engine": .string(identity.engineSHA256), "game": .string(identity.gameSHA256),
            "reuse_started": .bool(reused), "cold_process_ready": .bool(!reused),
            "stop": summary["stop"] ?? .null,
            "terminal_qualification": summary["terminal_qualification"] ?? .null,
        ]
        fields["grpo_slot"] = identity.grpoSlot?.json
        return .object(fields)
    }

    func source() throws -> ArchiveSource {
        try ArchiveSource(trustedEpisode: episode)
    }

    func reader() throws -> LiveArchiveReader {
        try LiveArchiveReader(catalog: catalog) { [assets = capture.assets] in assets[$0] }
    }

    func read(_ lines: [Data]? = nil) throws -> VerifiedLiveRun {
        try reader().read(lines: lines ?? capture.lines, source: source())
    }

    func rebind(_ rows: [JSONValue]) throws -> (lines: [Data], source: ArchiveSource) {
        let snapshot = snapshots[0]
        var lines = try rows.dropLast().map(line)
        let digest = sha256Hex(lines.reduce(into: Data()) { $0.append($1) })
        let summary = set(set(rows[rows.count - 1], "terminal_qualification", nil), "archive_prefix_sha256", .string(digest))
        lines.append(try line(summary))
        let source = try ArchiveSource(gameBuild: LiveArchiveIdentity.gameBuild,
            gameSHA256: identity.gameSHA256, engineSHA256: identity.engineSHA256, runID: identity.runID,
            startID: identity.startID, catalogID: snapshot.catalogID, publicationID: snapshot.publicationID,
            initialProcessProfile: identity.startup.sourceProfile, prefixSHA256: digest)
        return (lines, source)
    }
}

private func grpoFixture(
    scoreTarget: ArchiveScoreTarget, secondBehavior: Bool = true, mixedStarts: Bool = false, slotCount: Int = 2
) throws -> (GrpoGroupPlan, [ArchiveFixture]) {
    let baseline = try ArchiveFixture()
    let slots = (0..<slotCount).map { index in
        GrpoGroupPlan.Slot(groupSlot: index, runID: "planned-\(index)", policySeed: UInt64(index))
    }
    let plan = try GrpoGroupPlan(start: baseline.identity, catalogID: baseline.snapshots[0].catalogID,
        scoreTarget: scoreTarget, slots: slots)
    let fixtures = try slots.map { slot in
        try ArchiveFixture(reused: mixedStarts && slot.groupSlot == 1, preflight: mixedStarts && slot.groupSlot == 0,
            run: slot.runID, grpoSlot: plan.archiveSlot(slot),
            recordBehavior: slot.groupSlot == 0 || secondBehavior)
    }
    return (plan, fixtures)
}

private actor GRPOPipelineProbe {
    enum Failure: Error { case deadline, preparation }

    private(set) var captured: [Int] = []
    private(set) var verified: [Int] = []
    private(set) var prepared: [Int] = []

    func recordCapture(_ index: Int) { captured.append(index) }
    func recordVerification(_ index: Int) { verified.append(index) }
    func recordPreparation(_ index: Int) { prepared.append(index) }

    func waitForCapture(_ index: Int) async throws { try await wait { captured.contains(index) } }
    func waitForVerification(_ index: Int) async throws { try await wait { verified.contains(index) } }
    func waitForPreparation(_ index: Int) async throws { try await wait { prepared.contains(index) } }

    private func wait(_ condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(2)
        while !condition() {
            guard ContinuousClock.now < deadline else { throw Failure.deadline }
            try await Task.sleep(for: .milliseconds(1))
        }
    }
}

private func known(_ value: JSONValue) -> JSONValue {
    .object(["state": .string("known"), "value": value])
}

private func set(_ value: JSONValue, _ key: String, _ field: JSONValue?) -> JSONValue {
    var fields = value.objectValue ?? [:]
    fields[key] = field
    return .object(fields)
}

private func line(_ value: JSONValue) throws -> Data {
    Data((try canonicalJSON(value) + "\n").utf8)
}

