import AutoSpireCore
import CryptoKit
import Foundation

/// Writes one JSONL run. Use a session-scoped asset store and a sink that writes all supplied bytes.
public final class LiveArchiveWriter {
    private let assets: SharedAssetStore
    private let write: (Data) throws -> Void
    private var prefix = SHA256()
    private var identity: LiveArchiveIdentity?
    private var bootstrap: JSONValue?
    private var current: DecisionSnapshot?
    private var timeline: [ArchiveSequence] = []
    private var automatic: [Int: ArchiveAutomaticBatch] = [:]
    private var nativeRevisions: Set<String> = []
    private var requestIDs: Set<String> = []
    private var collectionIssues: Set<String> = []
    private var lastStatus: SessionStatus?
    private var outcome: ArchiveOutcome?
    private var allTransitionsAttested = true
    private var knownProgressSteps = 0
    private var floorCounts = [0, 0, 0]
    private var bossCounts = [0, 0, 0]
    private var finalized = false
    private var writeFailed = false

    public init(assets: SharedAssetStore, write: @escaping (Data) throws -> Void) {
        self.assets = assets
        self.write = write
    }

    public func writeStart(identity: LiveArchiveIdentity, initial: DecisionSnapshot, bootstrap: JSONValue) throws {
        guard self.identity == nil, !writeFailed, !finalized, bootstrap.objectValue != nil,
              initial.ref == DecisionRef(runID: identity.runID, revision: 0), initial.actions != nil,
              initial.observation["scene"]?["type"]?.nonemptyWireString != nil,
              initial.observation["scene"]?["type"] != .string("terminal"),
              initial.publicationID == (try identity.publicationID(catalogID: initial.catalogID)),
              !initial.nativeRevision.isEmpty else {
            throw LiveArchiveError.invalid("invalid archive writer start")
        }
        try archiveValidatePlayer(initial, identity: identity)
        if let issue = try PolicyHistory(initial: initial).firstIssue { collectionIssues.insert(issue.code.rawValue) }
        let packed = try assets.writeSnapshot(archiveSnapshotJSON(initial)).snapshot
        try persist(identity.json)
        try persist(.object([
            "type": .string("definition_catalog_ref"), "catalog_id": .string(initial.catalogID),
            "file": .string(LiveArchiveIdentity.catalogFilename),
        ]))
        try persist(.object(["type": .string("initial"), "snapshot": packed, "interruption": .null]))
        self.identity = identity
        self.bootstrap = bootstrap
        current = initial
        nativeRevisions.insert(initial.nativeRevision)
    }

    public func recordAutomatic(sequence: Int, revision: Int, steps: Int, stop: String, responseType: String?) throws {
        guard identity != nil, !writeFailed, !finalized, automatic[sequence] == nil,
              sequence > 0, sequence <= 9_007_199_254_740_991,
              revision >= 0, revision <= 9_007_199_254_740_991, (0...32).contains(steps), !stop.isEmpty else {
            throw LiveArchiveError.invalid("invalid or repeated automatic advance metadata")
        }
        automatic[sequence] = ArchiveAutomaticBatch(sequence: sequence, revision: revision, steps: steps,
            stop: stop, responseType: responseType)
    }

    public func recordCollectionIssues(_ issues: [String]) {
        collectionIssues.formUnion(issues)
    }

    public func append(
        _ result: SessionResult, sequence: Int, automaticIndex: Int? = nil, behavior: ArchiveBehavior? = nil
    ) throws {
        guard let identity, let before = current, !writeFailed, !finalized,
              lastStatus != .terminal, lastStatus != .abandoned, lastStatus != .interrupted,
              result.submission.before == before.ref, !result.submission.requestID.isEmpty,
              !requestIDs.contains(result.submission.requestID),
              result.automatic == (automaticIndex != nil) else {
            throw LiveArchiveError.invalid("archive action does not follow its current decision")
        }
        let at = ArchiveSequence(sequence: sequence, automaticIndex: automaticIndex,
            substantive: result.substantive, status: result.status, commandSent: result.nativeCommand != nil)
        guard at.follows(timeline.last) else { throw LiveArchiveError.invalid("invalid archive command sequence") }
        if let behavior {
            guard result.substantive, !result.automatic, behavior.policyID == identity.policyID else {
                throw LiveArchiveError.invalid("recorded behavior disagrees with the collection policy")
            }
        }
        var receipt: [String: JSONValue] = [
            "before": archiveDecisionRefJSON(before.ref), "request_id": .string(result.submission.requestID),
            "status": .string(result.status.rawValue),
        ]
        let committed = result.status == .advanced || result.status == .terminal
        let outcome = ArchiveOutcome(result)
        var execution = evidenceJSON(for: result)
        if committed {
            guard let next = result.next, let evidence = result.evidence,
                  result.previousNativeRevision == before.nativeRevision,
                  before.ref.revision < 9_007_199_254_740_991,
                  next.ref == DecisionRef(runID: before.ref.runID, revision: before.ref.revision + 1),
                  next.catalogID == before.catalogID, next.publicationID == before.publicationID,
                  !next.nativeRevision.isEmpty, !nativeRevisions.contains(next.nativeRevision),
                  (next.actions == nil) == (result.status == .terminal),
                  (next.observation["scene"]?["type"] == .string("terminal")) == (result.status == .terminal),
                  result.status != .terminal || outcome != nil,
                  let actions = before.actions, actions.root(for: result.submission.action) != nil,
                  result.substantive == (!result.automatic && actions.hasChoice),
                  !result.automatic || archiveIsAutomatic(before, action: result.submission.action)
            else { throw LiveArchiveError.invalid("committed receipt disagrees with its decision or successor") }
            try archiveValidatePlayer(next, identity: identity)
            receipt["continuity"] = ArchiveContinuity.unobserved.json
            receipt["progress"] = evidence.progress.value
            receipt["disclosures"] = .array(ModelObservationProjection.disclosures(evidence.disclosures))
            receipt["next"] = try assets.writeSnapshot(archiveSnapshotJSON(next)).snapshot
            receipt["outcome_source"] = result.outcomeSource.map(JSONValue.string)
            execution["after_cli_revision"] = .string(next.nativeRevision)
        } else {
            guard result.next == nil else { throw LiveArchiveError.invalid("noncommitted receipt has a successor") }
            if let observation = result.observed {
                receipt["observed"] = ModelObservationProjection.observation(observation)
            }
            if let interruption = result.interruption {
                var reason: [String: JSONValue] = ["code": .string(interruption.code.rawValue),
                                                  "detail": .string(interruption.detail)]
                reason["diagnostic"] = interruption.diagnostic
                receipt["reason"] = .object(reason)
            }
            if let rejection = result.rejection {
                receipt["code"] = .string(rejection.code.rawValue)
                receipt["detail"] = .string(rejection.detail)
            }
        }
        let rawReceipt = packCLIReceipt(.object(receipt), before: archiveSnapshotJSON(before),
            observationIsReused: result.status == .abandoned || result.status == .interrupted)
        var row: [String: JSONValue] = [
            "type": .string("step"), "sequence": .number(Double(sequence)),
            "action": result.submission.action.json, "behavior": behavior?.json ?? .null,
            "receipt": rawReceipt, "evidence": .object(execution),
        ]
        if let automaticIndex { row["automatic_index"] = .number(Double(automaticIndex)) }
        try persist(.object(row))
        timeline.append(at)
        requestIDs.insert(result.submission.requestID)
        lastStatus = result.status
        if let outcome { self.outcome = outcome }
        if let next = result.next {
            current = next
            nativeRevisions.insert(next.nativeRevision)
            if case .known(let milestones)? = result.evidence?.progress {
                knownProgressSteps += 1
                floorCounts = zip(floorCounts, milestones.floorsByAct).map(+)
                bossCounts = zip(bossCounts, milestones.bossesByAct).map(+)
            }
        }
        if let evidence = result.evidence {
            collectionIssues.formUnion(evidence.collectionIssues)
        }
        if committed && result.producerID != identity.engineSHA256 { allTransitionsAttested = false }
    }

    @discardableResult public func finalize(
        stop: String,
        failure: JSONValue? = nil,
        exit: JSONValue,
        processRetained: Bool = false,
        producer: JSONValue? = nil,
        runProgressScope: String? = nil,
        nativeInterruption: SessionInterruption? = nil
    ) throws -> JSONValue {
        guard let identity, let bootstrap, let current, !writeFailed, !finalized, !stop.isEmpty,
              (stop == "terminal") == (lastStatus == .terminal) else {
            throw LiveArchiveError.invalid("invalid archive finalization")
        }
        let digest = archiveDigestHex(prefix.finalize())
        let batches = automatic.values.sorted { $0.sequence < $1.sequence }.map(\.json)
        let committed = timeline.filter { $0.status == .advanced || $0.status == .terminal }
        let substantive = committed.filter(\.substantive).count
        let autoSteps = committed.filter { $0.automaticIndex != nil }.count
        let direct = timeline.filter { $0.automaticIndex == nil }
        let terminal = lastStatus == .terminal && committed.count == timeline.count && !timeline.isEmpty
        let policyFailed = stop == "policy_failure"
        let automaticInterruptions = automatic.values.filter { $0.stop == "interrupted" }.count
        let measuredProgress = NativeMilestones(floorsByAct: floorCounts, bossesByAct: bossCounts).value
        var summary: [String: JSONValue] = [
            "type": .string("summary"), "archive_prefix_sha256": .string(digest), "bootstrap": bootstrap,
            "stop": .string(stop), "failure": policyFailed ? .null : failure ?? .null,
            "policy_failure": policyFailed ? failure ?? .null : .null, "exit": exit,
            "process_retained": .bool(processRetained), "terminal": outcome?.json ?? .null,
            "continuous_terminal_runs": .number(terminal ? 1 : 0),
            "automatic_advance_batches": .array(batches), "steps": .array(timeline.map(\.json)),
            "counts": .object([
                "native_action_writes": .number(Double(direct.filter(\.commandSent).count)),
                "attempts": .number(Double(direct.count)), "automatic_advance_writes": .number(Double(batches.count)),
                "automatic_steps": .number(Double(autoSteps)), "trusted_successors": .number(Double(committed.count)),
                "substantive": .number(Double(substantive)), "forced": .number(Double(committed.count - substantive)),
                "rejected": statusCount(.rejected), "interrupted": statusCount(.interrupted, plus: automaticInterruptions),
                "abandoned": statusCount(.abandoned), "policy_failures": .number(policyFailed ? 1 : 0),
                "duplicated_requests": .number(0),
            ]),
            "native_progress": .object(["known_steps": .number(Double(knownProgressSteps)),
                                       "unknown_steps": .number(Double(committed.count - knownProgressSteps)),
                                       "measured": measuredProgress]),
        ]
        if !collectionIssues.isEmpty { summary["collection_issues"] = .array(collectionIssues.sorted().map(JSONValue.string)) }
        summary["native_failure_diagnostic"] = nativeInterruption?.diagnostic
        if terminal, (failure == nil || failure == .null), allTransitionsAttested,
           collectionIssues.isEmpty, let outcome, let producer,
           let qualification = archiveQualification(
                producer: producer, identity: identity, snapshot: current, digest: digest, timeline: timeline,
                substantive: substantive, outcome: outcome, scope: runProgressScope
           ) {
            try archiveValidateTimeline(
                .object(summary), timeline: timeline, sourceProfile: identity.startup.sourceProfile
            )
            summary["terminal_qualification"] = qualification
        }
        let qualified = summary["terminal_qualification"] != nil
        summary["training_qualification"] = .string(qualified ? "eligible: victory-binary-v1" :
            collectionIssues.isEmpty ? "ineligible: missing attestation or continuous terminal" : "excluded: collection issues")
        summary["verified_training_eligible_runs"] = .number(qualified ? 1 : 0)
        summary["verified_training_eligible_decisions"] = .number(qualified ? Double(substantive) : 0)
        let row = JSONValue.object(summary)
        try persist(row, includeInPrefix: false)
        finalized = true
        return row
    }

    private func statusCount(_ status: SessionStatus, plus additional: Int = 0) -> JSONValue {
        .number(Double(timeline.filter { $0.status == status }.count + additional))
    }

    private func evidenceJSON(for result: SessionResult) -> [String: JSONValue] {
        let evidence = result.evidence
        var fields: [String: JSONValue] = [
            "producer_id": result.producerID.map(JSONValue.string) ?? .null,
            "before_cli_revision": result.previousNativeRevision.map(JSONValue.string) ?? .null,
            "after_cli_revision": .null,
            "ordered_continuity": .string("not_provided"),
            "disclosures": .string(evidence?.disclosureCoverage.rawValue ?? "not_provided"),
        ]
        if let evidence, !evidence.disclosureSources.isEmpty {
            fields["disclosure_sources"] = .array(evidence.disclosureSources.map(JSONValue.string))
        }
        if let evidence, !evidence.collectionIssues.isEmpty {
            fields["collection_issues"] = .array(evidence.collectionIssues.map(JSONValue.string))
        }
        return fields
    }

    private func persist(_ row: JSONValue, includeInPrefix: Bool = true) throws {
        let data = Data((try canonicalJSON(row) + "\n").utf8)
        do { try write(data) } catch {
            writeFailed = true
            throw error
        }
        if includeInPrefix { prefix.update(data: data) }
    }
}

/// Validates the bound catalog once and reads each run against separate origin evidence.
public struct LiveArchiveReader: Sendable {
    public let catalogID: String
    public let catalog: JSONValue
    private let readAsset: @Sendable (String) throws -> SharedAsset?

    public init(catalog: JSONValue, readAsset: @escaping @Sendable (String) throws -> SharedAsset?) throws {
        guard var value = catalog.objectValue, let id = value.removeValue(forKey: "id")?.stringValue, isContentID(id),
              value["game_build"] == .string(LiveArchiveIdentity.gameBuild), value["definitions"]?.arrayValue != nil,
              value["categories"]?.arrayValue != nil, value["accepted_tag_vocabulary"]?.arrayValue != nil,
              value["parameter_sources_id"]?.stringValue.map(isContentID) == true,
              try contentID(kind: "definition_catalog", value: .object(value)) == id else {
            throw LiveArchiveError.invalid("definition catalog content disagrees with its identity")
        }
        catalogID = id
        self.catalog = catalog
        self.readAsset = readAsset
    }

    /// Supply unmodified raw lines, including their LF delimiter.
    public func read<S: Sequence>(lines: S, source: ArchiveSource) throws -> VerifiedLiveRun where S.Element == Data {
        var iterator = lines.makeIterator()
        return try read(source: source) { iterator.next() }
    }

    public func read(file: URL, source: ArchiveSource) throws -> VerifiedLiveRun {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        let stream = RawArchiveLines(handle: handle)
        return try read(source: source, nextLine: stream.readLine)
    }

    private func read(source: ArchiveSource, nextLine: () throws -> Data?) throws -> VerifiedLiveRun {
        let store = try SharedAssetStore(readAsset: readAsset)
        let decoder = JSONValueDecoder()
        var prefix = SHA256()
        func nextRecord() throws -> JSONValue? {
            try Task.checkCancellation()
            guard let line = try nextLine() else { return nil }
            guard line.last == 0x0a, line.dropLast().firstIndex(of: 0x0a) == nil else {
                throw LiveArchiveError.invalid("expected exact LF-delimited JSONL row bytes")
            }
            let row = try decoder.decode(line)
            guard row.objectValue != nil else { throw LiveArchiveError.invalid("expected an archive object row") }
            if row["type"] != .string("summary") { prefix.update(data: line) }
            return row
        }
        guard let first = try nextRecord() else { throw LiveArchiveError.invalid("missing archive identity") }
        let identity = try LiveArchiveIdentity(json: first)
        guard identity.runID == source.runID, identity.engineSHA256 == source.engineSHA256,
              identity.gameSHA256 == source.gameSHA256, identity.startID == source.startID,
              identity.startup.sourceProfile == source.initialProcessProfile,
              try identity.publicationID(catalogID: catalogID) == source.publicationID else {
            throw LiveArchiveError.invalid("archive identity disagrees with independent source")
        }
        guard let catalogRef = try nextRecord(), catalogRef.hasWireFields("type", "file", "catalog_id"),
              catalogRef["type"] == .string("definition_catalog_ref"),
              catalogRef["file"] == .string(LiveArchiveIdentity.catalogFilename),
              catalogRef["catalog_id"] == .string(catalogID), source.catalogID == catalogID else {
            throw LiveArchiveError.invalid("missing or mismatched group catalog reference")
        }
        guard let initialRow = try nextRecord(), initialRow["type"] == .string("initial"),
              initialRow["interruption"] == nil || initialRow["interruption"] == .null,
              let packedInitial = initialRow["snapshot"], let firstStep = try nextRecord(),
              firstStep["type"] == .string("step"),
              let initialNative = firstStep["evidence"]?["before_cli_revision"]?.nonemptyWireString else {
            throw LiveArchiveError.invalid("missing initial decision or committed action")
        }
        try archiveCheckExclusions(initialRow)
        try archiveCheckGaps(initialRow["observation_gaps"])
        let initial = try archiveSnapshot(packedInitial, nativeRevision: initialNative, store: store,
            identity: identity, catalogID: catalogID, publicationID: source.publicationID)
        var history = try PolicyHistory(initial: initial)
        guard history.firstIssue == nil else { throw LiveArchiveError.invalid("initial observation is ineligible") }
        var timeline: [ArchiveSequence] = []
        var transitions: [ArchiveTransition] = []
        var decisions: [ArchivePolicyDecision] = []
        var row = firstStep
        while row["type"] != .string("summary") {
            guard let current = history.current, history.end == nil else {
                throw LiveArchiveError.invalid("expected committed actions before the unique terminal")
            }
            let (transition, position) = try readStep(
                row, current: current, identity: identity, source: source, store: store, previous: timeline.last
            )
            let execution = transition.execution
            if execution.substantive {
                guard let input = history.policyInput() else {
                    throw LiveArchiveError.invalid("substantive archive step lacks its causal policy input")
                }
                decisions.append(ArchivePolicyDecision(input: input, action: execution.submission.action,
                    behavior: transition.behavior))
            }
            guard try history.apply(execution, continuity: transition.continuity) == .committed,
                  history.firstIssue == nil else {
                throw LiveArchiveError.invalid("execution chain contains a duplicate, noncommitted or excluded request")
            }
            timeline.append(position)
            transitions.append(transition)
            guard let next = try nextRecord() else {
                throw LiveArchiveError.invalid("archive lacks a committed terminal summary")
            }
            row = next
        }
        guard try nextLine() == nil, let last = transitions.last, let outcome = ArchiveOutcome(last.execution) else {
            throw LiveArchiveError.invalid("archive has extra data or does not end at a confirmed terminal")
        }
        let digest = archiveDigestHex(prefix.finalize())
        try archiveValidateSummary(row, source: source, identity: identity, outcome: outcome,
            timeline: timeline, digest: digest)
        return VerifiedLiveRun(identity: identity, initial: initial, transitions: transitions, outcome: outcome,
            settledHistory: history.settled, policyDecisions: decisions)
    }

    private func readStep(
        _ row: JSONValue, current: DecisionSnapshot, identity: LiveArchiveIdentity, source: ArchiveSource,
        store: SharedAssetStore, previous: ArchiveSequence?
    ) throws -> (ArchiveTransition, ArchiveSequence) {
        guard row["type"] == .string("step"), let receipt = row["receipt"],
              let statusName = receipt["status"]?.stringValue, let status = SessionStatus(rawValue: statusName),
              status == .advanced || status == .terminal, let packedNext = receipt["next"],
              let request = receipt["request_id"]?.nonemptyWireString, let evidence = row["evidence"],
              let actionValue = row["action"], let behaviorValue = row["behavior"] else {
            throw LiveArchiveError.invalid("expected a committed action before the unique final terminal")
        }
        try archiveCheckExclusions(evidence)
        try archiveCheckGaps(evidence["before_observation_gaps"])
        try archiveCheckGaps(evidence["after_observation_gaps"])
        guard receipt["observed"] == nil, status == .terminal || receipt["outcome_source"] == nil else {
            throw LiveArchiveError.invalid("only a terminal receipt carries a native outcome")
        }
        let before = try archiveDecisionRef(receipt["before"])
        guard before == current.ref, let beforeNative = evidence["before_cli_revision"]?.nonemptyWireString,
              let afterNative = evidence["after_cli_revision"]?.nonemptyWireString,
              beforeNative == current.nativeRevision, beforeNative != afterNative,
              evidence["producer_id"] == .string(source.engineSHA256),
              let sequence = archiveCount(row["sequence"]) else {
            throw LiveArchiveError.invalid("broken native command or revision attribution")
        }
        let automaticIndex: Int?
        if let raw = row["automatic_index"] {
            guard let index = archiveCount(raw) else {
                throw LiveArchiveError.invalid("broken native command or revision attribution")
            }
            automaticIndex = index
        } else {
            automaticIndex = nil
        }
        let action = try CompleteAction(json: actionValue)
        guard let actions = current.actions, actions.root(for: action) != nil else {
            throw LiveArchiveError.invalid("action is outside the preceding published legal domain")
        }
        let automatic = automaticIndex != nil
        guard !automatic || archiveIsAutomatic(current, action: action) else {
            throw LiveArchiveError.invalid("automatic step crosses a policy decision")
        }
        let substantive = !automatic && actions.hasChoice
        let position = ArchiveSequence(sequence: sequence, automaticIndex: automaticIndex, substantive: substantive,
            status: status, commandSent: !automatic)
        guard position.follows(previous) else {
            throw LiveArchiveError.invalid("broken native command or revision attribution")
        }
        let behavior: ArchiveBehavior?
        if behaviorValue == .null {
            behavior = nil
        } else {
            guard substantive else { throw LiveArchiveError.invalid("a forced action cannot carry a behavior probability") }
            let recorded = try ArchiveBehavior(json: behaviorValue)
            guard recorded.policyID == identity.policyID else {
                throw LiveArchiveError.invalid("recorded behavior disagrees with the collection policy")
            }
            behavior = recorded
        }
        let next = try archiveSnapshot(packedNext, nativeRevision: afterNative, store: store,
            identity: identity, catalogID: catalogID, publicationID: source.publicationID)
        let continuity = try ArchiveContinuity(json: receipt["continuity"])
        if continuity != .unobserved, evidence["ordered_continuity"]?.nonemptyWireString == nil ||
            evidence["ordered_continuity"] == .string("not_provided") {
            throw LiveArchiveError.invalid("receipt claims ordered continuity without native continuity evidence")
        }
        let progress = try readProgress(receipt["progress"], action: action, before: current, after: next)
        guard let disclosureName = evidence["disclosures"]?.stringValue,
              let coverage = DisclosureCoverage(rawValue: disclosureName),
              let disclosures = receipt["disclosures"]?.arrayValue,
              (coverage != .notProvided || disclosures.isEmpty),
              disclosures == ModelObservationProjection.disclosures(disclosures),
              disclosures.allSatisfy(archiveSupportsDisclosure) else {
            throw LiveArchiveError.invalid("receipt contains an invalid or unsupported disclosure")
        }
        let disclosureSources: [String]
        if let raw = evidence["disclosure_sources"] {
            guard let rows = raw.arrayValue else { throw LiveArchiveError.invalid("invalid disclosure sources") }
            disclosureSources = try rows.map { row in
                guard let source = row.nonemptyWireString else {
                    throw LiveArchiveError.invalid("invalid disclosure source")
                }
                return source
            }
        } else {
            disclosureSources = []
        }
        let execution = SessionResult(
            submission: ActionSubmission(before: before, requestID: request, action: action),
            status: status, previousNativeRevision: beforeNative, next: next,
            evidence: ExecutionEvidence(archiveProgress: progress, disclosures: disclosures,
                disclosureCoverage: coverage, disclosureSources: disclosureSources),
            substantive: substantive, automatic: automatic, outcomeSource: receipt["outcome_source"]?.stringValue,
            producerID: source.engineSHA256
        )
        return (
            ArchiveTransition(before: current, after: next, execution: execution, behavior: behavior, sequence: sequence,
                automaticIndex: automaticIndex, continuity: continuity), position
        )
    }

    private func readProgress(
        _ json: JSONValue?, action: CompleteAction, before: DecisionSnapshot, after: DecisionSnapshot
    ) throws -> NativeProgress {
        if json?.hasWireFields("state") == true, json?["state"] == .string("unknown") { return .unknown }
        guard json?.hasWireFields("state", "value") == true, json?["state"] == .string("known"),
              let value = json?["value"],
              let act = before.observation["player"]?["act"]?["value"]?.intValue else {
            throw LiveArchiveError.invalid("invalid execution progress")
        }
        return try .known(NativeMilestones(value: value, beforeAct: act, isTravel: action.operation == .travel,
            beforeRoom: before.observation["scene"]?["room_type"]?["value"]?.stringValue,
            afterAct: after.observation["player"]?["act"]?["value"]?.intValue))
    }
}

private final class RawArchiveLines {
    private let handle: FileHandle
    private var buffer = Data()
    private var start = 0
    private var scanned = 0

    init(handle: FileHandle) { self.handle = handle }

    func readLine() throws -> Data? {
        while true {
            if let end = buffer[scanned...].firstIndex(of: 0x0a) {
                let next = end + 1
                let row = buffer.subdata(in: start..<next)
                start = next
                scanned = next
                return row
            }
            guard let part = try handle.read(upToCount: 64 * 1024), !part.isEmpty else {
                if start == buffer.endIndex { return nil }
                throw LiveArchiveError.invalid("truncated JSONL row")
            }
            if start > 0 {
                buffer = buffer.subdata(in: start..<buffer.endIndex)
                start = 0
            }
            scanned = buffer.endIndex
            buffer.append(part)
        }
    }
}
