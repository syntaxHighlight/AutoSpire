import AutoSpireCore
import Foundation

/// Estimated retained bytes across the active and completed trajectories of one group.
final class MemoryTrajectoryBudget: @unchecked Sendable {
    let limit: Int
    private let lock = NSLock()
    private var retained = 0
    private var peak = 0
    private var rejected = 0

    init(limit: Int) { self.limit = limit }

    var peakBytes: Int { lock.withLock { peak } }
    var rejectedReservations: Int { lock.withLock { rejected } }

    func reserve(_ bytes: Int) throws {
        try lock.withLock {
            guard bytes <= limit - retained else {
                rejected += 1
                throw LiveArchiveError.invalid("in-memory trajectory budget exhausted (\(limit) estimated bytes)")
            }
            retained += bytes
            peak = max(peak, retained)
        }
    }

    func release(_ bytes: Int) { lock.withLock { retained -= bytes } }
}

final class MemoryTrajectoryReservation: Sendable {
    private let budget: MemoryTrajectoryBudget
    private let bytes: Int

    init(budget: MemoryTrajectoryBudget, bytes: Int) {
        self.budget = budget
        self.bytes = bytes
    }

    deinit { budget.release(bytes) }
}

/// Records receipts from the live DecisionSession for this attempt and folds the same
/// unobserved-continuity history as the archive reader.
final class MemoryTrajectory {
    private let budget: MemoryTrajectoryBudget
    private var reservedBytes = 0
    private var identity: LiveArchiveIdentity?
    private var initial: DecisionSnapshot?
    private var history: PolicyHistory?
    private var transitions: [ArchiveTransition] = []
    private var decisions: [ArchivePolicyDecision] = []
    private var sharedValues = MemoryTrajectorySharedValues()
    private var pendingAutomatic: ArchiveAutomaticBatch?
    private var automaticIndex = 0
    private var lastSequence = 0
    private var lastStatus: SessionStatus?
    private var hasCollectionIssue = false
    private var invalidAutomatic = false
    private var finalized = false
    private var outcome: ArchiveOutcome?

    private var directWrites = 0
    private var directAttempts = 0
    private var automaticWrites = 0
    private var automaticSteps = 0
    private var automaticInterruptions = 0
    private var committed = 0
    private var substantive = 0
    private var knownProgress = 0
    private var floors = [0, 0, 0]
    private var bosses = [0, 0, 0]

    init(budget: MemoryTrajectoryBudget) { self.budget = budget }

    deinit { budget.release(reservedBytes) }

    func writeStart(identity: LiveArchiveIdentity, initial: DecisionSnapshot, bootstrap: JSONValue) throws {
        try Task.checkCancellation()
        guard self.identity == nil, initial.ref == DecisionRef(runID: identity.runID, revision: 0),
              initial.publicationID == (try identity.publicationID(catalogID: initial.catalogID)) else {
            throw LiveArchiveError.invalid("invalid in-memory trajectory start")
        }
        let sequence = try archiveNativeStartSequence(bootstrap, sourceProfile: identity.startup.sourceProfile)
        try archiveValidateStartReceipt(bootstrap["run_start"], identity: identity)
        try archiveValidatePlayer(initial, identity: identity)
        var size = MemoryTrajectorySize(bytes: 4096)
        let start = try size.snapshot(initial)
        let history = try PolicyHistory(initial: start)
        try reserve(size.bytes)
        self.identity = identity
        self.initial = start
        self.history = history
        sharedValues = size.sharedValues
        lastSequence = sequence
        hasCollectionIssue = history.firstIssue != nil
    }

    func recordAutomatic(sequence: Int, revision: Int, steps: Int, stop: String, responseType: String?) throws {
        try Task.checkCancellation()
        guard !finalized, let current = history?.current, history?.end == nil, pendingAutomatic == nil,
              sequence > lastSequence, sequence <= 9_007_199_254_740_991, revision == current.ref.revision,
              (0...32).contains(steps) else {
            discard()
            throw LiveArchiveError.invalid("invalid in-memory automatic advance metadata")
        }
        lastSequence = sequence
        automaticWrites += 1
        if stop == "interrupted" { automaticInterruptions += 1 }
        if responseType != "advance_result" || !ArchiveAutomaticBatch.validStop(stop, steps: steps) {
            invalidAutomatic = true
        }
        if steps > 0 {
            pendingAutomatic = ArchiveAutomaticBatch(sequence: sequence, revision: revision, steps: steps,
                stop: stop, responseType: responseType)
            automaticIndex = 0
        }
    }

    func recordCollectionIssues(_ issues: [String]) {
        if !issues.isEmpty { hasCollectionIssue = true }
    }

    func append(_ result: SessionResult, sequence: Int, automaticIndex: Int? = nil,
                behavior: ArchiveBehavior? = nil) throws {
        do {
            try record(result, sequence: sequence, automaticIndex: automaticIndex, behavior: behavior)
        } catch {
            discard()
            throw error
        }
    }

    private func record(_ result: SessionResult, sequence: Int, automaticIndex: Int?, behavior: ArchiveBehavior?) throws {
        try Task.checkCancellation()
        guard !finalized, let identity, let before = history?.current, history?.end == nil, lastStatus != .rejected,
              result.submission.before == before.ref, result.automatic == (automaticIndex != nil) else {
            throw LiveArchiveError.invalid("in-memory action does not follow its current decision")
        }
        let terminal = result.status == .terminal
        let advances = result.status == .advanced || terminal
        let command = result.nativeCommand
        if let automaticIndex {
            guard let pending = pendingAutomatic, sequence == pending.sequence, automaticIndex == self.automaticIndex,
                  before.ref.revision == pending.revision + automaticIndex, advances,
                  terminal == (automaticIndex + 1 == pending.steps && pending.stop == "terminal") else {
                throw LiveArchiveError.invalid("broken in-memory automatic advance sequence")
            }
        } else {
            guard pendingAutomatic == nil, sequence <= 9_007_199_254_740_991,
                  sequence > lastSequence || sequence == lastSequence && command == nil && !advances else {
                throw LiveArchiveError.invalid("broken in-memory native action sequence")
            }
        }
        if let behavior {
            guard result.substantive, !result.automatic, behavior.policyID == identity.policyID else {
                throw LiveArchiveError.invalid("recorded behavior disagrees with the collection policy")
            }
        }
        if !advances {
            guard result.next == nil else { throw LiveArchiveError.invalid("noncommitted receipt has a successor") }
            lastSequence = sequence
            directAttempts += 1
            if command != nil { directWrites += 1 }
            lastStatus = result.status
            discard()
            return
        }

        let outcome = ArchiveOutcome(result)
        guard let next = result.next, let evidence = result.evidence, result.producerID == identity.engineSHA256,
              result.observed == nil, result.interruption == nil, result.rejection == nil,
              terminal ? outcome != nil : result.outcomeSource == nil,
              command?["cmd"] == .string("action"), command?["action"]?.nonemptyWireString != nil,
              command?["args"]?.objectValue != nil,
              !result.automatic || archiveIsAutomatic(before, action: result.submission.action) else {
            throw LiveArchiveError.invalid("in-memory receipt lacks a bound native command, advance or outcome")
        }
        try archiveValidatePlayer(next, identity: identity)
        let disclosures = ModelObservationProjection.disclosures(evidence.disclosures)
        guard evidence.disclosureCoverage != .notProvided || disclosures.isEmpty,
              disclosures.allSatisfy(archiveSupportsDisclosure), evidence.disclosureSources.allSatisfy({ !$0.isEmpty }) else {
            throw LiveArchiveError.invalid("receipt contains an invalid or unsupported disclosure")
        }
        if case .known(let counts) = evidence.progress {
            guard let act = before.observation["player"]?["act"]?["value"]?.intValue,
                  (1...3).contains(act), counts.floorsByAct.count == 3, counts.bossesByAct.count == 3 else {
                throw LiveArchiveError.invalid("invalid execution progress")
            }
        }
        var size = MemoryTrajectorySize(bytes: 4096, sharedValues: sharedValues)
        size.action(result.submission.action)
        size.string(result.submission.requestID)
        for source in evidence.disclosureSources { size.string(source) }
        let after = try size.snapshot(next)
        let projectedDisclosures = try disclosures.map { try size.normalizingZeros($0) ?? $0 }
        let recordedBehavior: ArchiveBehavior?
        if let behavior, behavior.logProbability.bitPattern == (-0.0).bitPattern {
            recordedBehavior = try ArchiveBehavior(policyID: behavior.policyID, logProbability: 0)
        } else {
            recordedBehavior = behavior
        }
        try reserve(size.bytes)
        sharedValues = size.sharedValues
        let execution = SessionResult(submission: result.submission, status: result.status,
            previousNativeRevision: result.previousNativeRevision, next: after,
            evidence: ExecutionEvidence(archiveProgress: evidence.progress, disclosures: projectedDisclosures,
                disclosureCoverage: evidence.disclosureCoverage, disclosureSources: evidence.disclosureSources),
            substantive: result.substantive, automatic: result.automatic, outcomeSource: result.outcomeSource,
            producerID: result.producerID)
        let input = result.substantive ? history?.policyInput() : nil
        guard try history?.apply(execution) == .committed else {
            throw LiveArchiveError.invalid("in-memory execution chain contains a duplicate request")
        }
        if let input {
            decisions.append(ArchivePolicyDecision(input: input, action: execution.submission.action,
                behavior: recordedBehavior))
        }
        transitions.append(ArchiveTransition(before: before, after: after, execution: execution,
            behavior: recordedBehavior, sequence: sequence, automaticIndex: automaticIndex, continuity: .unobserved))
        lastStatus = result.status
        self.outcome = outcome
        recordCollectionIssues(evidence.collectionIssues)
        if history?.firstIssue != nil { hasCollectionIssue = true }
        lastSequence = sequence
        committed += 1
        if result.substantive { substantive += 1 }
        if let automaticIndex, let pending = pendingAutomatic {
            automaticSteps += 1
            self.automaticIndex = automaticIndex + 1
            if self.automaticIndex == pending.steps { pendingAutomatic = nil }
        } else {
            directWrites += 1
            directAttempts += 1
        }
        if case .known(let counts) = evidence.progress {
            knownProgress += 1
            for act in 0..<3 {
                floors[act] += counts.floorsByAct[act]
                bosses[act] += counts.bossesByAct[act]
            }
        }
    }

    func finalize(stop: String, failure: JSONValue? = nil, producer: JSONValue? = nil,
                  runProgressScope: String? = nil) throws -> (summary: JSONValue, run: VerifiedLiveRun?) {
        guard !finalized, let identity else { throw LiveArchiveError.invalid("invalid in-memory finalization") }
        finalized = true
        defer { discard() }
        try Task.checkCancellation()
        let terminal = lastStatus == .terminal
        guard !stop.isEmpty, (stop == "terminal") == terminal else {
            throw LiveArchiveError.invalid("invalid in-memory finalization")
        }
        var run: VerifiedLiveRun?
        let retainedBytes = reservedBytes
        if terminal, failure == nil || failure == .null, !hasCollectionIssue, !invalidAutomatic,
           pendingAutomatic == nil, archiveProducerMatches(producer, identity: identity, scope: runProgressScope),
           let initial, let outcome, let history {
            run = VerifiedLiveRun(identity: identity, initial: initial, transitions: transitions, outcome: outcome,
                settledHistory: history.settled, policyDecisions: decisions,
                memoryReservation: MemoryTrajectoryReservation(budget: budget, bytes: retainedBytes))
            reservedBytes = 0
        }
        let qualified = run != nil
        let counts: [String: Int] = [
            "native_action_writes": directWrites, "attempts": directAttempts,
            "automatic_advance_writes": automaticWrites, "automatic_steps": automaticSteps,
            "trusted_successors": committed, "substantive": substantive, "forced": committed - substantive,
            "rejected": lastStatus == .rejected ? 1 : 0,
            "interrupted": (lastStatus == .interrupted ? 1 : 0) + automaticInterruptions,
            "abandoned": lastStatus == .abandoned ? 1 : 0, "policy_failures": stop == "policy_failure" ? 1 : 0,
            "duplicated_requests": 0,
        ]
        var summary: [String: JSONValue] = [
            "stop": .string(stop), "terminal": outcome?.json ?? .null,
            "continuous_terminal_runs": .number(terminal ? 1 : 0),
            "counts": .object(counts.mapValues { .number(Double($0)) }),
            "native_progress": .object([
                "known_steps": .number(Double(knownProgress)), "unknown_steps": .number(Double(committed - knownProgress)),
                "measured": NativeMilestones(floorsByAct: floors, bossesByAct: bosses).value,
            ]),
            "training_qualification": .string(qualified ? "eligible: victory-binary-v1" : hasCollectionIssue
                ? "excluded: collection issues" : "ineligible: missing attestation or continuous terminal"),
            "verified_training_eligible_runs": .number(qualified ? 1 : 0),
            "verified_training_eligible_decisions": .number(qualified ? Double(substantive) : 0),
        ]
        if qualified { summary["memory_trajectory_bytes"] = .number(Double(retainedBytes)) }
        return (.object(summary), run)
    }

    private func reserve(_ bytes: Int) throws {
        try budget.reserve(bytes)
        reservedBytes += bytes
    }

    private func discard() {
        initial = nil
        history = nil
        transitions = []
        decisions = []
        sharedValues = .init()
        budget.release(reservedBytes)
        reservedBytes = 0
    }
}

private struct MemoryTrajectorySharedValues {
    // These values are already charged to earlier retained snapshots. Keep one
    // candidate per field and charge every new value before retaining it.
    var deck: JSONValue?
    var mapLayout: JSONValue?
}

private struct MemoryTrajectorySize {
    private enum Location { case other, observation, player, scene, map, mapValue }

    var bytes: Int
    var sharedValues = MemoryTrajectorySharedValues()

    mutating func string(_ value: String) { bytes += 32 + value.utf8.count }

    mutating func action(_ action: CompleteAction) {
        bytes += 512
        switch action {
        case .use(let source, let target):
            string(source)
            if let target { string(target) }
        case .buy(let entry, let cards):
            string(entry)
            for card in cards ?? [] { string(card) }
        case .choose(let selected, let cards):
            for key in selected { string(key) }
            for card in cards ?? [] { string(card) }
        case .discard(let key), .takeReward(let key), .skipReward(let key): string(key)
        default: break
        }
    }

    mutating func snapshot(_ source: DecisionSnapshot) throws -> DecisionSnapshot {
        string(source.nativeRevision)
        if let space = source.actions {
            // Account for the root, its trie edges and indexes. Selection candidates are
            // also present in the observation; the tree estimate includes their indexes.
            for root in space.roots {
                bytes += 1024
                for token in root.prefix {
                    bytes += 512
                    if case .object(_, let key) = token { string(key) }
                }
            }
        }
        guard let observation = try normalized(source.observation, at: .observation) else { return source }
        return DecisionSnapshot(ref: source.ref, nativeRevision: source.nativeRevision,
            catalogID: source.catalogID, publicationID: source.publicationID,
            projectedObservation: observation, actions: source.actions, cardRefScope: source.cardRefScope,
            inventoryValuesSource: source.inventoryValuesSource, powerValuesSource: source.powerValuesSource)
    }

    mutating func normalizingZeros(_ value: JSONValue) throws -> JSONValue? {
        try normalized(value, at: .other)
    }

    // Charge a new subtree unless we replace it with an existing copy.
    private mutating func normalized(_ value: JSONValue, at location: Location) throws -> JSONValue? {
        bytes += 64
        switch value {
        case .number(let number):
            guard number.isFinite else { throw CanonicalJSONError.nonFiniteNumber }
            if number.bitPattern == (-0.0).bitPattern { return .number(0) }
        case .string(let text):
            string(text)
        case .array(let rows):
            var changed: [JSONValue]?
            for (index, row) in rows.enumerated() {
                if let replacement = try normalizingZeros(row) {
                    if changed == nil { changed = rows }
                    changed?[index] = replacement
                }
            }
            return changed.map(JSONValue.array)
        case .object(let fields):
            var changed: [String: JSONValue]?
            for (key, field) in fields {
                bytes += 64
                string(key)
                let replacement: JSONValue?
                switch (location, key) {
                case (.observation, "player"):
                    replacement = try normalized(field, at: .player)
                case (.observation, "scene"):
                    replacement = try normalized(field, at: .scene)
                case (.scene, "map"):
                    replacement = try normalized(field, at: .map)
                case (.map, "value"):
                    replacement = try normalized(field, at: .mapValue)
                case (.player, "deck") where field["state"] == .string("known") && field["value"]?["kind"] == .string("inline"):
                    let reused = try unchangedAsset(field, previous: sharedValues.deck)
                    sharedValues.deck = reused.retained
                    replacement = reused.replacement
                case (.mapValue, "layout") where field["kind"] == .string("inline"):
                    let reused = try unchangedAsset(field, previous: sharedValues.mapLayout)
                    sharedValues.mapLayout = reused.retained
                    replacement = reused.replacement
                default:
                    replacement = try normalizingZeros(field)
                }
                if let replacement {
                    if changed == nil { changed = fields }
                    changed?[key] = replacement
                }
            }
            return changed.map(JSONValue.object)
        case .null, .bool: break
        }
        return nil
    }

    private mutating func unchangedAsset(_ value: JSONValue, previous: JSONValue?) throws -> (
        retained: JSONValue, replacement: JSONValue?
    ) {
        if let previous, value == previous { return (previous, previous) }
        let before = bytes
        let replacement = try normalizingZeros(value)
        if let previous, replacement == previous {
            // Archive canonicalization spells both signs of zero as "0".
            bytes = before
            return (previous, previous)
        }
        return (replacement ?? value, replacement)
    }
}
