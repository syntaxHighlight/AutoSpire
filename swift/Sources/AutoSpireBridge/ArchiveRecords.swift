import AutoSpireCore
import CryptoKit

public struct ArchiveContinuity: Sendable, Equatable {
    public let hand: Bool
    public let play: Bool
    public let enemies: Bool

    public init(hand: Bool, play: Bool, enemies: Bool) {
        self.hand = hand
        self.play = play
        self.enemies = enemies
    }

    public static let unobserved = Self(hand: false, play: false, enemies: false)

    init(json: JSONValue?) throws {
        guard let hand = json?["hand"]?.boolValue, let play = json?["play"]?.boolValue,
              let enemies = json?["enemies"]?.boolValue else {
            throw LiveArchiveError.invalid("invalid execution continuity")
        }
        self.init(hand: hand, play: play, enemies: enemies)
    }

    var json: JSONValue {
        .object(["hand": .bool(hand), "play": .bool(play), "enemies": .bool(enemies)])
    }
}

public struct ArchiveOutcome: Sendable, Equatable {
    public let result: String
    public let source: String

    public var victoryScore: Int { result == "victory" ? 1 : 0 }

    init?(_ execution: SessionResult) {
        guard execution.status == .terminal, let next = execution.next, next.actions == nil,
              next.observation["scene"]?["type"] == .string("terminal"),
              let result = next.observation["scene"]?["result"]?.stringValue,
              let source = execution.outcomeSource,
              (result == "victory" && source == "run_ended_victory")
              || (result == "defeat" && ["run_ended_defeat", "player_death_completed"].contains(source))
        else { return nil }
        self.result = result
        self.source = source
    }

    var json: JSONValue { .object(["result": .string(result), "outcome_source": .string(source)]) }
}

public struct ArchiveTransition: Sendable {
    public let before: DecisionSnapshot
    public let after: DecisionSnapshot
    public let execution: SessionResult
    public let behavior: ArchiveBehavior?
    public let sequence: Int
    public let automaticIndex: Int?
    public let continuity: ArchiveContinuity
}

public struct ArchivePolicyDecision: Sendable {
    public let input: PolicyInput
    public let action: CompleteAction
    public let behavior: ArchiveBehavior?
}

public enum ArchiveScoreTarget: String, Sendable {
    case remainingProgress = "remaining-progress-v1"
    case victoryBinary = "victory-binary-v1"
}

/// Created only after validating the complete execution chain and its attestation.
public struct VerifiedLiveRun: Sendable {
    public let identity: LiveArchiveIdentity
    public let initial: DecisionSnapshot
    public let transitions: [ArchiveTransition]
    public let outcome: ArchiveOutcome
    public let settledHistory: HistoryView<PolicyHistoryEntry>
    public let policyDecisions: [ArchivePolicyDecision]
    private let memoryReservation: MemoryTrajectoryReservation?

    init(identity: LiveArchiveIdentity, initial: DecisionSnapshot, transitions: [ArchiveTransition],
         outcome: ArchiveOutcome, settledHistory: HistoryView<PolicyHistoryEntry>,
         policyDecisions: [ArchivePolicyDecision], memoryReservation: MemoryTrajectoryReservation? = nil) {
        self.identity = identity
        self.initial = initial
        self.transitions = transitions
        self.outcome = outcome
        self.settledHistory = settledHistory
        self.policyDecisions = policyDecisions
        self.memoryReservation = memoryReservation
    }

    public func score(_ target: ArchiveScoreTarget = .remainingProgress) throws -> Double? {
        if target == .victoryBinary { return Double(outcome.victoryScore) }
        var points = 0
        var victories = [0, 0, 0]
        for transition in transitions {
            guard case .known(let progress)? = transition.execution.evidence?.progress else { return nil }
            for act in 0..<3 {
                victories[act] += progress.bossesByAct[act]
                points += (act + 1) * (progress.floorsByAct[act] + 10 * progress.bossesByAct[act])
            }
        }
        guard victories[0] <= 1, victories[1] <= 1, victories[2] <= (identity.ascension == 10 ? 2 : 1) else {
            throw LiveArchiveError.invalid("progress exceeds the available native boss victories")
        }
        return Double(points) / 191
    }
}

func archiveCount(_ value: JSONValue?) -> Int? {
    guard let count = value?.intValue, (0...9_007_199_254_740_991).contains(count) else { return nil }
    return count
}

func archiveDigestHex(_ digest: SHA256.Digest) -> String {
    digest.map { byte in
        let hex = String(byte, radix: 16)
        return byte < 16 ? "0" + hex : hex
    }.joined()
}

func archiveCheckExclusions(_ row: JSONValue) throws {
    guard row["collection_issues"] == nil,
          row["first_unscoped_combat_revision"] == nil || row["first_unscoped_combat_revision"] == .null,
          row["first_unverified_shop_removal_revision"] == nil
              || row["first_unverified_shop_removal_revision"] == .null,
          row["training_excluded_runs"] == nil || row["training_excluded_runs"] == .number(0),
          row["training_excluded_decisions"] == nil || row["training_excluded_decisions"] == .number(0),
          row["training_qualification"]?.stringValue?.hasPrefix("excluded:") != true
    else { throw LiveArchiveError.invalid("archive records a collection exclusion") }
}

func archiveCheckGaps(_ value: JSONValue?) throws {
    guard value == nil || value == .null || value?.arrayValue != nil else {
        throw LiveArchiveError.invalid("invalid archive observation gaps")
    }
}

func archiveValidatePlayer(_ snapshot: DecisionSnapshot, identity: LiveArchiveIdentity) throws {
    let character = identity.character.uppercased()
    let canonicalCharacter = character.hasPrefix("CHARACTER.") ? character : "CHARACTER." + character
    let player = snapshot.observation["player"]
    guard player?["character"]?["state"] == .string("known"),
          player?["character"]?["value"] == .string(canonicalCharacter),
          player?["ascension"]?["state"] == .string("known"),
          player?["ascension"]?["value"]?.intValue == identity.ascension else {
        throw LiveArchiveError.invalid("observation disagrees with the effective start")
    }
}

func archiveDecisionRef(_ json: JSONValue?) throws -> DecisionRef {
    guard let run = json?["run_id"]?.nonemptyWireString, let revision = archiveCount(json?["revision"]) else {
        throw LiveArchiveError.invalid("invalid archived decision reference")
    }
    return DecisionRef(runID: run, revision: revision)
}

func archiveDecisionRefJSON(_ ref: DecisionRef) -> JSONValue {
    .object(["run_id": .string(ref.runID), "revision": .number(Double(ref.revision))])
}

func archiveSnapshotJSON(_ snapshot: DecisionSnapshot) -> JSONValue {
    var fields: [String: JSONValue] = [
        "schema": .string("scene-action-v2"), "decision": archiveDecisionRefJSON(snapshot.ref),
        "catalog_id": .string(snapshot.catalogID), "publication_id": .string(snapshot.publicationID),
        "observation": snapshot.observation, "actions": snapshot.actions?.json ?? .object(["kind": .string("terminal")]),
    ]
    if let scope = snapshot.cardRefScope { fields["card_ref_scope"] = .string(scope) }
    if let source = snapshot.inventoryValuesSource { fields["inventory_values_source"] = .string(source) }
    if let source = snapshot.powerValuesSource { fields["power_values_source"] = .string(source) }
    return .object(fields)
}

func archiveSnapshot(
    _ json: JSONValue, nativeRevision: String, store: SharedAssetStore, identity: LiveArchiveIdentity,
    catalogID: String, publicationID: String
) throws -> DecisionSnapshot {
    let expanded = try store.readSnapshot(json)
    let ref = try archiveDecisionRef(expanded["decision"])
    guard ref.runID == identity.runID, expanded["catalog_id"] == .string(catalogID),
          expanded["publication_id"] == .string(publicationID),
          let observation = expanded["observation"], let actionJSON = expanded["actions"],
          let type = observation["scene"]?["type"]?.nonemptyWireString else {
        throw LiveArchiveError.invalid("archive snapshot disagrees with the bound run or publication")
    }
    guard ModelObservationProjection.isProjectedObservation(observation) else {
        throw LiveArchiveError.invalid("archive snapshot does not use the structured model observation")
    }
    let actions: ActionSpace?
    if actionJSON.hasWireFields("kind"), actionJSON["kind"] == .string("terminal") {
        actions = nil
    } else {
        actions = try ActionSpace(actions: actionJSON, observation: observation)
    }
    let scope = expanded["card_ref_scope"]
    let inventorySource = expanded["inventory_values_source"]
    let powerSource = expanded["power_values_source"]
    guard (actions == nil) == (type == "terminal"),
          scope == nil || scope == .string("combat_decision_v1"),
          inventorySource == nil || inventorySource == .string("native_inventory_tooltip_v1"),
          powerSource == nil || powerSource == .string("native_power_tooltip_v2") else {
        throw LiveArchiveError.invalid("archive snapshot disagrees with the public action domain")
    }
    let snapshot = DecisionSnapshot(ref: ref, nativeRevision: nativeRevision, catalogID: catalogID,
        publicationID: publicationID, projectedObservation: observation, actions: actions,
        cardRefScope: scope?.stringValue, inventoryValuesSource: inventorySource?.stringValue,
        powerValuesSource: powerSource?.stringValue)
    try archiveValidatePlayer(snapshot, identity: identity)
    return snapshot
}

func archiveIsAutomatic(_ current: DecisionSnapshot, action: CompleteAction) -> Bool {
    guard let space = current.actions, space.roots.count == 1, case .finite(let only) = space.roots[0],
          only == action else { return false }
    let scene = current.observation["scene"]
    switch scene?["type"]?.stringValue {
    case "map":
        return action.operation == .travel
    case "rewards":
        return action.operation == .leave && action.json["scope"] == .string("rewards")
            && scene?["entries"]?["state"] == .string("known")
            && scene?["entries"]?["value"]?.arrayValue?.isEmpty == true
    case "event":
        let json = action.json
        guard action.operation == .choose, json["control"] == .string("submit"),
              let selected = json["selected"]?.arrayValue, selected.count == 1,
              scene?["options"]?["state"] == .string("known"),
              let options = scene?["options"]?["value"]?.arrayValue else { return false }
        let enabled = options.filter { $0["enabled"]?["value"] == .bool(true) }
        return enabled.count == 1 && enabled[0]["key"] == selected[0]
            && enabled[0]["option_identity"]?["value"] == .string("PROCEED")
    default: return false
    }
}

func archiveSupportsDisclosure(_ disclosure: JSONValue) -> Bool {
    switch disclosure["kind"]?.stringValue {
    case "card_result", "card_result_batch", "dialogue", "notice", "merchant_purchase_failure": true
    default: false
    }
}

struct ArchiveSequence: Sendable {
    let sequence: Int
    let automaticIndex: Int?
    let substantive: Bool
    let status: SessionStatus
    let commandSent: Bool

    func follows(_ previous: Self?) -> Bool {
        guard sequence > 0, sequence <= 9_007_199_254_740_991,
              automaticIndex.map({ (0..<32).contains($0) }) ?? true else { return false }
        let prior = previous?.sequence ?? 0
        if sequence == prior, automaticIndex == nil, !commandSent {
            return status == .rejected || status == .interrupted
        }
        if sequence > prior { return automaticIndex == nil || automaticIndex == 0 }
        guard sequence == prior, let previousIndex = previous?.automaticIndex,
              let automaticIndex else { return false }
        return automaticIndex == previousIndex + 1
    }

    var json: JSONValue {
        let committed = status == .advanced || status == .terminal
        var fields: [String: JSONValue] = [
            "status": .string(status.rawValue), "history_result": .string(committed ? "committed" : status.rawValue),
            "substantive": .bool(substantive),
        ]
        if let automaticIndex {
            fields["automatic_index"] = .number(Double(automaticIndex))
            fields["sequence"] = .number(Double(sequence))
        } else if commandSent {
            fields["wire"] = .object(["command": .string("action"), "sequence": .number(Double(sequence))])
        }
        return .object(fields)
    }
}

struct ArchiveAutomaticBatch {
    let sequence: Int
    let revision: Int
    let steps: Int
    let stop: String
    let responseType: String?

    var json: JSONValue {
        .object([
            "wire": .object(["command": .string("advance"), "response_type": responseType.map(JSONValue.string) ?? .null,
                             "sequence": .number(Double(sequence))]),
            "revision": .number(Double(revision)), "steps": .number(Double(steps)), "stop": .string(stop),
        ])
    }

    static func validStop(_ stop: String, steps: Int) -> Bool {
        steps == 0 ? stop == "pending" : ["terminal", "pending", "external", "budget"].contains(stop)
    }
}

func archiveQualification(
    producer: JSONValue, identity: LiveArchiveIdentity, snapshot: DecisionSnapshot, digest: String,
    timeline: [ArchiveSequence], substantive: Int, outcome: ArchiveOutcome, scope: String?
) -> JSONValue? {
    guard var fields = producer.objectValue,
          archiveProducerMatches(producer, identity: identity, scope: scope) else { return nil }
    fields.merge([
        "version": .number(1), "target": .string(LiveArchiveIdentity.scoreTarget),
        "run_id": .string(identity.runID), "start_id": .string(identity.startID),
        "catalog_id": .string(snapshot.catalogID), "publication_id": .string(snapshot.publicationID),
        "steps": .number(Double(timeline.count)), "substantive_decisions": .number(Double(substantive)),
        "archive_prefix_sha256": .string(digest),
        "end": .object(["kind": .string("terminal"), "revision": .number(Double(snapshot.ref.revision)),
                        "result": .string(outcome.result), "outcome_source": .string(outcome.source)]),
    ]) { _, current in current }
    fields["run_progress_scope"] = scope == "per_run_v1" ? .string("per_run_v1") : nil
    return .object(fields)
}

func archiveProducerMatches(_ producer: JSONValue?, identity: LiveArchiveIdentity, scope: String?) -> Bool {
    producer?["producer"] == .string("local_fork_release_v1")
        && producer?["game_build"] == .string(LiveArchiveIdentity.gameBuild)
        && producer?["engine_sha256"] == .string(identity.engineSHA256)
        && producer?["game_sha256"] == .string(identity.gameSHA256)
        && identity.gameSHA256 == LiveArchiveIdentity.originalGameSHA256
        && (identity.startup != .reusedProcess || scope == "per_run_v1")
}

func archiveValidateSummary(
    _ summary: JSONValue, source: ArchiveSource, identity: LiveArchiveIdentity,
    outcome: ArchiveOutcome, timeline: [ArchiveSequence], digest: String
) throws {
    try archiveCheckExclusions(summary)
    guard source.prefixSHA256 == digest else {
        throw LiveArchiveError.invalid("archive prefix digest disagrees with independent source")
    }
    guard summary["archive_prefix_sha256"] == .string(digest) else {
        throw LiveArchiveError.invalid("summary archive prefix digest disagrees with persisted rows")
    }
    guard timeline.last?.status == .terminal, summary["stop"] == .string("terminal"), summary["failure"] == .null,
          summary["failed"] != .bool(true), summary["failed_attempt"] == nil || summary["failed_attempt"] == .null,
          summary["policy_failure"] == nil || summary["policy_failure"] == .null,
          summary["continuous_terminal_runs"]?.intValue == 1,
          summary["terminal"]?["result"] == .string(outcome.result),
          summary["terminal"]?["outcome_source"] == .string(outcome.source) else {
        throw LiveArchiveError.invalid("expected exactly one confirmed terminal at the end")
    }
    try archiveValidateTimeline(summary, timeline: timeline, sourceProfile: source.initialProcessProfile)
    try archiveValidateStartReceipt(summary["bootstrap"]?["run_start"], identity: identity)
    let qualification = summary["terminal_qualification"]
    if let independent = source.terminalQualification, independent != qualification {
        throw LiveArchiveError.invalid("terminal qualification disagrees with independent source")
    }
    if let qualification {
        let end = qualification["end"]
        guard qualification["version"]?.intValue == 1,
              qualification["target"] == .string(LiveArchiveIdentity.scoreTarget),
              qualification["producer"] == .string("local_fork_release_v1"),
              qualification["game_build"] == .string(source.gameBuild),
              qualification["game_sha256"] == .string(source.gameSHA256),
              qualification["engine_sha256"] == .string(source.engineSHA256),
              qualification["run_id"] == .string(source.runID), qualification["start_id"] == .string(source.startID),
              qualification["catalog_id"] == .string(source.catalogID),
              qualification["publication_id"] == .string(source.publicationID),
              qualification["archive_prefix_sha256"] == .string(digest),
              qualification["steps"]?.intValue == timeline.count,
              qualification["substantive_decisions"]?.intValue == timeline.filter(\.substantive).count,
              end?["kind"] == .string("terminal"), end?["revision"]?.intValue == timeline.count,
              end?["result"] == .string(outcome.result), end?["outcome_source"] == .string(outcome.source) else {
            throw LiveArchiveError.invalid("terminal qualification disagrees with the verified archive")
        }
    }
    guard identity.startup != .reusedProcess || qualification?["run_progress_scope"] == .string("per_run_v1") else {
        throw LiveArchiveError.invalid("reused process lacks attested per-run progress isolation")
    }
}

func archiveValidateStartReceipt(_ receipt: JSONValue?, identity: LiveArchiveIdentity) throws {
    guard receipt == identity.startReceipt else {
        throw LiveArchiveError.invalid("Native start receipt disagrees with the archive identity")
    }
}

func archiveNativeStartSequence(_ bootstrap: JSONValue?, sourceProfile: ArchiveProcessProfile) throws -> Int {
    let start = bootstrap?["start"]
    guard let startSequence = archiveCount(start?["sequence"]), startSequence > 0,
          start?["command"] == .string("start_run"),
          start?["response_type"] == .string("decision") else {
        throw LiveArchiveError.invalid("initial decision lacks a successful native start")
    }
    if sourceProfile == .freshProcess {
        guard bootstrap?["ready"]?["type"] == .string("ready") else {
            throw LiveArchiveError.invalid("fresh process lacks its own initial ready and start")
        }
        if startSequence > 1 {
            guard startSequence == 3, let preflight = bootstrap?["preflight"]?.arrayValue, preflight.count == 2,
                  preflight[0]["sequence"] == .number(1), preflight[0]["command"] == .string("autospire_grpo_start"),
                  preflight[0]["response_type"] == .string("grpo_start"), preflight[1]["sequence"] == .number(2) else {
                throw LiveArchiveError.invalid("fresh process has commands preceding start without verified preflight")
            }
            let registry = preflight[1]
            switch (registry["command"]?.stringValue, registry["response_type"]?.stringValue) {
            case ("autospire_static_catalog", "static_catalog"), ("autospire_runtime_identity", "runtime_identity"):
                break
            default:
                throw LiveArchiveError.invalid("fresh process has commands preceding start without verified preflight")
            }
        }
    }
    return startSequence
}

func archiveValidateTimeline(
    _ summary: JSONValue, timeline: [ArchiveSequence], sourceProfile: ArchiveProcessProfile
) throws {
    let startSequence = try archiveNativeStartSequence(summary["bootstrap"], sourceProfile: sourceProfile)
    guard let first = timeline.first, let last = timeline.last, startSequence < first.sequence else {
        throw LiveArchiveError.invalid("initial decision lacks a successful native start")
    }
    let counts = summary["counts"]
    let rawBatches = summary["automatic_advance_batches"] ?? .array([])
    guard let batches = rawBatches.arrayValue, counts?["automatic_advance_writes"]?.intValue == batches.count else {
        throw LiveArchiveError.invalid("summary disagrees with automatic command count")
    }
    var automatic: [Int: ArchiveAutomaticBatch] = [:]
    for row in batches {
        let wire = row["wire"]
        guard wire?["command"] == .string("advance"), wire?["response_type"] == .string("advance_result"),
              let sequence = archiveCount(wire?["sequence"]), sequence > startSequence, sequence <= last.sequence,
              automatic[sequence] == nil, let revision = archiveCount(row["revision"]),
              let steps = archiveCount(row["steps"]), steps <= 32,
              let stop = row["stop"]?.stringValue, ArchiveAutomaticBatch.validStop(stop, steps: steps) else {
            throw LiveArchiveError.invalid("summary has an invalid automatic advance batch")
        }
        automatic[sequence] = ArchiveAutomaticBatch(sequence: sequence, revision: revision, steps: steps,
            stop: stop, responseType: "advance_result")
    }
    let automaticSteps = timeline.filter { $0.automaticIndex != nil }.count
    let substantive = timeline.filter(\.substantive).count
    let expected: [String: Int] = [
        "trusted_successors": timeline.count, "automatic_steps": automaticSteps,
        "native_action_writes": timeline.count - automaticSteps, "attempts": timeline.count - automaticSteps,
        "rejected": 0, "interrupted": 0, "abandoned": 0, "policy_failures": 0, "duplicated_requests": 0,
        "substantive": substantive, "forced": timeline.count - substantive,
    ]
    guard expected.allSatisfy({ counts?[$0.key]?.intValue == $0.value }),
          let steps = summary["steps"]?.arrayValue, steps.count == timeline.count else {
        throw LiveArchiveError.invalid("summary disagrees with the completed action stream")
    }
    var seen: [Int: Int] = [:]
    for (index, position) in timeline.enumerated() {
        let step = steps[index]
        let terminal = index == timeline.count - 1
        guard step["status"] == .string(terminal ? "terminal" : "advanced"), step["history_result"] == .string("committed"),
              step["substantive"] == .bool(position.substantive),
              step["automatic_index"]?.intValue == position.automaticIndex else {
            throw LiveArchiveError.invalid("summary disagrees with the completed action stream")
        }
        if let automaticIndex = position.automaticIndex {
            guard let batch = automatic[position.sequence], automaticIndex < batch.steps,
                  batch.revision + automaticIndex == index, step["sequence"]?.intValue == position.sequence,
                  automaticIndex + 1 != batch.steps || terminal == (batch.stop == "terminal") else {
                throw LiveArchiveError.invalid("summary disagrees with the completed action stream")
            }
            seen[position.sequence, default: 0] += 1
        } else {
            guard step["automatic_index"] == nil,
                  step["wire"]?["command"] == .string("action"),
                  step["wire"]?["sequence"]?.intValue == position.sequence, automatic[position.sequence] == nil else {
                throw LiveArchiveError.invalid("summary disagrees with the completed action stream")
            }
        }
    }
    guard automatic.allSatisfy({ seen[$0.key, default: 0] == $0.value.steps }) else {
        throw LiveArchiveError.invalid("summary disagrees with the completed action stream")
    }
}
