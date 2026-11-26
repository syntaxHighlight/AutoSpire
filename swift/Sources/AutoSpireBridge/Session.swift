import AutoSpireCore
import Foundation

public struct DecisionRef: Codable, Hashable, Sendable {
    public let runID: String
    public let revision: Int

    public init(runID: String, revision: Int) {
        self.runID = runID
        self.revision = revision
    }

    enum CodingKeys: String, CodingKey {
        case runID = "run_id", revision
    }
}

/// The structured decision consumed by policy and archive writers.
public struct DecisionSnapshot: Sendable {
    public let ref: DecisionRef
    public let nativeRevision: String
    public let catalogID: String
    public let publicationID: String
    public let observation: JSONValue
    public let actions: ActionSpace?
    public let cardRefScope: String?
    public let inventoryValuesSource: String?
    public let powerValuesSource: String?

    public init(
        ref: DecisionRef,
        nativeRevision: String,
        catalogID: String,
        publicationID: String,
        observation: JSONValue,
        actions: ActionSpace?,
        cardRefScope: String? = nil,
        inventoryValuesSource: String? = nil,
        powerValuesSource: String? = nil
    ) {
        self.init(ref: ref, nativeRevision: nativeRevision, catalogID: catalogID, publicationID: publicationID,
            projectedObservation: ModelObservationProjection.observation(observation), actions: actions,
            cardRefScope: cardRefScope, inventoryValuesSource: inventoryValuesSource, powerValuesSource: powerValuesSource)
    }

    init(
        ref: DecisionRef, nativeRevision: String, catalogID: String, publicationID: String,
        projectedObservation: JSONValue, actions: ActionSpace?, cardRefScope: String?,
        inventoryValuesSource: String?, powerValuesSource: String?
    ) {
        self.ref = ref
        self.nativeRevision = nativeRevision
        self.catalogID = catalogID
        self.publicationID = publicationID
        self.observation = projectedObservation
        self.actions = actions
        self.cardRefScope = cardRefScope
        self.inventoryValuesSource = inventoryValuesSource
        self.powerValuesSource = powerValuesSource
    }
}

public struct ActionSubmission: Equatable, Sendable {
    public let before: DecisionRef
    public let requestID: String
    public let action: CompleteAction

    public init(before: DecisionRef, requestID: String, action: CompleteAction) {
        self.before = before
        self.requestID = requestID
        self.action = action
    }
}

public enum SessionStatus: String, Codable, Sendable {
    case advanced, terminal, rejected, interrupted, abandoned
}

public struct SessionInterruption: Codable, Equatable, Sendable {
    public enum Code: String, Codable, Sendable {
        case unsupportedDecision = "unsupported_decision"
        case invalidObservation = "invalid_observation"
        case engineFailure = "engine_failure"
        case resultUnconfirmed = "result_unconfirmed"
    }

    public let code: Code
    public let detail: String
    public let diagnostic: JSONValue?

    public init(code: Code, detail: String, diagnostic: JSONValue? = nil) {
        self.code = code
        self.detail = detail
        self.diagnostic = diagnostic
    }
}

public struct SessionRejection: Codable, Equatable, Sendable {
    public enum Code: String, Codable, Sendable {
        case staleDecision = "stale_decision"
        case illegalAction = "illegal_action"
        case requestIDConflict = "request_id_conflict"
    }

    public let code: Code
    public let detail: String

    public init(code: Code, detail: String) {
        self.code = code
        self.detail = detail
    }
}

/// A submitted intent and its verified execution or failure. `evidence` belongs to this transition.
public struct SessionResult: Sendable {
    public let submission: ActionSubmission
    public let status: SessionStatus
    public let previousNativeRevision: String?
    public let next: DecisionSnapshot?
    public let observed: JSONValue?
    public let nativeCommand: JSONValue?
    public let evidence: ExecutionEvidence?
    public let substantive: Bool
    public let automatic: Bool
    public let outcomeSource: String?
    public let interruption: SessionInterruption?
    public let rejection: SessionRejection?
    public let producerID: String?

    public init(
        submission: ActionSubmission,
        status: SessionStatus,
        previousNativeRevision: String? = nil,
        next: DecisionSnapshot? = nil,
        observed: JSONValue? = nil,
        nativeCommand: JSONValue? = nil,
        evidence: ExecutionEvidence? = nil,
        substantive: Bool = false,
        automatic: Bool = false,
        outcomeSource: String? = nil,
        interruption: SessionInterruption? = nil,
        rejection: SessionRejection? = nil,
        producerID: String? = nil
    ) {
        self.submission = submission
        self.status = status
        self.previousNativeRevision = previousNativeRevision
        self.next = next
        self.observed = observed
        self.nativeCommand = nativeCommand
        self.evidence = evidence
        self.substantive = substantive
        self.automatic = automatic
        self.outcomeSource = outcomeSource
        self.interruption = interruption
        self.rejection = rejection
        self.producerID = producerID
    }
}

public struct SessionAdvanceResult: Sendable {
    public let stop: String
    public let steps: [SessionResult]
    public let interruption: SessionInterruption?
    public let rejection: String?
    public let responseType: String?
}

struct VerifiedNativeStep: Sendable {
    let status: SessionStatus
    let revision: Int
    let nativeRevision: String

    var json: JSONValue {
        .object(["status": .string(status.rawValue), "revision": .number(Double(revision)),
                 "native_revision": .string(nativeRevision)])
    }
}

public enum SessionError: Error, Equatable, Sendable {
    case invalidIdentity
    case invalidInitialFrame
    case invalidAdvanceBudget
    case invalidDecision(String)
}

private struct PreparedDecision: Sendable {
    let publication: Publication
    let binding: BoundActions
    let snapshot: DecisionSnapshot

    init(
        publication: Publication, ref: DecisionRef, catalogID: String, publicationID: String,
        canonicalCardParameters: [String: JSONValue]
    ) throws {
        let binding = try BoundActions.bind(publication)
        let observation = try ObservationProjector.project(publication, binding: binding,
            canonicalCardParameters: canonicalCardParameters, semanticCardGroups: true)
        guard (binding.space == nil) == publication.isTerminal,
            (observation["scene"]?["type"]?.stringValue == "terminal") == publication.isTerminal
        else { throw SessionError.invalidDecision("Expected matching scene and action termination") }
        self.publication = publication
        self.binding = binding
        snapshot = DecisionSnapshot(ref: ref, nativeRevision: publication.revision, catalogID: catalogID,
            publicationID: publicationID, observation: observation, actions: binding.space,
            cardRefScope: publication.cardRefScope, inventoryValuesSource: publication.inventoryValuesSource,
            powerValuesSource: publication.powerValuesSource)
    }
}

/// A run on one exclusive command channel. Calls are serialized across suspension at the transport.
public actor GameSession {
    public typealias Send = @Sendable (JSONValue) async throws -> JSONValue

    public nonisolated let initial: DecisionSnapshot
    public nonisolated let producerID: String?
    private let send: Send
    private let canonicalCardParameters: [String: JSONValue]
    private var prepared: PreparedDecision?
    private var requests: [String: (ActionSubmission, Task<SessionResult, Never>)] = [:]
    private var tail: Task<Void, Never>?
    private var ledger: PolicyHistory
    public private(set) var interruption: SessionInterruption?
    public private(set) var collectionIssues: [String]
    private(set) var lastVerifiedNativeStep: VerifiedNativeStep?

    /// Provide `producerID` after verifying the launched producer's engine identity.
    public init(
        initialFrame: JSONValue,
        runID: String,
        catalogID: String,
        publicationID: String,
        producerID: String? = nil,
        catalog: DefinitionCatalog? = nil,
        send: @escaping Send
    ) throws {
        guard !runID.isEmpty, Self.isContentID(catalogID), Self.isContentID(publicationID),
            producerID.map(Self.isContentID) ?? true, catalog == nil || catalog?.id == catalogID
        else { throw SessionError.invalidIdentity }
        let publication = try Publication(frame: initialFrame)
        guard !publication.isRecovered, !publication.isTerminal,
            initialFrame["disclosures"] == nil, initialFrame["execution_progress"] == nil
        else { throw SessionError.invalidInitialFrame }
        let canonicalCardParameters = catalog?.canonicalCardParameters ?? [:]
        let decision = try PreparedDecision(publication: publication,
            ref: DecisionRef(runID: runID, revision: 0), catalogID: catalogID, publicationID: publicationID,
            canonicalCardParameters: canonicalCardParameters)
        self.initial = decision.snapshot
        self.producerID = producerID
        self.send = send
        self.canonicalCardParameters = canonicalCardParameters
        prepared = decision
        ledger = try PolicyHistory(initial: decision.snapshot)
        collectionIssues = publication.collectionIssues
    }

    public var current: DecisionSnapshot? { prepared?.snapshot }
    public var canAdvance: Bool { prepared?.publication.forcedCommand != nil }
    public var executionHistory: HistoryView<SessionResult> { ledger.execution }
    public var policyHistory: HistoryView<PolicyHistoryEntry> { ledger.settled }
    public var firstPolicyIssue: PolicyHistoryIssue? { ledger.firstIssue }

    public func policyInput() -> PolicyInput? { ledger.policyInput() }

    public func submit(_ submission: ActionSubmission) async -> SessionResult {
        guard submission.before.runID == initial.ref.runID, submission.before.revision >= 0 else {
            return reject(submission, .staleDecision, "Request does not belong to this run and revision")
        }
        guard !submission.requestID.isEmpty else {
            return reject(submission, .illegalAction, "Request ID is empty")
        }
        if let (prior, result) = requests[submission.requestID] {
            guard submission == prior else {
                return reject(submission, .requestIDConflict, "Request ID has a different submitted action or revision")
            }
            return await result.value
        }

        let previous = tail
        let result = Task {
            await previous?.value
            return await self.execute(submission)
        }
        requests[submission.requestID] = (submission, result)
        tail = Task { _ = await result.value }
        return await result.value
    }

    public func advance(before: DecisionRef, maxSteps: Int) async throws -> SessionAdvanceResult {
        guard (1...32).contains(maxSteps) else { throw SessionError.invalidAdvanceBudget }
        let previous = tail
        let result = Task {
            await previous?.value
            return await self.executeAdvance(before: before, maxSteps: maxSteps)
        }
        tail = Task { _ = await result.value }
        return await result.value
    }

    private func execute(_ submission: ActionSubmission) async -> SessionResult {
        guard let previous = prepared, let space = previous.binding.space,
            submission.before == previous.snapshot.ref
        else { return reject(submission, .staleDecision, "Before does not identify the current active decision") }
        guard space.root(for: submission.action) != nil else {
            return reject(submission, .illegalAction, "Action is outside the published domain", previous: previous)
        }
        guard let command = previous.binding.route(submission.action, expectedRevision: previous.publication.revision) else {
            return interrupt(submission, .unsupportedDecision, "Published action lacks a native route", previous: previous)
        }

        let frame: JSONValue
        do { frame = try await send(command) } catch {
            return interrupt(submission, .resultUnconfirmed, String(describing: error), previous: previous, command: command)
        }
        let type = frame["type"]?.stringValue
        if type != "decision", frame["disclosures"] != nil || frame["execution_progress"] != nil {
            return interrupt(submission, .resultUnconfirmed, "Expected evidence on a direct successor", previous: previous, command: command)
        }
        if type == "error" {
            let detail = frame["message"]?.nonemptyWireString ?? "Native action failed"
            let kind = frame["error_kind"]?.stringValue
            if kind == "rejection" {
                return reject(submission, .illegalAction, detail, previous: previous, command: command)
            }
            return interrupt(submission, kind == "fault" ? .engineFailure : .resultUnconfirmed, detail,
                previous: previous, command: command, diagnostic: Self.nativeDiagnostic(frame))
        }

        let confirmingTrial = Self.confirmsTrial(submission.action, previous: previous.publication)
        if type == "abandon_result" {
            guard confirmingTrial, frame["outcome"]?.stringValue == "abandoned", frame["victory"] == nil else {
                return interrupt(submission, .resultUnconfirmed, "Unverified native abandonment", previous: previous, command: command)
            }
            let result = SessionResult(submission: submission, status: .abandoned,
                previousNativeRevision: previous.publication.revision, observed: previous.snapshot.observation,
                nativeCommand: command, producerID: producerID)
            do { try ledger.apply(result) } catch {
                return interrupt(submission, .invalidObservation, String(describing: error), previous: previous, command: command)
            }
            lastVerifiedNativeStep = .init(status: .abandoned, revision: previous.snapshot.ref.revision,
                nativeRevision: previous.publication.revision)
            prepared = nil
            return result
        }
        guard type == "decision", frame["recovered_from"] == nil, !confirmingTrial else {
            return interrupt(submission, .resultUnconfirmed, "Expected the direct successor of the submitted action",
                previous: previous, command: command)
        }
        do {
            let after = try Publication(frame: frame)
            guard !ledger.hasSeenNativeRevision(after.revision), previous.publication.isDirectSuccessor(after) else {
                return interrupt(submission, .resultUnconfirmed, "Repeated or incompatible native revision",
                    previous: previous, command: command)
            }
            let evidence = try ExecutionEvidence(before: previous.publication, command: command, after: after)
            return commit(submission, previous: previous, after: after, command: command, evidence: evidence,
                completed: true, automatic: false)
        } catch {
            return interrupt(submission, .invalidObservation, String(describing: error), previous: previous, command: command)
        }
    }

    private func executeAdvance(before: DecisionRef, maxSteps: Int) async -> SessionAdvanceResult {
        var results: [SessionResult] = []
        var responseType: String?
        func stop(_ status: String, rejection: String? = nil) -> SessionAdvanceResult {
            SessionAdvanceResult(stop: status, steps: results, interruption: interruption, rejection: rejection,
                responseType: responseType)
        }
        func fail(_ code: SessionInterruption.Code, _ detail: String, diagnostic: JSONValue? = nil) -> SessionAdvanceResult {
            seal(SessionInterruption(code: code, detail: detail, diagnostic: diagnostic))
            return stop("interrupted")
        }

        guard let start = prepared, start.snapshot.ref == before else { return stop("stale") }
        guard start.publication.forcedCommand != nil else { return stop("external") }
        let request: JSONValue = .object(["cmd": .string("advance"),
            "revision": .string(start.publication.revision), "max_steps": .number(Double(maxSteps))])
        let frame: JSONValue
        do { frame = try await send(request) } catch {
            return fail(.resultUnconfirmed, String(describing: error))
        }
        responseType = frame["type"]?.stringValue
        if responseType == "error" {
            let detail = frame["message"]?.nonemptyWireString ?? "Native advance failed"
            let kind = frame["error_kind"]?.stringValue
            if kind == "rejection", frame["steps"] == nil, frame["disclosures"] == nil,
               frame["execution_progress"] == nil {
                return stop("rejected", rejection: detail)
            }
            return fail(kind == "fault" ? .engineFailure : .resultUnconfirmed, detail,
                diagnostic: Self.nativeDiagnostic(frame))
        }

        let batch: AdvanceReceipt
        do { batch = try AdvanceReceipt(start: start.publication, frame: frame, request: request) } catch {
            return fail(.invalidObservation, String(describing: error))
        }
        for step in batch.transitions {
            guard let previous = prepared, previous.publication.revision == step.before.revision,
                !ledger.hasSeenNativeRevision(step.after.revision)
            else { return fail(.resultUnconfirmed, "Advance reused or disconnected a native revision") }
            guard let space = previous.binding.space, space.roots.count == 1,
                case let .finite(action) = space.roots[0],
                previous.binding.route(action, expectedRevision: previous.publication.revision) == step.command
            else { return fail(.unsupportedDecision, "Advance did not execute the bound singleton action") }

            let submission = ActionSubmission(before: previous.snapshot.ref, requestID: UUID().uuidString, action: action)
            let result = commit(submission, previous: previous, after: step.after, command: step.command,
                evidence: step.evidence, completed: step.completed, automatic: true)
            guard result.status != .interrupted else { return stop("interrupted") }
            requests[submission.requestID] = (submission, Task { result })
            results.append(result)
        }
        if let failure = batch.failure {
            let code: SessionInterruption.Code =
                failure["error_kind"] == .string("unconfirmed") ? .resultUnconfirmed : .engineFailure
            return fail(code, failure["message"]?.nonemptyWireString ?? "Native advance was interrupted",
                diagnostic: Self.nativeDiagnostic(failure))
        }
        if batch.stop == .noProgress { return fail(.resultUnconfirmed, "Advance did not change the native decision") }
        return stop(batch.stop.rawValue)
    }

    private func commit(
        _ submission: ActionSubmission,
        previous: PreparedDecision,
        after: Publication,
        command: JSONValue,
        evidence: ExecutionEvidence,
        completed: Bool,
        automatic: Bool
    ) -> SessionResult {
        let (revision, overflow) = submission.before.revision.addingReportingOverflow(1)
        if overflow {
            return interrupt(submission, .invalidObservation, "Local decision revision exhausted",
                previous: previous, command: command)
        }
        let next: PreparedDecision
        do {
            next = try PreparedDecision(publication: after,
                ref: DecisionRef(runID: initial.ref.runID, revision: revision),
                catalogID: initial.catalogID, publicationID: initial.publicationID,
                canonicalCardParameters: canonicalCardParameters)
        } catch let error as ActionContractError {
            return interrupt(submission, .unsupportedDecision, String(describing: error), previous: previous, command: command)
        } catch {
            return interrupt(submission, .invalidObservation, String(describing: error), previous: previous, command: command)
        }

        let outcome = Self.nativeOutcome(after)
        if after.isTerminal, !completed || producerID == nil || outcome == nil {
            return interrupt(submission, .resultUnconfirmed, "Terminal publication lacks verified native outcome",
                previous: previous, command: command, observed: next.snapshot.observation)
        }
        let result = SessionResult(submission: submission, status: after.isTerminal ? .terminal : .advanced,
            previousNativeRevision: previous.publication.revision, next: next.snapshot, nativeCommand: command,
            evidence: evidence, substantive: !automatic && previous.binding.space?.hasChoice == true,
            automatic: automatic, outcomeSource: outcome, producerID: producerID)
        do { try ledger.apply(result) } catch {
            return interrupt(submission, .invalidObservation, String(describing: error), previous: previous, command: command)
        }
        lastVerifiedNativeStep = .init(status: result.status, revision: next.snapshot.ref.revision,
            nativeRevision: next.publication.revision)
        if collectionIssues.isEmpty {
            collectionIssues = evidence.collectionIssues.isEmpty ? after.collectionIssues : evidence.collectionIssues
        }
        prepared = next
        return result
    }

    private func reject(_ submission: ActionSubmission, _ code: SessionRejection.Code, _ detail: String,
        previous: PreparedDecision? = nil, command: JSONValue? = nil) -> SessionResult {
        SessionResult(submission: submission, status: .rejected,
            previousNativeRevision: previous?.publication.revision, nativeCommand: command,
            rejection: SessionRejection(code: code, detail: detail), producerID: producerID)
    }

    private func interrupt(_ submission: ActionSubmission, _ code: SessionInterruption.Code, _ detail: String,
        previous: PreparedDecision, command: JSONValue? = nil, observed: JSONValue? = nil,
        diagnostic: JSONValue? = nil) -> SessionResult {
        let reason = SessionInterruption(code: code, detail: detail, diagnostic: diagnostic)
        seal(reason)
        return SessionResult(submission: submission, status: .interrupted,
            previousNativeRevision: previous.publication.revision,
            observed: observed ?? previous.snapshot.observation, nativeCommand: command,
            interruption: reason, producerID: producerID)
    }

    private static func nativeDiagnostic(_ fault: JSONValue) -> JSONValue? {
        guard let diagnostic = fault["diagnostic"]?.objectValue else { return nil }
        var fields: [String: JSONValue] = [:]
        for key in ["stage", "action", "action_definition", "turn_loop", "executor_action", "executor_task"] {
            if let value = diagnostic[key], value == .null || value.stringValue.map({ $0.utf8.count <= 160 }) == true {
                fields[key] = value
            }
        }
        for key in ["native_outcome_confirmed", "executor_running", "queue_empty"] {
            if let value = diagnostic[key], value == .null || value.boolValue != nil { fields[key] = value }
        }
        return fields.isEmpty ? nil : .object(fields)
    }

    private func seal(_ reason: SessionInterruption) {
        prepared = nil
        interruption = reason
        ledger.sealInterrupted(reason)
    }

    private static func isContentID(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    private static func confirmsTrial(_ action: CompleteAction, previous: Publication) -> Bool {
        guard case let .choose(selected, _) = action, selected.count == 1 else { return false }
        return previous.extensions["choices"]?.arrayValue?.contains {
            $0["event_id"]?.stringValue == "EVENT.TRIAL"
                && $0["page_key"]?.stringValue == "ABANDON_RUN_CONFIRMATION.header"
                && $0["option_key"]?.stringValue == "GENERIC_POPUP.confirm"
                && $0["ref"]?.stringValue == selected[0]
        } == true
    }

    private static func nativeOutcome(_ publication: Publication) -> String? {
        guard publication.isTerminal, let source = publication.frame["outcome_source"]?.stringValue,
            let victory = publication.frame["victory"]?.boolValue
        else { return nil }
        if victory { return source == "run_ended_victory" ? source : nil }
        return source == "run_ended_defeat" || source == "player_death_completed" ? source : nil
    }
}
