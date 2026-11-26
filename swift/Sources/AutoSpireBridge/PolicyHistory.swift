import AutoSpireCore

fileprivate final class HistoryNode<Element: Sendable>: Sendable {
    let element: Element
    let previous: HistoryNode<Element>?
    let count: Int

    init(_ element: Element, previous: HistoryNode<Element>?) {
        self.element = element
        self.previous = previous
        count = (previous?.count ?? 0) + 1
    }
}

/// A retained immutable prefix. Get only the unconsumed suffix for incremental encoding.
public struct HistoryView<Element: Sendable>: Sendable, Sequence {
    fileprivate var tail: HistoryNode<Element>?
    public var count: Int { tail?.count ?? 0 }

    fileprivate mutating func append(_ element: Element) {
        tail = HistoryNode(element, previous: tail)
    }

    public func entries(after prefixCount: Int) throws -> [Element] {
        guard (0...count).contains(prefixCount) else { throw PolicyHistoryError.invalidPrefix }
        return suffixEntries(count - prefixCount)
    }

    public func makeIterator() -> IndexingIterator<[Element]> {
        suffixEntries(count).makeIterator()
    }

    private func suffixEntries(_ length: Int) -> [Element] {
        var entries: [Element] = []
        entries.reserveCapacity(length)
        var node = tail
        for _ in 0..<length {
            guard let current = node else { break }
            entries.append(current.element)
            node = current.previous
        }
        entries.reverse()
        return entries
    }
}

/// The two public observations around an entire substantive action and any forced settlement.
public struct PolicyHistoryEntry: Sendable {
    public let before: DecisionRef
    public let observation: JSONValue
    public let action: CompleteAction
    public let actionSpace: ActionSpace
    public let after: DecisionRef
    public let nextObservation: JSONValue
    public let disclosures: [JSONValue]
    public let continuity: ArchiveContinuity

    public init(
        before: DecisionRef, observation: JSONValue, action: CompleteAction, actionSpace: ActionSpace,
        after: DecisionRef, nextObservation: JSONValue, disclosures: [JSONValue] = [],
        continuity: ArchiveContinuity = .unobserved
    ) {
        self.init(before: before, projectedObservation: ModelObservationProjection.observation(observation),
            action: action, actionSpace: actionSpace, after: after,
            projectedNextObservation: ModelObservationProjection.observation(nextObservation), disclosures: disclosures,
            continuity: continuity)
    }

    fileprivate init(
        before: DecisionRef, projectedObservation: JSONValue, action: CompleteAction, actionSpace: ActionSpace,
        after: DecisionRef, projectedNextObservation: JSONValue, disclosures: [JSONValue], continuity: ArchiveContinuity
    ) {
        self.before = before
        self.observation = projectedObservation
        self.action = action
        self.actionSpace = actionSpace
        self.after = after
        self.nextObservation = projectedNextObservation
        self.disclosures = ModelObservationProjection.disclosures(disclosures)
        self.continuity = continuity
    }
}

public struct PolicyInput: Sendable {
    public let decision: DecisionSnapshot
    public let history: HistoryView<PolicyHistoryEntry>
}

public struct PolicyHistoryIssue: Equatable, Sendable {
    public enum Code: String, Sendable {
        case combatCardRefScopeMissing = "combat_card_ref_scope_not_provided"
        case unverifiedShopRemoval = "shop_removal_domain_unverified"
    }

    public let code: Code
    public let revision: Int
}

public enum PolicyHistoryError: Error, Equatable, Sendable {
    case invalidInitial
    case invalidPrefix
    case invalidReceipt(String)
}

public enum PolicyHistoryDisposition: Equatable, Sendable {
    case committed, duplicate, rejected, abandoned, interrupted
}

/// Tracks native commits for archival and folds intervening forced steps into policy-visible history.
public struct PolicyHistory: Sendable {
    private struct PendingStep: Sendable {
        let before: DecisionRef
        let observation: JSONValue
        let action: CompleteAction
        let actionSpace: ActionSpace
        var disclosures: [JSONValue]
        var continuity: ArchiveContinuity
    }

    private let initial: DecisionSnapshot
    private var pendingStep: PendingStep?
    private var requests: [String: (result: SessionResult, continuity: ArchiveContinuity)] = [:]
    private var seenNativeRevisions: Set<String>
    public private(set) var execution = HistoryView<SessionResult>()
    public private(set) var settled = HistoryView<PolicyHistoryEntry>()
    public private(set) var current: DecisionSnapshot?
    public private(set) var firstIssue: PolicyHistoryIssue?
    public private(set) var end: SessionStatus?
    public private(set) var interruption: SessionInterruption?

    public init(initial: DecisionSnapshot) throws {
        guard initial.actions != nil, initial.ref.revision == 0, !initial.ref.runID.isEmpty,
            !initial.nativeRevision.isEmpty, let scene = initial.observation["scene"]?["type"]?.stringValue,
            !scene.isEmpty, scene != "terminal"
        else { throw PolicyHistoryError.invalidInitial }
        self.initial = initial
        current = initial
        seenNativeRevisions = [initial.nativeRevision]
        firstIssue = Self.issue(in: initial)
    }

    public func policyInput() -> PolicyInput? {
        guard end == nil, firstIssue == nil, let current, current.actions != nil else { return nil }
        return PolicyInput(decision: current, history: settled)
    }

    func hasSeenNativeRevision(_ revision: String) -> Bool {
        seenNativeRevisions.contains(revision)
    }

    /// Apply an already verified session result or its trusted archive replay equivalent.
    @discardableResult public mutating func apply(
        _ result: SessionResult, continuity: ArchiveContinuity = .unobserved
    ) throws -> PolicyHistoryDisposition {
        let submission = result.submission
        guard submission.before.runID == initial.ref.runID, submission.before.revision >= 0,
            !submission.requestID.isEmpty
        else { throw PolicyHistoryError.invalidReceipt("Receipt does not belong to this run") }
        if result.status == .rejected, result.rejection?.code == .requestIDConflict { return .rejected }
        if let prior = requests[submission.requestID] {
            guard Self.sameReceipt(result, prior.result), continuity == prior.continuity else {
                throw PolicyHistoryError.invalidReceipt("Request repeats with different execution facts")
            }
            return .duplicate
        }
        if result.status == .rejected, result.rejection?.code == .staleDecision {
            requests[submission.requestID] = (result, continuity)
            return .rejected
        }
        guard let previous = current, end == nil, previous.ref == submission.before,
            previous.nativeRevision == result.previousNativeRevision
        else { throw PolicyHistoryError.invalidReceipt("Receipt does not bind the current active decision") }

        switch result.status {
        case .rejected:
            guard result.rejection?.code == .illegalAction else {
                throw PolicyHistoryError.invalidReceipt("Missing rejection reason")
            }
            requests[submission.requestID] = (result, continuity)
            return .rejected
        case .abandoned, .interrupted:
            guard result.status == .abandoned || result.interruption != nil else {
                throw PolicyHistoryError.invalidReceipt("Missing interruption reason")
            }
            end = result.status
            interruption = result.interruption
            current = nil
            pendingStep = nil
            requests[submission.requestID] = (result, continuity)
            return result.status == .abandoned ? .abandoned : .interrupted
        case .advanced, .terminal:
            try append(result, from: previous, continuity: continuity)
            return .committed
        }
    }

    mutating func sealInterrupted(_ reason: SessionInterruption) {
        end = .interrupted
        interruption = reason
        current = nil
        pendingStep = nil
    }

    private mutating func append(
        _ result: SessionResult, from previous: DecisionSnapshot, continuity: ArchiveContinuity
    ) throws {
        let terminal = result.status == .terminal
        guard let next = result.next, let evidence = result.evidence, previous.ref.revision < Int.max,
            next.ref.runID == previous.ref.runID, next.ref.revision == previous.ref.revision + 1,
            next.catalogID == previous.catalogID, next.publicationID == previous.publicationID,
            !next.nativeRevision.isEmpty, !seenNativeRevisions.contains(next.nativeRevision),
            (next.actions == nil) == terminal,
            let nextScene = next.observation["scene"]?["type"]?.stringValue,
            !nextScene.isEmpty, (nextScene == "terminal") == terminal
        else { throw PolicyHistoryError.invalidReceipt("Successor did not bind a new decision in this run") }
        guard let actions = previous.actions, actions.root(for: result.submission.action) != nil,
            result.substantive == (!result.automatic && actions.hasChoice)
        else { throw PolicyHistoryError.invalidReceipt("Receipt disagrees with the published action domain") }
        if terminal {
            let outcome = next.observation["scene"]?["result"]?.stringValue
            let source = result.outcomeSource
            guard result.producerID != nil, (outcome == "victory" && source == "run_ended_victory")
                || (outcome == "defeat" && (source == "run_ended_defeat" || source == "player_death_completed"))
            else { throw PolicyHistoryError.invalidReceipt("Terminal observation lacks matching native outcome") }
        }

        requests[result.submission.requestID] = (result, continuity)
        execution.append(result)
        seenNativeRevisions.insert(next.nativeRevision)
        current = next
        if terminal { end = .terminal }
        if firstIssue == nil { firstIssue = Self.issue(in: next) }
        guard firstIssue == nil else {
            pendingStep = nil
            return
        }
        if result.substantive {
            pendingStep = PendingStep(before: previous.ref, observation: previous.observation,
                action: result.submission.action, actionSpace: actions, disclosures: evidence.disclosures,
                continuity: continuity)
        } else if let prior = pendingStep?.continuity {
            pendingStep?.disclosures.append(contentsOf: evidence.disclosures)
            pendingStep?.continuity = ArchiveContinuity(
                hand: prior.hand && continuity.hand,
                play: prior.play && continuity.play,
                enemies: prior.enemies && continuity.enemies)
        }
        if let pending = pendingStep, terminal || next.actions?.hasChoice == true {
            settled.append(PolicyHistoryEntry(before: pending.before, projectedObservation: pending.observation,
                action: pending.action, actionSpace: pending.actionSpace, after: next.ref,
                projectedNextObservation: next.observation, disclosures: pending.disclosures, continuity: pending.continuity))
            pendingStep = nil
        }
    }

    private static func sameReceipt(_ left: SessionResult, _ right: SessionResult) -> Bool {
        let leftNext = left.next
        let rightNext = right.next
        return left.submission == right.submission && left.status == right.status
            && left.previousNativeRevision == right.previousNativeRevision && left.nativeCommand == right.nativeCommand
            && left.observed == right.observed && left.evidence == right.evidence
            && left.substantive == right.substantive && left.automatic == right.automatic
            && left.outcomeSource == right.outcomeSource && left.interruption == right.interruption
            && left.rejection == right.rejection && left.producerID == right.producerID
            && leftNext?.ref == rightNext?.ref && leftNext?.nativeRevision == rightNext?.nativeRevision
            && leftNext?.catalogID == rightNext?.catalogID && leftNext?.publicationID == rightNext?.publicationID
            && leftNext?.cardRefScope == rightNext?.cardRefScope && leftNext?.observation == rightNext?.observation
            && leftNext?.inventoryValuesSource == rightNext?.inventoryValuesSource
            && leftNext?.powerValuesSource == rightNext?.powerValuesSource
            && leftNext?.actions?.json == rightNext?.actions?.json
    }

    private static func issue(in snapshot: DecisionSnapshot) -> PolicyHistoryIssue? {
        let observation = snapshot.observation
        if snapshot.cardRefScope != "combat_decision_v1", needsCombatCardScope(observation) {
            return PolicyHistoryIssue(code: .combatCardRefScopeMissing, revision: snapshot.ref.revision)
        }
        if hasUnverifiedShopRemoval(observation) {
            return PolicyHistoryIssue(code: .unverifiedShopRemoval, revision: snapshot.ref.revision)
        }
        return nil
    }

    private static func needsCombatCardScope(_ observation: JSONValue) -> Bool {
        let playerCombat = observation["player"]?["combat"]
        let combat = known(playerCombat)
        let scene = observation["scene"]
        let type = scene?["type"]?.stringValue
        let refs = observation["card_refs"]?.arrayValue ?? []
        let piles: Set<String> = ["draw", "discard", "exhaust"]
        if (known(combat?["hand"])?.arrayValue?.isEmpty == false) ||
            (known(combat?["play"])?.arrayValue?.isEmpty == false) || refs.contains(where: { ref in
                ref["zone"]?.stringValue.map(piles.contains) == true
            }) { return true }

        guard combat != nil || known(scene?["battle"]) != nil || type == "combat"
            || (type == "card_select" && scene?["selection"]?["ui"]?.stringValue == "hand")
        else { return false }

        let deck = Set(refs.compactMap { $0["zone"]?.stringValue == "deck" ? $0["key"]?.stringValue : nil })
        func isCombatUse(_ card: JSONValue) -> Bool {
            let kind = card["kind"]?.stringValue
            if kind == "inline" { return true }
            return kind == "reference" && card["key"]?.stringValue.map(deck.contains) != true
        }
        switch type {
        case "card_select": return scene?["selection"]?["candidates"]?.arrayValue?.contains(where: isCombatUse) == true
        case "card_reward": return scene?["cards"]?.arrayValue?.contains(where: isCombatUse) == true
        case "bundle_select": return scene?["bundles"]?.arrayValue?.contains {
            $0["cards"]?.arrayValue?.contains(where: isCombatUse) == true
        } == true
        default: return false
        }
    }

    private static func hasUnverifiedShopRemoval(_ observation: JSONValue) -> Bool {
        let scene = observation["scene"]
        guard scene?["type"]?.stringValue == "shop", known(scene?["room_type"])?.stringValue == "Shop",
            let entries = known(scene?["entries"])?.arrayValue,
            let relics = known(observation["player"]?["relics"])?.arrayValue
        else { return false }
        return relics.contains { known($0["definition"])?.stringValue == "RELIC.LORDS_PARASOL" }
            && entries.contains {
                $0["kind"]?.stringValue == "removal_service" && known($0["enabled"])?.boolValue == true
                    && known($0["used"])?.boolValue != false
            }
    }

    private static func known(_ wrapped: JSONValue?) -> JSONValue? {
        wrapped?["state"]?.stringValue == "known" ? wrapped?["value"] : nil
    }
}
