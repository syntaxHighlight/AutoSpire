import AutoSpireBridge
import AutoSpireCore

struct GRPOCachedDecision: Sendable {
    let snapshot: DecisionSnapshot
    let input: PreparedPolicyHostActionInput
    let estimatedBytes: Int

    func matches(_ entry: PolicyHistoryEntry) -> Bool {
        snapshot.ref == entry.before && snapshot.observation == entry.observation
            && input.space.hasSameDomain(as: entry.actionSpace)
    }
}

struct GRPOCachedTransition: Sendable {
    let entry: PolicyHistoryEntry
    let history: PolicyTrainingHistory
    let columns: PreparedEntityTokens
    let estimatedBytes: Int

    func matches(_ verified: PolicyHistoryEntry) -> Bool {
        entry.before == verified.before && entry.after == verified.after && entry.action == verified.action
            && entry.continuity == verified.continuity
            && entry.observation == verified.observation
            && entry.actionSpace.hasSameDomain(as: verified.actionSpace)
            && entry.nextObservation == verified.nextObservation
    }
}

struct GRPOCachedRun: Sendable {
    let layout: GRPOHostLayout
    var decisions: [Int: GRPOCachedDecision] = [:]
    var transitions: [Int: GRPOCachedTransition] = [:]
    var estimatedBytes = 0
    var lastUsed = 0
}

struct GRPOHostColumnUse: Sendable {
    var decisions = 0
    var transitions = 0
    var rebuiltDecisions = 0
    var rebuiltTransitions = 0
    var mismatches = 0
}

/// Retains immutable host inputs for one collection group until its archived runs are verified.
package actor GRPOHostColumnCache {
    private let budget: Int
    private var runs: [String: GRPOCachedRun] = [:]
    private var estimatedBytes = 0
    private var checkedOutBytes = 0
    private var peakBytes = 0
    private var lastUsed = 0
    private var evictedRuns = 0
    private var rejectedDecisions = 0
    private var use = GRPOHostColumnUse()

    package init(byteBudget: Int) { budget = byteBudget }

    func remember(_ decision: GRPOCachedDecision, transitions: [GRPOCachedTransition],
                  preparer: ScenePolicyHostPreparer) {
        let runID = decision.snapshot.ref.runID
        let revision = decision.snapshot.ref.revision
        guard runs[runID]?.decisions[revision] == nil else { return }
        let layout = GRPOHostLayout(preparer)
        if let resident = runs[runID], resident.layout != layout {
            rejectedDecisions += 1
            return
        }
        let added = transitions.reduce(decision.estimatedBytes) { $0 + $1.estimatedBytes }
        // Resident runs can be evicted. Checked-out runs must stay charged until preparation finishes.
        guard added <= budget - checkedOutBytes else { rejectedDecisions += 1; return }
        while added > budget - estimatedBytes,
              let oldest = runs.min(by: { $0.value.lastUsed < $1.value.lastUsed })?.key,
              let evicted = runs.removeValue(forKey: oldest) {
            estimatedBytes -= evicted.estimatedBytes
            evictedRuns += 1
        }
        var run = runs.removeValue(forKey: runID) ?? GRPOCachedRun(layout: layout)
        run.decisions[revision] = decision
        for transition in transitions { run.transitions[transition.entry.before.revision] = transition }
        lastUsed += 1
        run.lastUsed = lastUsed
        run.estimatedBytes += added
        runs[runID] = run
        estimatedBytes += added
        peakBytes = max(peakBytes, estimatedBytes)
    }

    package nonisolated func prepare(_ run: VerifiedLiveRun, using preparer: ScenePolicyHostPreparer,
                                     includeDifference: Bool) async throws -> GRPOPreparedEpisode {
        let cached = await checkout(run.identity.runID)
        var stats = GRPOHostColumnUse()
        let result = Result {
            try preparer.prepareVerifiedGRPOEpisode(run, cached: cached, includeDifference: includeDifference, use: &stats)
        }
        await finish(estimatedBytes: cached?.estimatedBytes ?? 0, stats: stats)
        return try result.get()
    }

    private func checkout(_ runID: String) -> GRPOCachedRun? {
        let run = runs.removeValue(forKey: runID)
        checkedOutBytes += run?.estimatedBytes ?? 0
        return run
    }

    private func finish(estimatedBytes: Int, stats: GRPOHostColumnUse) {
        self.estimatedBytes -= estimatedBytes
        checkedOutBytes -= estimatedBytes
        use.decisions += stats.decisions
        use.transitions += stats.transitions
        use.rebuiltDecisions += stats.rebuiltDecisions
        use.rebuiltTransitions += stats.rebuiltTransitions
        use.mismatches += stats.mismatches
    }

    package var telemetry: JSONValue {
        .object([
            "budget_bytes": .number(Double(budget)),
            "peak_estimated_bytes": .number(Double(peakBytes)),
            "evicted_runs": .number(Double(evictedRuns)),
            "rejected_decisions": .number(Double(rejectedDecisions)),
            "reused_decisions": .number(Double(use.decisions)),
            "reused_transitions": .number(Double(use.transitions)),
            "rebuilt_decisions": .number(Double(use.rebuiltDecisions)),
            "rebuilt_transitions": .number(Double(use.rebuiltTransitions)),
            "mismatches": .number(Double(use.mismatches)),
        ])
    }
}
