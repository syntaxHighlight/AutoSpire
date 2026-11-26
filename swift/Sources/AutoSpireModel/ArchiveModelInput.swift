import AutoSpireBridge
import AutoSpireCore

public extension PolicyTrainingStep {
    /// Continues only across the settled observations that the archive reader verified.
    static func episode(from run: VerifiedLiveRun) throws -> [PolicyTrainingStep] {
        var episode: [PolicyTrainingStep] = []
        try visitVerifiedHistory(run) { entry, before, after, _ in
            episode.append(try PolicyTrainingStep(entry: entry, before: before, after: after))
        }
        return episode
    }
}

func visitVerifiedHistory(
    _ run: VerifiedLiveRun, cachedScene: (DecisionRef, JSONValue) -> SceneRecords? = { _, _ in nil },
    visit: (PolicyHistoryEntry, PolicyTransitionFrame, PolicyTransitionFrame, Bool) throws -> Void
) throws {
    func frame(_ ref: DecisionRef, _ observation: JSONValue) throws -> PolicyTransitionFrame {
        try PolicyTransitionFrame(cachedScene(ref, observation) ?? SceneRecords(projectedObservation: observation))
    }
    var previous: (DecisionRef, PolicyTransitionFrame)?
    for (index, entry) in run.settledHistory.enumerated() {
        try Task.checkCancellation()
        let lower = entry.before.revision
        let upper = entry.after.revision
        guard lower >= 0, upper > lower, upper <= run.transitions.count,
              entry.before.runID == run.identity.runID, entry.after.runID == run.identity.runID else {
            throw ModelInputError.invalidObservation("Settled history crosses its verified transition boundary")
        }
        let before: PolicyTransitionFrame
        if let (reference, snapshot) = previous {
            guard reference == entry.before else {
                throw ModelInputError.invalidObservation("Settled history has a decision gap")
            }
            before = snapshot
        } else {
            before = try frame(entry.before, entry.observation)
        }
        let after = try frame(entry.after, entry.nextObservation)
        try visit(entry, before, after, index + 1 == run.settledHistory.count)
        previous = (entry.after, after)
    }
}
