import AutoSpireBridge
import AutoSpireCore
import Testing

@testable import AutoSpireModel

@Test func grpoHostColumnCacheMatchesCompleteInputsIncludingNumericBitsAndSelectionOrder() throws {
    let fixture = try HostColumnFixture()
    let before = fixture.decision(runID: "run", hp: -0.0)
    let after = fixture.decision(runID: "run", revision: 1, hp: 1)
    let cached = GRPOCachedDecision(snapshot: before, input: try fixture.input(before), estimatedBytes: 60)
    let entry = PolicyHistoryEntry(before: before.ref, observation: before.observation, action: .endTurn,
        actionSpace: fixture.space, after: after.ref, nextObservation: after.observation)
    #expect(cached.matches(entry))

    let positiveZero = fixture.decision(runID: "run", hp: 0)
    #expect(!cached.matches(PolicyHistoryEntry(before: before.ref, observation: positiveZero.observation, action: .endTurn,
        actionSpace: fixture.space, after: after.ref, nextObservation: after.observation)))

    let reversed = try HostColumnFixture.space(candidates: ["b", "a"])
    #expect(!cached.matches(PolicyHistoryEntry(before: before.ref, observation: before.observation, action: .endTurn,
        actionSpace: reversed, after: after.ref, nextObservation: after.observation)))

    let history = try PolicyTrainingHistory(entry: entry,
        before: PolicyTransitionFrame(SceneRecords(projectedObservation: before.observation)),
        after: PolicyTransitionFrame(SceneRecords(projectedObservation: after.observation)))
    let transition = GRPOCachedTransition(entry: entry, history: history,
        columns: try fixture.preparer.prepareHistoryStep(history.historyTokens), estimatedBytes: 60)
    #expect(transition.matches(entry))
    #expect(!transition.matches(PolicyHistoryEntry(before: before.ref, observation: before.observation, action: .endTurn,
        actionSpace: fixture.space, after: after.ref, nextObservation: after.observation,
        continuity: ArchiveContinuity(hand: true, play: false, enemies: false))))
    #expect(!transition.matches(PolicyHistoryEntry(before: before.ref, observation: before.observation,
        action: .choose(selected: ["a"], cards: nil), actionSpace: fixture.space,
        after: after.ref, nextObservation: after.observation)))
}

@Test func grpoHostColumnCacheEvictsAResidentRunAndRejectsOversizedEntries() async throws {
    let fixture = try HostColumnFixture()
    let cache = GRPOHostColumnCache(byteBudget: 100)
    for (id, charge) in [("first", 60), ("second", 60), ("oversized", 101)] {
        let snapshot = fixture.decision(runID: id, hp: 1)
        let decision = GRPOCachedDecision(snapshot: snapshot, input: try fixture.input(snapshot), estimatedBytes: charge)
        await cache.remember(decision, transitions: [], preparer: fixture.preparer)
    }
    let telemetry = await cache.telemetry
    #expect(telemetry["peak_estimated_bytes"] == .number(60))
    #expect(telemetry["evicted_runs"] == .number(1))
    #expect(telemetry["rejected_decisions"] == .number(1))
}

private struct HostColumnFixture {
    let preparer: ScenePolicyHostPreparer
    let space: ActionSpace

    init() throws {
        space = try Self.space(candidates: ["a", "b"])
        let configuration = try SceneModelConfiguration(width: 12, heads: 3, historySlots: 2,
            historyLayers: 1, sceneLayers: 1, decoderLayers: 1)
        preparer = try ScenePolicyHostPreparer(vocabulary: EntityVocabulary(tokens: []), configuration: configuration)
    }

    static func space(candidates: [String]) throws -> ActionSpace {
        try ActionSpace(roots: [.finite(.endTurn), .composition(.pendingCards)],
            selections: [.pendingCards: CardSelection(candidates: candidates, minimum: 1, maximum: 2, ordered: false)])
    }

    func decision(runID: String, revision: Int = 0, hp: Double) -> DecisionSnapshot {
        DecisionSnapshot(ref: DecisionRef(runID: runID, revision: revision), nativeRevision: String(revision),
            catalogID: "catalog", publicationID: "publication", observation: .object([
                "player": .object(["hp": known(.number(hp))]),
                "scene": .object(["type": .string("card_select")]),
            ]), actions: space)
    }

    func input(_ snapshot: DecisionSnapshot) throws -> PreparedPolicyHostActionInput {
        try preparer.prepareActionInput(scene: SceneRecords(projectedObservation: snapshot.observation), space: space)
    }
}
