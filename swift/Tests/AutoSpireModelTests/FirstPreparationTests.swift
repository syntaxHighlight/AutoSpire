import AutoSpireBridge
import AutoSpireCore
@testable import AutoSpireModel
import Testing

@Suite
struct FirstPreparationTests {
    @Test func adjacentSettledStepsStillRequireTheirOwnContinuity() throws {
        func combat(hp: Int, power: Int) -> JSONValue {
            let effect: JSONValue = .object(["key": .string("power"), "amount": known(.number(Double(power)))])
            let enemy: JSONValue = .object([
                "key": .string("enemy"), "hp": known(.number(Double(hp))), "powers": known(.array([effect])),
            ])
            return .object([
                "player": .object([:]),
                "scene": .object([
                    "type": .string("combat"), "battle": known(.object(["enemies": known(.array([enemy]))])),
                ]),
            ])
        }

        let observations = [combat(hp: 12, power: 3), combat(hp: 8, power: 2), combat(hp: 3, power: 2)]
        let frames = try observations.map { try PolicyTransitionFrame(SceneRecords(observation: $0)) }
        let space = try ActionSpace(roots: [.finite(.endTurn)])
        func history(at index: Int, continuity: ArchiveContinuity) throws -> PolicyTrainingHistory {
            let entry = PolicyHistoryEntry(
                before: DecisionRef(runID: "run", revision: index), observation: observations[index],
                action: .endTurn, actionSpace: space,
                after: DecisionRef(runID: "run", revision: index + 1), nextObservation: observations[index + 1],
                continuity: continuity)
            return try PolicyTrainingHistory(entry: entry, before: frames[index], after: frames[index + 1])
        }

        let aligned = try history(at: 0, continuity: ArchiveContinuity(hand: false, play: false, enemies: true))
        let unproven = try history(at: 1, continuity: .unobserved)
        #expect(aligned.historyTokens.first?.components.first?.record.kind == "action_token")
        #expect(aligned.historyTokens.contains { token in
            token.components.first?.record.kind == "difference.replace"
                && token.components.first?.record.fields["collection"] == .string("enemies")
        })
        #expect(aligned.historyTokens.contains { $0.components.contains { $0.record.kind == "power" } })
        #expect(unproven.historyTokens.contains { token in
            token.components.first?.record.kind == "difference.replace_collection"
                && token.components.first?.record.fields["collection"] == .string("enemies")
        })
    }

    @Test func deferredRewardLabelUsesTheSettledActionBinding() throws {
        let definition = known(.string("RELIC.PUBLISHED"))
        let reward: JSONValue = .object([
            "key": .string("reward"), "kind": .string("relic"), "definition": definition,
        ])
        let relic: JSONValue = .object(["definition": definition, "counter": known(.number(7))])
        func rewards(entries: [JSONValue], relics: [JSONValue]) -> JSONValue {
            .object([
                "player": .object(["relics": known(.array(relics))]),
                "scene": .object(["type": .string("rewards"), "entries": known(.array(entries))]),
            ])
        }
        let prior = rewards(entries: [reward], relics: [])
        let later = rewards(entries: [], relics: [relic])
        let action = CompleteAction.takeReward("reward")
        let space = try ActionSpace(roots: [.finite(action)])
        let entry = PolicyHistoryEntry(
            before: DecisionRef(runID: "run", revision: 0), observation: prior, action: action, actionSpace: space,
            after: DecisionRef(runID: "run", revision: 1), nextObservation: later)
        let before = try PolicyTransitionFrame(SceneRecords(observation: prior))
        let after = try PolicyTransitionFrame(SceneRecords(observation: later))
        let factual = try PolicyTrainingHistory(entry: entry, before: before, after: after)
        let deferred = try PolicyTrainingStep(entry: entry, before: before, after: after, history: factual)

        #expect(factual.actionTokens.contains { $0.referenceRole == .reward && $0.scenePosition != nil })
        #expect(deferred.targets[EntityAddress(collection: "scene", index: 0)]?.components.first?.record
            == EntityRecord(kind: "relic", fields: ["definition": definition]))
    }
}
