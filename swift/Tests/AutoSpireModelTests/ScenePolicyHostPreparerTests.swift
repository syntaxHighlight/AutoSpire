import AutoSpireBridge
import AutoSpireCore
import Testing

@testable import AutoSpireModel

struct ScenePolicyHostPreparerTests {
    @Test func fieldColumnsKeepKnownZeroAndDefinitionRowsDistinctFromMissingFields() throws {
        let host = try makeHost()
        let card = ModelToken(EntityRecord(
            kind: "card", fields: ["cost": known(.number(0)), "definition": known(.string("CARD.TEST"))]))
        let prepared = try host.prepareHistoryStep([card, ModelToken(components: [])])
        let columns = prepared.records
        let definition = try #require(columns.layout.firstIndex { $0.name == "definition" })
        let value = try #require(columns.layout.firstIndex { $0.name == "value" })
        let category = try #require(columns.layout.firstIndex { $0.name == "category" })
        let fieldCount = columns.layout.count
        #expect(prepared.count == 2)
        #expect(columns.recordCount == 3)
        #expect(columns.columns[definition] == .categorical([0, 0, 1]))
        #expect(columns.columns[value] == .numeric([0, 0, 0]))
        #expect(columns.present[category])
        #expect(!columns.present[value])
        #expect(columns.present[fieldCount + value])
        #expect(!columns.present[fieldCount + definition])
        #expect(columns.present[2 * fieldCount + definition])
        #expect(!columns.present[2 * fieldCount + category])
        #expect(prepared.fieldOwners == [0, 0, 0])
        #expect(prepared.fieldCounts == [3, 1])
        #expect(prepared.tagRows == [1, 2])
        #expect(prepared.tagComponents == [0, 0])
        #expect(prepared.tagCounts == [2])
        #expect(prepared.taggedTokenPositions == [0])
        #expect(prepared.vocabularyID == host.vocabularyID)
        #expect(prepared.estimatedPackedBytes > columns.estimatedPackedBytes)
    }

    @Test func rootsRelationsTargetsAndSettledHistoryShareHostLayout() throws {
        let host = try makeHost()
        let before = try scene(hp: 30)
        let after = try scene(hp: 27)
        let roots: [ActionRoot] = [.finite(.use(source: "a", target: nil)), .composition(.pendingCards)]
        let space = try ActionSpace(roots: roots, selections: [.pendingCards: CardSelection(
            candidates: ["a", "b"], minimum: 1, maximum: 2, ordered: true)])
        let played = CompleteAction.choose(selected: ["b", "a"], cards: nil)
        let step = try PolicyTrainingStep(scene: before, after: after, space: space, action: played)
        let online = try host.prepareActionInput(scene: before, space: space)
        let training = try host.prepareTrainingStep(step)
        let difference = try #require(training.difference)
        let first = try before.entity(referencedBy: "a")
        let second = try before.entity(referencedBy: "b")
        let a = try #require(before.position(of: first.address))
        let b = try #require(before.position(of: second.address))
        let player = try #require(before.position(of: EntityAddress(collection: "player", index: 0)))
        let power = try #require(before.position(of: EntityAddress(collection: "player.powers", index: 0)))
        let deck = try #require(before.position(of: EntityAddress(collection: "deck", index: 0)))

        #expect(online.sceneRecords == training.scene)
        #expect(online.roots.domain.index(of: played) == 1)
        #expect(online.roots.slots == [1, 2, 3, 4, 0, 0])
        #expect(online.roots.scenePositions == [nil, a, nil, nil])
        #expect(online.roots.features == training.roots?.features)
        #expect(online.sceneRelations == [
            SceneRelation(source: power, target: player, kind: .effectToOwner),
            SceneRelation(source: player, target: power, kind: .ownerToEffect),
        ])
        #expect(training.sceneRelations == online.sceneRelations)
        #expect(difference.relations == [
            ActionSceneRelation(actionPosition: 1, scenePosition: b, role: .selectedCard),
            ActionSceneRelation(actionPosition: 2, scenePosition: a, role: .selectedCard),
        ])
        #expect(difference.positions == [Int32(deck)])
        #expect(difference.positions == before.entities.indices.compactMap { position in
            step.targets[before.entities[position].address].map { _ in Int32(position) }
        })
        #expect(difference.targets.count == step.targets.count)
        let history = try host.prepareHistoryStep(step.historyTokens)
        #expect(history.count == step.historyTokens.count)
        #expect(history.count > difference.action.count)
        #expect(history.vocabularyID == online.sceneRecords.vocabularyID)
        #expect(history.tagRows.starts(with: difference.action.tagRows))
        #expect(history.fieldOwners.starts(with: difference.action.fieldOwners))

        let forcedSpace = try ActionSpace(roots: [.finite(.endTurn)])
        let forced = try PolicyTrainingStep(scene: before, after: after, space: forcedSpace, action: .endTurn)
        let forcedTraining = try host.prepareTrainingStep(forced, includePolicy: forced.space.hasChoice)
        #expect(forcedTraining.roots == nil)
        #expect(forcedTraining.difference?.positions == difference.positions)
        #expect(try host.prepareTrainingStep(forced, includePolicy: false, includeDifference: false).difference == nil)
    }

    @Test func detachedPreparationKeepsCallerIdentityAndRoutesInvalidReferences() async throws {
        let host = try makeHost()
        let requests = try (1...3).map { revision in
            (DecisionRef(runID: "run-\(revision % 2)", revision: revision), try scene(hp: 31 - revision))
        }
        let space = try ActionSpace(roots: [.finite(.use(source: "a", target: nil)), .finite(.endTurn)])
        let tasks = requests.reversed().map { reference, scene in
            Task.detached { (reference, try host.prepareActionInput(scene: scene, space: space)) }
        }
        var outputs: [DecisionRef: PreparedPolicyHostActionInput] = [:]
        for task in tasks {
            let (reference, output) = try await task.value
            outputs[reference] = output
        }
        #expect(outputs.count == requests.count)
        for (reference, scene) in requests {
            let expected = try host.prepareActionInput(scene: scene, space: space)
            let output = try #require(outputs[reference])
            #expect(output.sceneRecords == expected.sceneRecords)
            #expect(output.roots.features == expected.roots.features)
            #expect(output.roots.scenePositions == expected.roots.scenePositions)
        }
        let invalid = try ActionSpace(roots: [.finite(.use(source: "missing", target: nil))])
        #expect(throws: ModelInputError.unresolvedReference("missing")) {
            try host.prepareActionInput(scene: requests[0].1, space: invalid)
        }
    }

    private func makeHost() throws -> ScenePolicyHostPreparer {
        let vocabulary = EntityVocabulary(
            definitionCatalogID: "catalog", definitionIDs: ["CARD.TEST", "CARD.UNSEEN"],
            catalogCategories: [], acceptedTags: ["attack", "defend"],
            tagsByDefinition: ["CARD.TEST": ["defend", "attack", "defend"]])
        let configuration = try SceneModelConfiguration(
            width: 12, heads: 3, historySlots: 2, historyLayers: 1, sceneLayers: 1, decoderLayers: 1)
        return try ScenePolicyHostPreparer(vocabulary: vocabulary, configuration: configuration)
    }

    private func scene(hp: Int) throws -> SceneRecords {
        try SceneRecords(observation: .object([
            "player": .object([
                "hp": known(.number(Double(hp))),
                "powers": known(.array([.object(["definition": known(.string("POWER.TEST"))])])),
                "deck": known(.object(["groups": .array([.object([
                    "count": .number(hp >= 30 ? 2 : 1),
                    "description": .object(["definition": known(.string("CARD.TEST"))]),
                ])])])),
                "combat": known(.object(["hand": known(.array(["a", "b"].map { key in
                    .object(["key": .string(key), "zone": .string("hand"),
                             "description": .object(["definition": known(.string("CARD.TEST"))])])
                }))])),
            ]),
            "scene": .object(["type": .string("card_select")]),
            "card_refs": .array([]),
        ]))
    }
}
