import AutoSpireBridge
import AutoSpireCore
import AutoSpireModel
import Foundation
import Testing

@Suite struct SceneReferenceTests {
    @Test func creatureReferencesUsePublicLocationsAndSurviveNativeKeyRenaming() throws {
        let original = try Self.combat(prefix: "opaque-original", target: 1)
        let renamed = try Self.combat(prefix: "opaque-renamed", target: 1)
        let retargeted = try Self.combat(prefix: "opaque-original", target: 0)
        let reindexed = try Self.combat(prefix: "opaque-original", target: 1, effectIndex: 4)
        let knownFields = Self.features(original)
        #expect(knownFields == Self.features(renamed))
        #expect(knownFields == Self.features(retargeted))
        #expect(knownFields == Self.features(reindexed))
        let projectedJSON = try canonicalJSON(knownFields)
        #expect(!projectedJSON.contains("opaque-original"))
        #expect(!projectedJSON.contains("Visible inspection body"))

        let hand = try original.entity(referencedBy: "opaque-original-hand").record.fields
        let preview = try #require(hand["description"]?["previews"]?["value"]?[0])
        let target = try #require(preview["target"]?["location"])
        #expect(target["collection"] == .string("enemies"))
        #expect(target["index"] == .number(1))
        #expect(target["definition"]?["value"] == .string("MONSTER.SAMPLE"))
        #expect(preview["attack_summary"]?["value"]?["per_hit"]?["value"] == .number(8))
        #expect(hand["description"]?["target_highlights"]?["value"]?[0]?["location"] == target)

        let inspections = original.entities.filter { $0.address.collection == "inspections" }
        try #require(inspections.count == 4)
        #expect(inspections[0].record.fields["subject"]?["location"] == target)
        #expect(inspections[1].record.fields["subject"]?["enemy"] == target)
        #expect(inspections[2].record.fields["subject"]?["owner"]?["location"] == target)
        #expect(reindexed.entities.filter { $0.address.collection == "inspections" }[2]
            .record.fields["subject"]?["index"] == .number(4))
        let orb = try #require(original.feature(inspections[3]).components.first).record.fields["subject"]
        #expect(orb?["position"] == .number(2))
        #expect(orb?["index"] == nil)
        let source = try original.entity(referencedBy: "opaque-original-hand").address
        let first = try original.entity(referencedBy: "opaque-original-enemy-0").address
        let second = try original.entity(referencedBy: "opaque-original-enemy-1").address
        #expect(original.targetedPreviews(from: source, to: first).isEmpty)
        #expect(original.targetedPreviews(from: source, to: second) == [preview])
        #expect(retargeted.targetedPreviews(from: source, to: first).count == 1)
        #expect(retargeted.targetedPreviews(from: source, to: second).isEmpty)
    }

    @Test func actionRolesDistinguishEqualPublicTargets() throws {
        let scene = try Self.combat(prefix: "same", target: 0)
        let first = CompleteAction.use(source: "same-hand", target: "same-enemy-0")
        let second = CompleteAction.use(source: "same-hand", target: "same-enemy-1")
        let space = try ActionSpace(roots: [.finite(first), .finite(second)])
        let firstTokens = try ActionRecords.complete(first, in: space, scene: scene, ordered: false)
        let secondTokens = try ActionRecords.complete(second, in: space, scene: scene, ordered: false)
        #expect(firstTokens[2].token.components.map(\.record) == secondTokens[2].token.components.map(\.record))
        let firstRelations = ActionRecords.attentionRelations(firstTokens)
        let secondRelations = ActionRecords.attentionRelations(secondTokens)
        #expect(firstRelations.map(\.role) == [.source, .target])
        #expect(firstRelations.first == secondRelations.first)
        let firstTarget = try #require(firstRelations.last)
        let secondTarget = try #require(secondRelations.last)
        #expect(scene.entities[firstTarget.scenePosition].address == EntityAddress(collection: "enemies", index: 0))
        #expect(scene.entities[secondTarget.scenePosition].address == EntityAddress(collection: "enemies", index: 1))
    }

    @Test func powerRowsKeepOwnFieldsAndBidirectionalOwnerRelationsAfterRowOrderChanges() throws {
        let firstEnemy = """
            {"key":"front","position":0,"slot":"FRONT","hp":9,"powers":[{"amount":3},{"amount":4}]}
            """
        let secondEnemy = """
            {"key":"back","position":1,"slot":"BACK","hp":9,"powers":[{"amount":3}]}
            """
        let emptyEnemy = """
            {"key":"empty","position":2,"slot":"MIDDLE","powers":[]}
            """
        func makeScene(_ enemies: [String]) throws -> SceneRecords {
            try SceneRecords(observation: Self.decode("""
                {"player":{"powers":[]},"scene":{"type":"combat","battle":{
                    "state":"known","value":{"enemies":[\(enemies.joined(separator: ","))]}}}}
                """))
        }
        for scene in try [makeScene([firstEnemy, secondEnemy, emptyEnemy]),
                          makeScene([emptyEnemy, secondEnemy, firstEnemy])] {
            #expect(scene.attentionRelations.count == 6)
            let front = try scene.entity(referencedBy: "front")
            let back = try scene.entity(referencedBy: "back")
            let empty = try scene.entity(referencedBy: "empty")
            let emptyPosition = try #require(scene.position(of: empty.address))
            #expect(!scene.attentionRelations.contains { $0.source == emptyPosition || $0.target == emptyPosition })
            let frontContent = try #require(scene.feature(front).components.first).record.fields
            #expect(frontContent["slot"] == .string("FRONT"))
            #expect(frontContent["position"] == nil)
            for (owner, expectedCount) in [(front, 2), (back, 1)] {
                let ownerPosition = try #require(scene.position(of: owner.address))
                let effects = scene.entities.enumerated().filter { $0.element.owner == owner.address }
                #expect(effects.count == expectedCount)
                for (effectPosition, effect) in effects {
                    let features = scene.feature(effect).components
                    #expect(features.map(\.record) == [effect.record])
                    #expect(scene.attentionRelations.contains(.init(source: effectPosition, target: ownerPosition, kind: .effectToOwner)))
                    #expect(scene.attentionRelations.contains(.init(source: ownerPosition, target: effectPosition, kind: .ownerToEffect)))
                }
            }
        }
    }

    @Test func mapAndGroupedPublicCardsRetainViewsAndShopAssociations() throws {
        let original = try Self.shop(prefix: "opaque-old")
        let renamed = try Self.shop(prefix: "opaque-new")
        #expect(Self.features(original) == Self.features(renamed))
        let projectedJSON = try canonicalJSON(Self.features(original))
        #expect(!projectedJSON.contains("opaque-old"))

        let mapNode = try #require(original.entity(at: EntityAddress(collection: "map.nodes", index: 0)))
        #expect(mapNode.record.fields["visited"]?["value"] == .bool(true))
        #expect(original.mapLayout?["nodes"]?[0]?["position"] == mapNode.record.fields["position"])
        let map = try #require(original.entity(at: EntityAddress(collection: "map", index: 0)))
        #expect(map.record.fields["current"] == .object(["state": .string("known"), "value": .null]))

        let group = try #require(original.entity(at: EntityAddress(collection: "deck", index: 0)))
        let deckOrder = try #require(original.entity(at: EntityAddress(collection: "deck.order", index: 0)))
        #expect(deckOrder.record.fields["display_order"] == .string("known"))
        #expect(group.record.fields["display_positions"] == .array([.number(0), .number(1)]))
        let firstCard = try original.entity(referencedBy: "opaque-old-first").record.fields
        #expect(firstCard["description"] == group.record.fields["description"])
        #expect(firstCard["views"] == group.record.fields["views"])
        #expect(firstCard["views"]?["value"]?[0]?["variant"] == .string("upgrade"))
        #expect(firstCard["sequence_position"] == .object(["state": .string("unknown")]))

        let removal = try original.entity(referencedBy: "opaque-old-removal").record.fields["card_argument"]
        let candidates = try #require(removal?["candidates"]?.arrayValue)
        #expect(candidates.map { $0["index"] } == [.number(1), .number(0)])
        #expect(candidates.allSatisfy { $0["definition"]?["value"] == .string("CARD.BASH") })
        #expect(removal?["previews"]?["value"]?[0]?["card"] == candidates[1])

        let shop = try #require(original.entity(at: EntityAddress(collection: "scene", index: 0)))
        let slot = try #require(shop.record.fields["slots"]?["cards"]?["value"]?[0])
        #expect(slot["ordinal"] == .number(0))
        #expect(slot["entry"]?["collection"] == .string("scene.entries"))
        #expect(slot["entry"]?["index"] == .number(1))
        #expect(slot["entry"]?["definition"]?["value"] == .string("CARD.STRIKE"))
        let entry = try original.entity(referencedBy: "opaque-old-entry")
        #expect(entry.record.fields["shelf_position"] == .object(["shelf": .string("cards"), "ordinal": .number(0)]))
        let offer = try original.entity(referencedBy: "opaque-old-offer")
        let inspection = try #require(original.entity(at: EntityAddress(collection: "inspections", index: 0)))
        #expect(inspection.record.fields["subject"]?["location"]?["collection"] == .string(offer.address.collection))
        #expect(inspection.record.fields["subject"]?["location"]?["index"] == .number(Double(offer.address.index)))
    }

    @Test func cardGroupRenumberingKeepsPublicDisplayAndGameplayPositions() throws {
        func scene(first: String, second: String, display: [Int], sequenceGroup: Int) throws -> SceneRecords {
            try SceneRecords(observation: .object([
                "scene": .object(["type": .string("map")]),
                "player": .object(["deck": .object(["state": .string("known"), "value": .object([
                    "kind": .string("inline"), "value": .object([
                        "groups": .array([first, second].map { definition in .object([
                            "count": .number(2), "description": .object(["definition": .string(definition)]),
                        ]) }),
                        "display_order": .object(["state": .string("known"), "value": .array(display.map { .number(Double($0)) })]),
                        "sequence": .object(["state": .string("known"), "value": .object([
                            "kind": .string("sparse"), "positions": .array([.object([
                                "position": .number(3), "group": .number(Double(sequenceGroup)),
                            ])]),
                        ])]),
                    ]),
                ])])]),
            ]))
        }
        let original = try scene(first: "CARD.BASH", second: "CARD.STRIKE", display: [0, 1, 0, 1], sequenceGroup: 1)
        let renumbered = try scene(first: "CARD.STRIKE", second: "CARD.BASH", display: [1, 0, 1, 0], sequenceGroup: 0)
        for index in 0 ..< 2 {
            let before = try #require(original.entity(at: EntityAddress(collection: "deck", index: index)))
            let after = try #require(renumbered.entity(at: EntityAddress(collection: "deck", index: 1 - index)))
            #expect(original.feature(before).components.map(\.record) == renumbered.feature(after).components.map(\.record))
        }
        let bash = try #require(original.entity(at: EntityAddress(collection: "deck", index: 0)))
        let strike = try #require(original.entity(at: EntityAddress(collection: "deck", index: 1)))
        #expect(bash.record.fields["display_positions"] == .array([.number(0), .number(2)]))
        #expect(strike.record.fields["sequence_positions"] == .array([.number(3)]))
    }

    @Test func cardUseAndSelectionHighlightsResolveToTheOriginalPublicCard() throws {
        let observation = try Self.decode("""
            {"player":{"combat":{"state":"known","value":{"hand":{"state":"known","value":[
              {"key":"opaque-hand","zone":"hand","description":{"definition":{"state":"known","value":"CARD.SLY"}}}
            ]}}}},"scene":{"type":"card_select","selection":{
              "candidates":[{"kind":"reference","key":"opaque-hand"}],
              "sly_gold_candidates":{"state":"known","value":["opaque-hand"]}
            }}}
            """)
        let scene = try SceneRecords(observation: observation)
        let original = try scene.entity(referencedBy: "opaque-hand")
        let membership = try #require(scene.entity(at: EntityAddress(collection: "selection.cards", index: 0)))
        let selection = try #require(scene.entity(at: EntityAddress(collection: "selection", index: 0)))
        let association = try #require(membership.record.fields["card_reference"])
        #expect(association["collection"] == .string("hand"))
        #expect(association["index"] == .number(0))
        #expect(membership.record.fields["description"] == original.record.fields["description"])
        #expect(selection.record.fields["sly_gold_candidates"]?["value"] == .array([association]))
        #expect(try !canonicalJSON(Self.features(scene)).contains("opaque-hand"))
    }

    @Test func unresolvedAndWrongKindReferencesFailBeforeFeatureExtraction() throws {
        #expect(throws: ModelInputError.unresolvedReference("opaque-missing-enemy-2")) {
            try Self.combat(prefix: "opaque-missing", target: 2)
        }
        let observation = try Self.decode("""
            {"player":{},"scene":{"type":"shop","entries":{"state":"known","value":[
              {"key":"offer","kind":"exit","card_argument":{"candidates":["offer"]}}
            ]}}}
            """)
        #expect(throws: ModelInputError.unresolvedReference("offer")) { try SceneRecords(observation: observation) }
    }

    private static func features(_ scene: SceneRecords) -> JSONValue {
        .array(scene.entities.map { entity in
            .array(scene.feature(entity).components.map { component in
                .object([
                    "kind": .string(component.record.kind), "fields": .object(component.record.fields),
                    "role": component.role.map(JSONValue.string) ?? .null,
                ])
            })
        })
    }

    private static func combat(prefix: String, target index: Int, effectIndex: Int = 0) throws -> SceneRecords {
        let target = "\(prefix)-enemy-\(index)"
        let structuredTips = """
            [{"kind":"relic","definition":{"state":"known","value":"RELIC.SAMPLE"},"content":
              {"kind":"inline","value":{"title":{"state":"known","value":[
                {"kind":"text","text":"Visible inspection body","emphasis":"plain"}
              ]}}}}]
            """
        return try SceneRecords(observation: Self.decode("""
            {"player":{"combat":{"state":"known","value":{"hand":{"state":"known","value":[
              {"key":"\(prefix)-hand","zone":"hand","description":{
                "definition":{"state":"known","value":"CARD.STRIKE"},
                "target_highlights":{"state":"known","value":[{"kind":"creature","key":"\(target)"}]},
                "previews":{"state":"known","value":[{"kind":"normal","scope":"targeted_preview",
                  "target":{"kind":"creature","key":"\(target)"},
                  "attack_summary":{"state":"known","value":{"per_hit":{"state":"known","value":8}}}}]}
              }}
            ]}}}},"scene":{"type":"combat","battle":{"state":"known","value":{"enemies":{"state":"known","value":[
              {"key":"\(prefix)-enemy-0","definition":{"state":"known","value":"MONSTER.SAMPLE"}},
              {"key":"\(prefix)-enemy-1","definition":{"state":"known","value":"MONSTER.SAMPLE"}}
            ]}}}},"inspections":{"state":"known","value":[
              {"kind":"tooltip","subject":{"kind":"object","key":"\(target)"},"tips":\(structuredTips)},
              {"kind":"tooltip","subject":{"kind":"intent","enemy":"\(target)","index":0},"tips":\(structuredTips)},
              {"kind":"tooltip","subject":{"kind":"power","owner":{"kind":"creature","key":"\(target)"},"index":\(effectIndex)},"tips":\(structuredTips)},
              {"kind":"tooltip","subject":{"kind":"orb","index":2},"tips":\(structuredTips)},
              {"kind":"detail","subject":{"kind":"object","key":"display-only-subject"},"content":
                {"kind":"inline","value":{"title":{"state":"known","value":[
                  {"kind":"text","text":"Visible inspection body","emphasis":"plain"}
                ]}}}}
            ]}}
            """))
    }

    private static func shop(prefix: String) throws -> SceneRecords {
        try SceneRecords(observation: Self.decode("""
            {"player":{"deck":{"state":"known","value":{"kind":"inline","value":{
              "groups":[{"count":2,"description":{"definition":{"state":"known","value":"CARD.BASH"}},
                "views":{"state":"known","value":[{"variant":"upgrade","certainty":"exact_preview"}]}}],
              "display_order":{"state":"known","value":[0,0]},"sequence":{"state":"unknown"}
            }}}},"scene":{"type":"shop","map":{"state":"known","value":{
              "layout":{"kind":"inline","value":{"act":1,"nodes":[{"position":{"row":0,"col":2}}]}},
              "visited":{"state":"known","value":[{"row":0,"col":2}]},"current":{"state":"known","value":null}
            }},"entries":{"state":"known","value":[
              {"kind":"removal_service","key":"\(prefix)-removal","card_argument":{
                "candidates":["\(prefix)-second","\(prefix)-first"],"minimum":1,"maximum":1,"order":"unordered",
                "previews":{"state":"known","value":[{"card":"\(prefix)-first","description":{"upgrade":1}}]}
              }},
              {"kind":"card","key":"\(prefix)-entry","card":{"kind":"inline","card":{
                "key":"\(prefix)-offer","zone":"offer","description":{"definition":{"state":"known","value":"CARD.STRIKE"}}
              }}}
            ]},"slots":{"cards":{"state":"known","value":[{"ordinal":0,"stocked":true,"entry":"\(prefix)-entry"}]}}},
            "card_refs":[
              {"key":"\(prefix)-first","zone":"deck","group":0,"sequence_position":{"state":"unknown"}},
              {"key":"\(prefix)-second","zone":"deck","group":0,"sequence_position":{"state":"unknown"}}
            ],"inspections":{"state":"known","value":[
              {"kind":"tooltip","subject":{"kind":"object","key":"\(prefix)-offer"},"tips":[
                {"kind":"card","card":{"definition":{"state":"known","value":"CARD.STRIKE"}}}
              ]}
            ]}}
            """))
    }

    private static func decode(_ object: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(object.utf8))
    }
}
