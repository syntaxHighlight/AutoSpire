import AutoSpireBridge
import AutoSpireCore
import Foundation
import Testing

@Suite struct ObservationTests {
    @Test func combatPreservesVisibilityAndZeroAndHidesDrawOrder() throws {
        let frame = try Self.frame("combat_play", rawFields: """
            "energy":3,"max_energy":3,"round":1,"draw_pile_count":2
            """, extendedFields: """
            "player_turn":1,"stars":null,"combat_pile_inspection":"available","visible_queue":[],
            "enemies":[
              {"ref":"hidden","index":0,"kind":"MONSTER.HIDDEN","hp_visibility":"hidden","hp":null,"max_hp":null,
               "block":0,"slot":null,"intents":[{"type":"Attack","damage":4}]},
              {"ref":"shown","index":1,"kind":"MONSTER.SHOWN","hp_visibility":"numbers","hp":4,"max_hp":9,
               "block":1,"intents":[{"type":"Attack","damage":3,"hits":2,"total_damage":6}]}
            ],
            "effects":[{"owner":"shown","kind":"POWER.POISON_POWER","stack_type":"Counter","amount":0},
                       {"owner":"player","kind":"POWER.SAMPLE","stack_type":"Single","amount":5}],
            "pets":[{"ref":"dead","kind":"MONSTER.OSTY","alive":false,"hp_visibility":"dead","hp":null,"max_hp":null}],
            "cards":[{"ref":"alpha","zone":"draw","kind":"CARD.BASH","rarity":"Basic","cost_kind":"x","cost":12},
                     {"ref":"beta","zone":"draw","kind":"CARD.BASH","rarity":"Basic","cost_kind":"x","cost":30}],
            "legal_actions":[{"command":{"cmd":"action","action":"end_turn","args":{}},"parameters":[]}]
            """)
        let observation = try Self.project(frame)
        let player = observation["player"]
        let combat = player?["combat"]?["value"]
        let enemies = observation["scene"]?["battle"]?["value"]?["enemies"]?["value"]?.arrayValue ?? []
        #expect(player?["block"] == Self.known(.number(0)))
        #expect(combat?["stars"] == Self.state("not_applicable"))
        #expect(combat?["orb_slots"] == Self.state("not_provided"))
        #expect(combat?["pile_counts"]?["draw"] == Self.known(.number(2)))
        #expect(combat?["pile_counts"]?["discard"] == Self.known(.number(0)))
        let draw = combat?["draw"]?["value"]
        #expect(draw?["sequence"] == Self.state("unknown"))
        #expect(draw?["display_order"] == Self.known(.array([.number(0), .number(0)])))
        #expect(draw?["groups"]?.arrayValue?.first?["count"] == .number(2))
        #expect(draw?["groups"]?.arrayValue?.first?["description"]?["cost"]?["amount"] == Self.state("unknown"))
        #expect(observation["card_refs"] == .array([]))
        let serialized = try canonicalJSON(observation)
        #expect(!serialized.contains("alpha") && !serialized.contains("beta"))
        #expect(enemies.first?["hp"] == Self.state("unknown"))
        #expect(enemies.first?["slot"] == Self.known(.null))
        #expect(enemies.first?["intents"]?["value"]?.arrayValue?.first?["hits"] == Self.known(.number(1)))
        #expect(enemies.last?["hp"] == Self.known(.number(4)))
        #expect(enemies.last?["intents"]?["value"]?.arrayValue?.first?["hits"] == Self.known(.number(2)))
        #expect(enemies.last?["powers"]?["value"]?.arrayValue?.first?["amount"] == Self.known(.number(0)))
        #expect(combat?["pets"]?["value"]?.arrayValue?.first?["hp"] == Self.state("not_applicable"))
        let invalid = try Self.withExtension(frame, "enemies", .array([
            .object(["ref": .string("hidden"), "index": .number(0), "hp_visibility": .string("hidden"), "hp": .number(99)]),
        ]))
        #expect(throws: ObservationProjectionError.self) { try Self.project(invalid) }
    }

    @Test func mapUsesVisibleCoordinateGraphAndKeepsTheStartNull() throws {
        let frame = try Self.frame("map_select", extendedFields: """
            "map":[
              {"ref":"start","row":0,"col":1,"kind":"Ancient","ancient_icon_id":"EVENT.NEOW",
               "visited":false,"current":false,"quest_marker_visible":false,"children":["node"]},
              {"ref":"node","row":1,"col":2,"kind":"Unknown","visited":false,"current":false,
               "quest_marker_visible":true,"children":[],"private_seed":87654}
            ],
            "legal_actions":[{"command":{"cmd":"action","action":"select_map_node","args":{"row":0,"col":1}},
                              "parameters":[{"role":"map_node","ref":"start"}]}]
            """)
        let observation = try Self.project(frame)
        let map = observation["scene"]?["map"]?["value"]
        let nodes = map?["layout"]?["value"]?["nodes"]?.arrayValue ?? []
        let target: JSONValue = .object(["row": .number(1), "col": .number(2)])
        #expect(map?["current"] == Self.known(.null))
        #expect(map?["quest_markers"] == Self.known(.array([target])))
        #expect(nodes.first?["children"] == .array([target]))
        #expect(nodes.first?["ancient_icon_id"] == Self.known(.string("EVENT.NEOW")))
        #expect(nodes.last?["encounter"] == Self.state("not_applicable"))
        #expect(try !canonicalJSON(observation).contains("87654"))
    }

    @Test func mapQueryAddsBossInspectionWithoutChangingThePublishedLayout() throws {
        let frame = try Self.frame("map_select", rawFields: """
            "context":{"act":3,"floor":1,"room_type":"Map","boss":{"id":"FIRST","name":"First Boss"}}
            """, extendedFields: """
            "map":[
              {"ref":"start","row":0,"col":3,"kind":"Ancient","visited":false,"current":false,"children":["first"]},
              {"ref":"first","row":16,"col":3,"kind":"Boss","visited":false,"current":false,
               "children":[],"encounter_id":"ENCOUNTER.FIRST"},
              {"ref":"second","row":17,"col":3,"kind":"Boss","visited":false,"current":false,
               "children":[],"encounter_id":"ENCOUNTER.SECOND"}
            ],
            "legal_actions":[{"command":{"cmd":"action","action":"select_map_node","args":{"row":0,"col":3}},
                              "parameters":[{"role":"map_node","ref":"start"}]}]
            """)
        let query = try JSONDecoder().decode(JSONValue.self, from: Data("""
            {"type":"map","context":{"act":3,"floor":1,"room_type":"Map"},"current_coord":null,
             "rows":[[{"row":0,"col":3,"type":"Ancient","visited":false,"current":false,"children":[{"row":16,"col":3}]}]],
             "boss":{"row":16,"col":3,"type":"Boss","id":"FIRST","name":"First Boss"},
             "second_boss":{"row":17,"col":3,"type":"Boss","id":"SECOND","name":"Second Boss"}}
            """.utf8))
        let before = try Self.project(frame)
        let after = try Self.project(frame, mapQuery: query)
        let oldDetails = before["inspections"]?["value"]?.arrayValue ?? []
        let newDetails = after["inspections"]?["value"]?.arrayValue ?? []
        #expect(before["scene"] == after["scene"])
        #expect(newDetails.count == oldDetails.count + 1)
        #expect(newDetails.last?["subject"]?["position"] == .object(["row": .number(17), "col": .number(3)]))
        #expect(newDetails.last?["content"]?["value"]?["title"]?["value"]?.arrayValue?.first?["text"] == .string("Second Boss"))
        var changed = try #require(query.objectValue)
        changed["context"] = .object(["act": .number(1)])
        #expect(throws: ObservationProjectionError.self) { try Self.project(frame, mapQuery: .object(changed)) }
    }

    @Test func shopUsesOfferRefsAndDoesNotPublishSoldDisplays() throws {
        let frame = try Self.frame("shop", rawFields: """
            "potions":[{"index":0,"is_stocked":false,"name":"PRIVATE_SOLD"},
                       {"index":1,"is_stocked":true,"cost":50},{"index":4,"is_stocked":true,"cost":20}],
            "relics":[]
            """, extendedFields: """
            "choices":[
              {"ref":"dear","kind":"POTION.FIRE_POTION","definition_id":"POTION.FIRE_POTION","offer_kind":"potion",
               "index":1,"price":50,"enabled":false,"action":"buy_potion","argument":"potion_index"},
              {"ref":"cheap","kind":"POTION.FIRE_POTION","definition_id":"POTION.FIRE_POTION","offer_kind":"potion",
               "index":4,"price":20,"enabled":true,"action":"buy_potion","argument":"potion_index"}
            ],
            "legal_actions":[{"command":{"cmd":"action","action":"buy_potion","args":{"potion_index":4}},
                              "parameters":[{"role":"shop_entry","ref":"cheap"}]}]
            """)
        let observation = try Self.project(frame)
        let entries = observation["scene"]?["entries"]?["value"]?.arrayValue ?? []
        let slots = observation["scene"]?["slots"]?["potions"]?["value"]?.arrayValue ?? []
        #expect(entries.first?["enabled"] == Self.known(.bool(false)))
        #expect(entries.last?["price"] == Self.known(.number(20)))
        #expect(slots.first?["stocked"] == .bool(false))
        #expect(slots.first?["entry"] == nil && slots.last?["entry"] == .string("cheap"))
        #expect(observation["scene"]?["slots"]?["relics"] == Self.known(.array([])))
        #expect(observation["scene"]?["slots"]?["cards"] == Self.state("not_provided"))
        #expect(try !canonicalJSON(observation).contains("PRIVATE_SOLD"))
    }

    @Test func selectionBindsGroupedCardReferencesToTheirPublishedCards() throws {
        let frame = try Self.frame("card_select", extendedFields: """
            "cards":[{"ref":"first","zone":"deck","kind":"CARD.BASH","rarity":"Basic","upgrade":0},
                     {"ref":"second","zone":"deck","kind":"CARD.BASH","rarity":"Basic","upgrade":0}],
            "prompt":{"kind":"card_select","min_select":1,"max_select":1,"allow_repeated":false,
                      "selection_ui":"grid","selection_order_schema":"autospire-selection-order-v3",
                      "selection_order":"unordered","parameter_role":"selected","cancelable":false,
                      "candidates":[{"ref":"second","index":0},{"ref":"first","index":1}]}
            """)
        let observation = try Self.project(frame)
        let candidates = observation["scene"]?["selection"]?["candidates"]?.arrayValue ?? []
        let refs = observation["card_refs"]?.arrayValue ?? []
        let deck = observation["player"]?["deck"]?["value"]?["value"]
        #expect(candidates.map { $0["key"] } == [.string("second"), .string("first")])
        #expect(refs.map { $0["key"] } == [.string("second"), .string("first")])
        #expect(refs.map { $0["group"] } == [.number(0), .number(0)])
        #expect(deck?["groups"]?.arrayValue?.first?["count"] == .number(2))
    }

    @Test func policyGroupsCardsByStructuredFactsAndPreservesCandidateRoutes() async throws {
        let frame = try Self.frame("card_select", rawFields: """
            "player":{"hp":70,"max_hp":80,"deck":[
               {"id":"CARD.BASH","name":"First display title","description":"Rendered first card"},
               {"id":"CARD.BASH","name":"Second display title","description":"Rendered second card"}
            ]}
            """, extendedFields: """
            "cards":[{"ref":"first","zone":"deck","kind":"CARD.BASH","rarity":"Basic","upgrade":0},
                     {"ref":"second","zone":"deck","kind":"CARD.BASH","rarity":"Basic","upgrade":0}],
            "prompt":{"kind":"card_select","min_select":1,"max_select":1,"allow_repeated":false,
                      "selection_ui":"grid","selection_order_schema":"autospire-selection-order-v3",
                      "selection_order":"unordered","parameter_role":"selected","cancelable":false,
                      "candidates":[{"ref":"second","index":0},{"ref":"first","index":1}]}
            """)
        let human = try Self.project(frame)
        #expect(human["player"]?["deck"]?["value"]?["value"]?["groups"]?.arrayValue?.count == 2)
        #expect(try canonicalJSON(human).contains("First display title"))

        let session = try GameSession(initialFrame: frame, runID: "model",
            catalogID: String(repeating: "1", count: 64), publicationID: String(repeating: "2", count: 64),
            send: { _ in .null })
        let input = try #require(await session.policyInput())
        let observation = input.decision.observation
        let deck = observation["player"]?["deck"]?["value"]?["value"]
        let refs = try #require(observation["card_refs"]?.arrayValue)
        #expect(deck?["groups"]?.arrayValue?.count == 1)
        #expect(deck?["groups"]?[0]?["count"] == .number(2))
        #expect(deck?["groups"]?[0]?["description"]?["definition"] == Self.known(.string("CARD.BASH")))
        #expect(deck?["display_order"] == Self.known(.array([.number(0), .number(0)])))
        #expect(refs.map { $0["key"] } == [.string("second"), .string("first")])
        #expect(refs.map { $0["group"] } == [.number(0), .number(0)])
        #expect(refs.map { $0["display_position"] } == [Self.known(.number(1)), Self.known(.number(0))])
        #expect(input.decision.actions?.root(for: .choose(selected: ["first"], cards: nil)) != nil)
        #expect(input.decision.actions?.root(for: .choose(selected: ["second"], cards: nil)) != nil)
        #expect(try !canonicalJSON(observation).contains("display title"))
    }

    @Test func policyKeepsStructuredInspectionTipsAndEventFacts() throws {
        let source = try JSONDecoder().decode(JSONValue.self, from: Data("""
            {
              "scene":{"type":"event","event":{"state":"known","value":"EVENT.SAMPLE"},
              "options":{"state":"known","value":[{"key":"option","enabled":{"state":"known","value":true},
                "price":{"state":"known","value":23},"option_identity":{"state":"known","value":"SAMPLE.CHOOSE"}}]}},
              "inspections":{"state":"known","value":[
                {"kind":"detail","subject":{"kind":"scene"},"content":{"kind":"inline","value":{"title":"Open detail"}}},
                {"kind":"tooltip","subject":{"kind":"object","key":"option"},"source":"event_option_focus","complete":true,
                 "tips":[{"kind":"text","content":{"kind":"inline","value":{"description":"POTION.TEXT_ONLY"}}},
                         {"kind":"card","card":{"definition":{"state":"known","value":"CARD.BASH"},
                          "face":{"state":"known","value":"Open face"},"parameters":{
                            "canonical":{"state":"known","value":[{"value_kind":"audit_text","value":{"state":"known","value":"Open canonical"}}]},
                            "instance_base":{"state":"known","value":[]},"instance":{"state":"known","value":[
                              {"value_kind":"audit_text","value":{"state":"known","value":"Open audit"}},
                              {"value_kind":"number","value":{"state":"known","value":{"kind":"integer","value":7}}}
                          ]}}}}]},
                {"kind":"tooltip","subject":{"kind":"scene"},"tips":[{"kind":"text","content":"Open tooltip"}]},
                {"kind":"detail","subject":{"kind":"object","key":"relic"},"content":"Open relic",
                 "shop_relic":{"visibility":"visible","rarity":"Rare"}}
              ]}
            }
            """.utf8))
        let decision = DecisionSnapshot(ref: .init(runID: "run", revision: 0),
            nativeRevision: "native", catalogID: "catalog", publicationID: "publication",
            observation: source, actions: nil)
        let model = decision.observation
        let history = try PolicyHistoryEntry(before: decision.ref, observation: source, action: .endTurn,
            actionSpace: ActionSpace(roots: [.finite(.endTurn)]), after: .init(runID: "run", revision: 1),
            nextObservation: source)
        #expect(history.observation == model)
        #expect(history.nextObservation == model)
        let option = model["scene"]?["options"]?["value"]?[0]
        #expect(option?["price"] == Self.known(.number(23)))
        #expect(option?["option_identity"] == Self.known(.string("SAMPLE.CHOOSE")))
        #expect(option?["enabled"] == Self.known(.bool(true)))
        let inspections = try #require(model["inspections"]?["value"]?.arrayValue)
        #expect(inspections.map { $0["kind"] } == [.string("tooltip"), .string("detail")])
        #expect(inspections[0]["source"] == .string("event_option_focus"))
        #expect(inspections[0]["tips"]?.arrayValue?.count == 1)
        let card = inspections[0]["tips"]?[0]?["card"]
        #expect(card?["definition"] == Self.known(.string("CARD.BASH")))
        #expect(card?["parameters"]?["canonical"] == Self.state("not_provided"))
        #expect(card?["parameters"]?["instance_base"] == Self.known(.array([])))
        #expect(card?["parameters"]?["instance"]?["value"]?.arrayValue?.count == 1)
        #expect(card?["parameters"]?["instance"]?["value"]?[0]?["value"]?["value"]?["value"] == .number(7))
        #expect(inspections[1]["shop_relic"]?["rarity"] == .string("Rare"))
        let serialized = try canonicalJSON(model)
        #expect(!serialized.contains("Open ") && !serialized.contains("POTION.TEXT_ONLY"))
    }

    @Test func nativeUpgradePreviewAllowsNullKeywordDeltas() throws {
        let frame = try Self.frame("game_over", rawFields: #""victory":true"#, extendedFields: """
            "cards":[{"ref":"starter","zone":"deck","kind":"CARD.BASH","rarity":"Basic","upgrade":0,"keywords":[],
              "after_upgrade":{"cost":2,"cost_kind":"fixed","star_cost":null,"star_cost_kind":"not_applicable",
                "stats":{"damage":10},"stats_encoding":"decimal_number_with_overrides_v1","keywords":[],
                "added_keywords":null,"removed_keywords":null}}]
            """)
        let observation = try Self.project(frame)
        let view = observation["player"]?["deck"]?["value"]?["value"]?["groups"]?[0]?["views"]?["value"]?[0]
        #expect(view?["certainty"] == .string("exact_preview"))
        #expect(view?["card"]?["keywords"] == Self.known(.array([])))
        #expect(view?["card"]?["upgrade"] == Self.known(.number(1)))
    }

    @Test(arguments: [false, true])
    func nativeUpgradePreviewAllowsNullStats(_ explicitNullOverrides: Bool) throws {
        let overrides = explicitNullOverrides ? #""exact_stats":null,"# : ""
        let frame = try Self.frame("game_over", rawFields: #""victory":true"#, extendedFields: """
            "cards":[{"ref":"starter","zone":"deck","kind":"CARD.BASH","rarity":"Basic","upgrade":0,"keywords":[],
              "after_upgrade":{"cost":2,"cost_kind":"fixed","star_cost":null,"star_cost_kind":"not_applicable",
                "stats":null,\(overrides)"stats_encoding":"decimal_number_with_overrides_v1","keywords":[]}}]
            """)
        let observation = try Self.project(frame)
        let view = observation["player"]?["deck"]?["value"]?["value"]?["groups"]?[0]?["views"]?["value"]?[0]
        #expect(view?["certainty"] == .string("exact_preview"))
        #expect(view?["card"]?["upgrade"] == Self.known(.number(1)))
        #expect(view?["card"]?["parameters"]?["instance_base"] == Self.state("not_provided"))
    }

    @Test func terminalProjectionRequiresARealOutcome() throws {
        let frame = try Self.frame("game_over", rawFields: #""victory":true"#)
        #expect(try Self.project(frame)["scene"]?["result"] == .string("victory"))
        let unknown = try Self.frame("game_over")
        #expect(throws: ObservationProjectionError.self) { try Self.project(unknown) }
    }

    private static func project(_ frame: JSONValue, mapQuery: JSONValue? = nil) throws -> JSONValue {
        let publication = try Publication(frame: frame)
        return try ObservationProjector.project(publication, binding: BoundActions.bind(publication), mapQuery: mapQuery)
    }

    private static func state(_ name: String) -> JSONValue {
        .object(["state": .string(name)])
    }

    private static func known(_ value: JSONValue) -> JSONValue {
        .object(["state": .string("known"), "value": value])
    }

    private static func frame(
        _ phase: String, rawFields: String = "", extendedFields: String = ""
    ) throws -> JSONValue {
        let raw = try JSONDecoder().decode(JSONValue.self, from: Data("{\(rawFields)}".utf8))
        let extended = try JSONDecoder().decode(JSONValue.self, from: Data("{\(extendedFields)}".utf8))
        var frame: [String: JSONValue] = [
            "type": .string("decision"), "decision": .string(phase),
            "player": .object(["hp": .number(70), "max_hp": .number(80), "block": .number(0), "gold": .number(0),
                               "max_potion_count": .number(3), "deck": .array([])]),
            "context": .object(["act": .number(1), "floor": .number(0), "ascension": .number(0), "room_type": .string("Map")]),
        ]
        frame.merge(raw.objectValue ?? [:]) { _, current in current }
        var publication: [String: JSONValue] = [
            "schema": .string("autospire-observation-v5"), "action_ir_schema": .string("autospire-action-ir-v2"),
            "revision": .string("observation-fixture"), "character": .string("CHARACTER.IRONCLAD"),
            "cards": .array([]), "enemies": .null, "effects": .array([]), "relics": .array([]),
            "potions": .array([]), "map": .array([]), "legal_actions": .array([]),
        ]
        publication.merge(extended.objectValue ?? [:]) { _, current in current }
        frame["autospire"] = .object(publication)
        return .object(frame)
    }

    private static func withExtension(_ frame: JSONValue, _ name: String, _ value: JSONValue) throws -> JSONValue {
        var outer = try #require(frame.objectValue)
        var wire = try #require(frame["autospire"]?.objectValue)
        wire[name] = value
        outer["autospire"] = .object(wire)
        return .object(outer)
    }
}
