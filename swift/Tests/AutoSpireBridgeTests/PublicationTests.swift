import AutoSpireBridge
import AutoSpireCore
import Foundation
import Testing

@Suite struct PublicationTests {
    @Test func testV5DecisionChecksMetadataOwnershipAndRecoveredScope() throws {
        let issue = "rolling_boulder_multi_target_batch_v1"
        let frame = decision("r0", "combat_play", extensionFields: [
            "collection_issues": .array([.string(issue)]),
            "card_ref_scope": .string("combat_decision_v1"),
            "enemies": .array([]),
            "inventory_values_source": .string("native_inventory_tooltip_v1"),
            "relics": .array([]), "potions": .array([]),
            "power_values_source": .string("native_power_tooltip_v2"), "effects": .array([])
        ])
        let published = try Publication(frame: frame)
        #expect(published.revision == "r0")
        #expect(published.cardRefScope == "combat_decision_v1")
        #expect(published.inventoryValuesSource == "native_inventory_tooltip_v1")
        #expect(published.powerValuesSource == "native_power_tooltip_v2")
        #expect(published.collectionIssues == [issue])

        let recovered = try Publication(frame: changing(frame, ["recovered_from": .string("unknown")]))
        #expect(recovered.cardRefScope == nil)
        #expect(recovered.inventoryValuesSource == nil)
        #expect(recovered.powerValuesSource == nil)
        #expect(recovered.collectionIssues == [])
        #expect(!published.isDirectSuccessor(recovered))
        for key in ["card_ref_scope", "inventory_values_source", "power_values_source", "collection_issues"] {
            #expect(throws: (any Error).self) { try Publication(frame: changing(frame, [key: .null])) }
        }
        #expect(throws: (any Error).self) { try Publication(frame: .object(["type": .string("decision")])) }
        #expect(throws: (any Error).self) { try Publication(frame: decision("r1", "combat_play", extensionFields: [
            "execution_progress": .number(0)
        ])) }
    }

    @Test func testAdvanceBindsForcedChainBudgetAndInterruptedPrefix() throws {
        let issue = "rolling_boulder_multi_target_batch_v1"
        let rewards = decision("r0", "reward_screen")
        let map = decision("r1", "map_select", extensionFields: ["collection_issues": .array([.string(issue)])])
        let combat = decision("r2", "combat_play")
        let start = try Publication(frame: rewards)
        let first = step(leaveRewards, map)
        let second = step(followMap, combat)
        let request = command("advance", ["revision": .string("r0"), "max_steps": .number(2), "version": .number(1)])
        let chain = try AdvanceReceipt(start: start, frame: receipt("r0", [first, second]), request: request)
        #expect(chain.transitions.first?.before == start)
        #expect(chain.transitions.first?.after.revision == "r1")
        #expect(chain.transitions.last?.after.revision == "r2")
        #expect(chain.transitions.map(\.command) == [leaveRewards, followMap])
        #expect(chain.final.collectionIssues == [issue])
        #expect(chain.transitions.last?.evidence.collectionIssues == [issue])
        #expect(chain.transitions.last?.evidence.disclosureCoverage == .notProvided)

        let budget = receipt("r0", [first], stop: "budget")
        #expect(throws: (any Error).self) { try AdvanceReceipt(start: start, frame: budget, request: request) }
        let exact = command("advance", ["revision": .string("r0"), "max_steps": .number(1)])
        #expect(try AdvanceReceipt(start: start, frame: budget, request: exact).stop == .budget)
        let interrupted = changing(receipt("r0", [first], stop: "interrupted"), ["failure": .object([
            "type": .string("error"), "error_kind": .string("fault"), "message": .string("native failed")
        ])])
        let prefix = try AdvanceReceipt(start: start, frame: interrupted)
        #expect(prefix.transitions.count == 1)
        #expect(prefix.stop == .interrupted)
        #expect(prefix.failure != nil)
        let zero = try AdvanceReceipt(start: chain.final, frame: receipt("r2", []))
        #expect(zero.final == chain.final)
        #expect(zero.transitions.count == 0)
    }

    @Test func testAdvanceRejectsUntrustedStepAndProgressOwnership() throws {
        let rewards = decision("r0", "reward_screen")
        let map = decision("r1", "map_select")
        let start = try Publication(frame: rewards)
        let combat = decision("r2", "combat_play")
        for invalid in [
            receipt("r0", [step(followMap, map)]),
            receipt("r0", [step(leaveRewards, changing(map, ["recovered_from": .string("fault")]))]),
            receipt("r0", [step(leaveRewards, changing(map, ["execution_progress": .number(0)]))]),
            receipt("r0", [step(leaveRewards, map, completed: false), step(followMap, combat)]),
            receipt("r0", [step(leaveRewards, map), step(followMap, rewards)])
        ] {
            #expect(throws: (any Error).self) { try AdvanceReceipt(start: start, frame: invalid) }
        }
        let unresolved = decision("other", "reward_screen", extensionFields: ["extra": .object(["revision": .string("x")])])
        let same = decision("same", "reward_screen", extensionFields: ["extra": .object(["revision": .string("x")])])
        let changed = decision("changed", "reward_screen", extensionFields: ["extra": .object(["revision": .string("y")])])
        let sameStart = try Publication(frame: unresolved)
        #expect(try AdvanceReceipt(start: sameStart, frame: receipt("other", [step(leaveRewards, same)], stop: "no_progress")).stop == .noProgress)
        #expect(throws: (any Error).self) { try AdvanceReceipt(
            start: sameStart, frame: receipt("other", [step(leaveRewards, changed)], stop: "no_progress")
        ) }
    }

    @Test func testNativeProgressPreservesUnknownMeasuredZeroAndAttributedFloors() throws {
        let before = try Publication(frame: decision("r0", "map_select"))
        let after = try Publication(frame: decision("r1", "combat_play"))
        #expect(try ExecutionEvidence(before: before, command: followMap, after: after).progress == .unknown)
        let zero = try ExecutionEvidence(before: before, command: followMap, after: after,
                                         owner: .object(["execution_progress": .number(0)]))
        #expect(zero.progress == .known(.init(floorsByAct: [0, 0, 0], bossesByAct: [0, 0, 0])))
        let floor = NativeMilestones(floorsByAct: [1, 0, 0], bossesByAct: [0, 0, 0])
        let owner: JSONValue = .object(["execution_progress": floor.value])
        #expect(try ExecutionEvidence(before: before, command: followMap, after: after, owner: owner).progress == .known(floor))
        #expect(throws: (any Error).self) { try ExecutionEvidence(before: before, command: leaveRewards, after: after, owner: owner) }
        #expect(throws: (any Error).self) { try ExecutionEvidence(
            before: before, command: followMap, after: after,
            owner: .object(["execution_progress": NativeMilestones(floorsByAct: [0, 1, 0], bossesByAct: [0, 0, 0]).value])
        ) }
    }

    @Test func testEventCompletionRequiresExactOptionAndSuccessorAndPreservesMarkup() throws {
        let event = "EVENT.SLIPPERY_BRIDGE"
        let page = "SLIPPERY_BRIDGE.pages.INITIAL.description"
        let option = "SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME"
        let action = actionCommand("choose_option", ["option_index": .number(7)])
        let frame = decision("before", "event_choice", frameFields: ["context": context(room: "Event")], extensionFields: [
            "character": .string("CHARACTER.IRONCLAD"),
            "event_page": .object(["event_id": .string(event), "page_key": .string(page),
                                   "language": .string("en"), "title": .string("Slippery Bridge")]),
            "choices": .array([.object([
                "event_id": .string(event), "page_key": .string(page), "kind": .string(option),
                "option_key": .string(option), "ref": .string("choice:bridge"), "index": .number(7),
                "action": .string("choose_option"), "argument": .string("option_index"), "enabled": .bool(true)
            ])]),
            "legal_actions": .array([route(action, role: "choice", reference: "choice:bridge")])
        ])
        let before = try Publication(frame: frame)
        let batch: JSONValue = .object([
            "scope": .string("event_completion_page_v2"), "before_revision": .string("before"),
            "after_revision": .string("after"), "source": .object([
                "event_id": .string(event), "page_key": .string(page), "option_key": .string(option),
                "option_ref": .string("choice:bridge"), "option_index": .number(7)
            ]),
            "pages": .array([.object([
                "event_id": .string(event), "page_key": .string("SLIPPERY_BRIDGE.pages.OVERCOME.description"),
                "language": .string("en"), "title": .string("Slippery Bridge"),
                "description": .string("I [red]hate[/red] bridges.")
            ])])
        ])
        let next = decision("after", "map_select",
                            frameFields: ["context": context(room: "Map"), "disclosures": batch],
                            extensionFields: ["character": .string("CHARACTER.IRONCLAD")])
        let after = try Publication(frame: next)
        let evidence = try ExecutionEvidence(before: before, command: action, after: after)
        #expect(evidence.disclosureCoverage == .partial)
        let disclosure = try #require(evidence.disclosures.first)
        #expect(disclosure["kind"]?.stringValue == "notice")
        #expect(disclosure["content"]?["value"]?["description"]?["value"]?[1]?["emphasis"]?.stringValue == "negative")
        #expect(throws: (any Error).self) { try ExecutionEvidence(before: before, command: leaveRewards, after: after) }
        let wrongRevision = try Publication(frame: changingExtension(next, ["revision": .string("other")]))
        #expect(throws: (any Error).self) { try ExecutionEvidence(before: before, command: action, after: wrongRevision) }
    }

    @Test func testStaticCatalogUsesExactDecimalAndVerifiedRuntimeIdentity() throws {
        let gameSHA256 = String(repeating: "a", count: 64)
        let engineSHA256 = String(repeating: "b", count: 64)
        let exact = "1.1234567890123456789012345678"
        let json = """
          {"type":"static_catalog","schema":"autospire-native-static-catalog-v1","game_build":"24724944",
          "runtime_identity":{"headless":{"sha256":"\(engineSHA256)"},"game":{"sha256":"\(gameSHA256)"}},
          "profiles":[{"model_id":"CARD.TEST","kind":"CARD","native":{},"canonical_variables":{"state":"known",
          "value":[{"name":"Exact","native_type":"System.Decimal","base_value":{"state":"known","value":"\(exact)"}}]}}]}
          """
        let raw = Data(json.utf8)
        let response = try JSONDecoder().decode(JSONValue.self, from: raw)
        let catalog = try StaticCatalog(response: response, sourceID: sha256Hex(raw), verifiedGameSHA256: [gameSHA256])
        #expect(catalog.runtimeIdentity.engineSHA256 == engineSHA256)
        #expect(catalog.sourceID == sha256Hex(raw))
        let value = catalog.canonicalCardParameters["CARD.TEST"]?["value"]?[0]?["value"]?["value"]
        #expect(value?["value"]?.stringValue == exact)
        #expect(value?["kind"]?.stringValue == "decimal")
        let relocated = try StaticCatalog(response: response, sourceID: sha256Hex(Data((json + "\n").utf8)),
                                          verifiedGameSHA256: [gameSHA256])
        #expect(catalog.canonicalCardParametersID == relocated.canonicalCardParametersID)
        #expect(catalog.sourceID != relocated.sourceID)
        #expect(throws: (any Error).self) {
            try StaticCatalog(response: response, sourceID: sha256Hex(raw), verifiedGameSHA256: [engineSHA256])
        }
    }

    private let leaveRewards = actionCommand("leave_rewards", [:])
    private let followMap = actionCommand("select_map_node", ["col": .number(2), "row": .number(1)])

    private func decision(
        _ revision: String, _ phase: String, frameFields: [String: JSONValue] = [:],
        extensionFields: [String: JSONValue] = [:]
    ) -> JSONValue {
        let legal: [JSONValue]
        switch phase {
        case "reward_screen": legal = [route(leaveRewards)]
        case "map_select": legal = [route(followMap, role: "map_node", reference: "node")]
        case "combat_play": legal = [route(actionCommand("end_turn", [:]))]
        default: legal = []
        }
        let extensions: [String: JSONValue] = [
            "schema": .string("autospire-observation-v5"), "action_ir_schema": .string("autospire-action-ir-v2"),
            "revision": .string(revision), "legal_actions": .array(legal), "rewards": .array([])
        ]
        let frame: [String: JSONValue] = [
            "type": .string("decision"), "decision": .string(phase), "context": context(room: "Map"),
            "autospire": .object(extensions.merging(extensionFields) { _, override in override })
        ]
        return .object(frame.merging(frameFields) { _, override in override })
    }

    private func context(room: String) -> JSONValue {
        .object(["room_type": .string(room), "floor": .number(1), "act": .number(1), "ascension": .number(0)])
    }

    private func route(_ action: JSONValue, role: String? = nil, reference: String? = nil) -> JSONValue {
        let parameters: [JSONValue]
        if let role, let reference { parameters = [.object(["role": .string(role), "ref": .string(reference)])] }
        else { parameters = [] }
        return .object(["command": action, "parameters": .array(parameters)])
    }

    private func receipt(_ start: String, _ steps: [JSONValue], stop: String = "external") -> JSONValue {
        .object(["type": .string("advance_result"), "version": .number(2), "start_revision": .string(start),
                 "steps": .array(steps), "stop": .string(stop)])
    }

    private func step(_ command: JSONValue, _ after: JSONValue, completed: Bool = true) -> JSONValue {
        .object(["command": command, "after": after, "completed": .bool(completed)])
    }

    private func changing(_ value: JSONValue, _ fields: [String: JSONValue]) -> JSONValue {
        .object((value.objectValue ?? [:]).merging(fields) { _, override in override })
    }

    private func changingExtension(_ frame: JSONValue, _ fields: [String: JSONValue]) -> JSONValue {
        changing(frame, ["autospire": changing(frame["autospire"] ?? .object([:]), fields)])
    }
}

private func command(_ command: String, _ fields: [String: JSONValue]) -> JSONValue {
    .object(fields.merging(["cmd": .string(command)]) { _, override in override })
}

private func actionCommand(_ action: String, _ args: [String: JSONValue]) -> JSONValue {
    command("action", ["action": .string(action), "args": .object(args)])
}
