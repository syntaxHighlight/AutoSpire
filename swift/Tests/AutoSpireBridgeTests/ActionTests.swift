import AutoSpireCore
import Testing
@testable import AutoSpireBridge

@Suite struct ActionTests {
    @Test func combatRoutesPreserveJointChoiceAndNativeIndices() throws {
        let play = nativeCommand("play_card", ["card_index": .number(1), "target_index": .number(3)])
        let usePotion = nativeCommand("use_potion", ["potion_index": .number(5)])
        let discard = nativeCommand("discard_potion", ["potion_index": .number(5)])
        let end = nativeCommand("end_turn")
        let fields: [String: JSONValue] = [
            "cards": .array([record("hand:1", 1, ["zone": .string("hand")])]),
            "enemies": .array([record("enemy:2", 2), record("enemy:3", 3)]),
            "potions": .array([record("potion:5", 5)]),
        ]
        let input = try publication("combat_play", fields, [
            legal(play, reference("source", "hand:1"), reference("target", "enemy:3")),
            legal(usePotion, reference("source", "potion:5")),
            legal(discard, reference("source", "potion:5")),
            legal(end),
        ])
        let actions: [CompleteAction] = [
            .use(source: "hand:1", target: "enemy:3"), .use(source: "potion:5", target: nil),
            .discard(source: "potion:5"), .endTurn,
        ]
        let binding = try BoundActions.bind(input)
        let space = try #require(binding.space)
        #expect(space.roots == actions.map(ActionRoot.finite))
        for (action, command) in zip(actions, [play, usePotion, discard, end]) {
            #expect(binding.route(action, expectedRevision: input.revision) == command)
            #expect(binding.route(action, expectedRevision: "stale") == nil)
            let tokens = try #require(space.tokens(for: action))
            #expect(space.inspect(prefix: tokens) == .complete(action))
        }
        #expect(binding.route(.use(source: "hand:1", target: "enemy:2"), expectedRevision: input.revision) == nil)
        #expect(space.inspect(prefix: [.operation(.use), .object(.source, "hand:1")]) == .branch([.object(.target, "enemy:3")]))
        let bad = try publication("combat_play", fields, [
            legal(nativeCommand("play_card", ["card_index": .number(1), "target_index": .number(2)]),
                  reference("source", "hand:1"), reference("target", "enemy:3")),
        ])
        #expect(throws: ActionContractError.invalid("target reference and index disagree")) {
            try BoundActions.bind(bad)
        }
    }

    @Test func mapAndCrystalCoordinatesRemainJoint() throws {
        let map = JSONValue.array([
            .object(["ref": .string("exposed"), "row": .number(3), "col": .number(6)]),
            .object(["ref": .string("adjacent"), "row": .number(2), "col": .number(1)]),
        ])
        let travel = nativeCommand("select_map_node", ["row": .number(3), "col": .number(6)])
        let mapBinding = try BoundActions.bind(publication("map_select", ["map": map], [
            legal(travel, reference("map_node", "exposed")),
        ]))
        #expect(mapBinding.route(.travel(row: 3, col: 6), expectedRevision: mapBinding.revision) == travel)
        #expect(mapBinding.route(.travel(row: 3, col: 1), expectedRevision: mapBinding.revision) == nil)
        let option = nativeCommand("choose_option", ["option_index": .number(25)])
        let crystal = try BoundActions.bind(publication("event_choice", [
            "choices": .array([record("probe", 25, [
                "action": .string("choose_option"), "argument": .string("option_index"), "enabled": .bool(true),
                "tool": .string("big"), "cell_ref": .string("cell"),
            ])]),
        ], [legal(option, reference("choice", "probe"), value("tool", .string("big")),
                  value("x", .number(1)), value("y", .number(1)))],
        frame: [
            "minigame": .string("crystal_sphere"),
            "crystal_context": .object(["grid_width": .number(11), "grid_height": .number(11)]),
            "crystal_cells": .array([record("cell", 12, ["x": .number(1), "y": .number(1), "hidden": .bool(true)])]),
        ]))
        #expect(crystal.route(.divine(tool: .big, x: 1, y: 1), expectedRevision: crystal.revision) == option)
        #expect(crystal.route(.divine(tool: .small, x: 1, y: 1), expectedRevision: crystal.revision) == nil)
    }

    @Test func pendingSelectionPreservesOrderAndCanonicalizesNativeEmptyAlias() throws {
        let ordered = try BoundActions.bind(pending(
            ["z", "a", "m"], minimum: 0, maximum: 999, ordered: true, cancelable: true
        ))
        let space = try #require(ordered.space)
        let root = ActionRoot.composition(.pendingCards)
        #expect(ordered.scene["selection"]?["maximum"] == .number(3))
        #expect(space.inspect(root: root, prefix: root.prefix) ==
            .branch([.listEnd, .object(.selectedCard, "z"), .object(.selectedCard, "a"), .object(.selectedCard, "m")]))
        let reverse = CompleteAction.choose(selected: ["m", "z"], cards: nil)
        #expect(ordered.route(reverse, expectedRevision: ordered.revision) ==
            nativeCommand("select_cards", ["indices": .string("2,0")]))
        #expect(ordered.route(.choose(selected: [], cards: nil), expectedRevision: ordered.revision) ==
            nativeCommand("select_cards", ["indices": .string("")]))
        #expect(ordered.route(.cancel, expectedRevision: ordered.revision) == nil)
        let unordered = try BoundActions.bind(pending(
            ["z", "a", "m"], minimum: 2, maximum: 2, ordered: false, cancelable: true
        ))
        let unorderedSpace = try #require(unordered.space)
        #expect(unorderedSpace.inspect(root: root, prefix: root.prefix) ==
            .branch([.cancel, .object(.selectedCard, "z"), .object(.selectedCard, "a")]))
        #expect(unordered.route(.cancel, expectedRevision: unordered.revision) ==
            nativeCommand("select_cards", ["indices": .string("")]))
        #expect(unordered.route(reverse, expectedRevision: unordered.revision) == nil)
        #expect(unordered.route(.choose(selected: ["z", "z"], cards: nil), expectedRevision: unordered.revision) == nil)
    }

    @Test func unverifiedDrawGridUsesPublicOrderAndRoutesToNativePositions() throws {
        let binding = try BoundActions.bind(pending(
            ["z", "a", "m"], minimum: 2, maximum: 2, ordered: false, cancelable: false, zone: "draw"
        ))
        #expect(binding.scene["selection"]?["candidate_display_order"] == .string("unverified"))
        #expect(binding.selectionRows.compactMap { $0["ref"]?.stringValue } == ["a", "m", "z"])
        #expect(binding.route(.choose(selected: ["a", "z"], cards: nil), expectedRevision: binding.revision) ==
            nativeCommand("select_cards", ["indices": .string("0,1")]))
    }

    @Test func foldedParentArgumentsBelongToTheirCompositionAndOpeningActionsRemainFinite() throws {
        let options = ["curse", "strike", "bash"]
        let cards = JSONValue.array(options.enumerated().map { record($1, $0, ["zone": .string("deck")]) })
        let native = nativeCommand("choose_option", ["option_index": .number(0)])
        let heal = nativeCommand("choose_option", ["option_index": .number(1)])
        let rows = [legal(native, reference("choice", "cook")), legal(heal, reference("choice", "heal"))]
        let mixed = try BoundActions.bind(publication("rest_site", [
            "choices": .array([
                choice("cook", 0, "COOK", argument: cardArgument(options, opens: false)),
                choice("heal", 1, "HEAL"),
            ]),
            "cards": cards,
        ], rows))
        let space = try #require(mixed.space)
        let cook = ActionRoot.composition(.optionCards(option: "cook"))
        #expect(space.roots == [cook, .finite(.choose(selected: ["heal"], cards: nil))])
        for (selection, indices) in [(["curse", "bash"], "0,2"), (["bash", "curse"], "2,0")] {
            let action = CompleteAction.choose(selected: ["cook"], cards: selection)
            #expect(space.root(for: action) == cook)
            let tokens = try #require(space.tokens(for: action))
            #expect(space.inspect(root: cook, prefix: tokens) == .complete(action))
            #expect(mixed.route(action, expectedRevision: mixed.revision) ==
                nativeCommand("choose_option", ["option_index": .number(0), "indices": .string(indices)]))
        }
        #expect(space.root(for: .choose(selected: ["cook"], cards: nil)) == nil)
        #expect(space.root(for: .choose(selected: ["cook"], cards: ["curse", "curse"])) == nil)
        let rebuilt = try ActionSpace(actions: mixed.actions, observation: .object(["scene": mixed.scene]))
        #expect(rebuilt.roots == space.roots)
        let picker = try BoundActions.bind(publication("rest_site", [
            "choices": .array([choice("cook", 0, "COOK", argument: cardArgument(options, opens: true))]),
            "cards": cards,
        ], [rows[0]]))
        #expect(picker.space?.roots == [.finite(.choose(selected: ["cook"], cards: nil))])
        #expect(picker.route(.choose(selected: ["cook"], cards: nil), expectedRevision: picker.revision) == native)
    }

    @Test func definitionOrderedSelectionPrunesIncompletePrefixesAndKeepsEqualDefinitions() throws {
        let keys = ["zeta", "alpha-first", "delta", "alpha-second", "beta", "gamma"]
        let fixture = try pending(keys, minimum: 5, maximum: 5, ordered: true, cancelable: false, zone: "deck",
                                  definitions: ["CARD.ZETA", "CARD.ALPHA", "CARD.DELTA", "CARD.ALPHA", "CARD.BETA", "CARD.GAMMA"])
        let binding = try BoundActions.bind(fixture)
        let domain = try #require(binding.space)
        let prefix: [ActionToken] = [.operation(.choose)]
        #expect(domain.inspect(prefix: prefix) == .branch([
            .object(.selectedCard, "alpha-first"), .object(.selectedCard, "alpha-second"),
        ]))
        let a = CompleteAction.choose(selected: ["alpha-first", "alpha-second", "beta", "delta", "zeta"], cards: nil)
        let b = CompleteAction.choose(selected: ["alpha-second", "alpha-first", "beta", "delta", "zeta"], cards: nil)
        #expect(binding.route(a, expectedRevision: binding.revision) ==
            nativeCommand("select_cards", ["indices": .string("1,3,4,2,0")]))
        #expect(binding.route(b, expectedRevision: binding.revision) ==
            nativeCommand("select_cards", ["indices": .string("3,1,4,2,0")]))
        #expect(binding.route(.choose(selected: ["zeta", "alpha-first", "alpha-second", "beta", "delta"], cards: nil),
                              expectedRevision: binding.revision) == nil)
    }

    @Test func canonicalCompleteActionsHaveExactlyOneRoot() throws {
        let selection = try CardSelection(candidates: ["a", "b", "c"], minimum: 1, maximum: 2, ordered: false, cancelable: true)
        let root = ActionRoot.composition(.pendingCards)
        let potion = CompleteAction.use(source: "potion", target: nil)
        let space = try ActionSpace(roots: [.finite(potion), root], selections: [.pendingCards: selection])
        let legal: [CompleteAction] = [potion, .cancel] + [["a"], ["b"], ["c"], ["a", "b"], ["a", "c"], ["b", "c"]]
            .map { .choose(selected: $0, cards: nil) }
        for action in legal {
            let tokens = try #require(space.tokens(for: action))
            let containing = space.roots.filter { space.inspect(root: $0, prefix: tokens) == .complete(action) }
            let actualRoot = try #require(space.root(for: action))
            #expect(containing == [actualRoot])
        }
        #expect(throws: ActionContractError.invalid("finite choice duplicates a pending singleton")) {
            try ActionSpace(roots: [.finite(.choose(selected: ["a"], cards: nil)), root],
                            selections: [.pendingCards: selection])
        }
    }

    @Test func largeSelectionDomainOnlyMaterializesNextTokens() throws {
        let cards = (0..<2_048).map { "deck:\($0)" }
        let selection = try CardSelection(candidates: cards, minimum: 40, maximum: 40, ordered: false)
        let root = ActionRoot.composition(.pendingCards)
        let space = try ActionSpace(roots: [root], selections: [.pendingCards: selection])
        guard case .branch(let next) = space.inspect(root: root, prefix: root.prefix) else {
            Issue.record("expected next legal card tokens")
            return
        }
        #expect(next.count == cards.count - 39)
        let action = CompleteAction.choose(selected: Array(cards.suffix(40)), cards: nil)
        let path = try #require(space.tokens(for: action))
        #expect(space.inspect(prefix: path) == .complete(action))
        #expect(space.inspect(prefix: path + [.listEnd]) == .invalid)
    }

    @Test func encodedActionsAreBoundToTheirDecisionAndPublication() throws {
        let space = try ActionSpace(roots: [.finite(.endTurn)])
        func codec(_ revision: Int, _ publication: String) throws -> ActionCodec {
            try ActionCodec(DecisionSnapshot(
                ref: .init(runID: "episode", revision: revision), nativeRevision: "pub-\(revision)",
                catalogID: "catalog", publicationID: publication, observation: .object([:]), actions: space
            ))
        }
        let first = try codec(3, "state-a")
        let envelope = try #require(first.encode(.endTurn))
        #expect(first.decode(envelope) == .endTurn)
        #expect(try codec(4, "state-a").decode(envelope) == nil)
        #expect(try codec(3, "state-b").decode(envelope) == nil)
        #expect(try CompleteAction(json: .object(["operation": .string("end_turn")])) == .endTurn)
        #expect(throws: ActionContractError.invalid("malformed complete action")) {
            try CompleteAction(json: .object(["operation": .string("end_turn"), "debug": .bool(true)]))
        }
    }

    @Test func missingPublicRoutesDoNotBecomeAnActivePolicyDomain() throws {
        let stop = nativeCommand("choose_option", ["option_index": .number(0)])
        let frame = try publication("event_choice", [
            "choices": .array([choice("continue", 0, "PROCEED"), choice("other", 1, "OTHER")]),
        ], [legal(stop, reference("choice", "continue"))])
        #expect(throws: ActionContractError.incomplete("missing_enabled_cli_choice for other")) {
            try BoundActions.bind(frame)
        }
    }

    @Test func shopRoutesDistinguishFoldedRemovalFromPickerOpeningAndUsedService() throws {
        let remove = nativeCommand("remove_card")
        let potion = nativeCommand("buy_potion", ["potion_index": .number(2)])
        let potionChoice = record("potion-offer", 2, [
            "action": .string("buy_potion"), "argument": .string("potion_index"), "enabled": .bool(true),
        ])
        let potionRow = legal(potion, reference("shop_entry", "potion-offer"))
        let deck = JSONValue.array([
            record("curse", 4, ["zone": .string("deck")]), record("bash", 7, ["zone": .string("deck")]),
        ])
        func service(used: Bool, opens: Bool = false) -> JSONValue {
            let cardArgument = JSONValue.object([
                "candidates": .array([.string("curse"), .string("bash")]),
                "minimum": .number(1), "maximum": .number(1), "order": .string("unordered"),
                "allow_repeated": .bool(false),
            ].merging(opens ? ["submission": .string("open_selection")] : [:], uniquingKeysWith: { first, _ in first }))
            var fields: [String: JSONValue] = [
                "offer_kind": .string("service"), "action": .string("remove_card"), "kind": .string("remove_card"),
                "argument": .null, "enabled": .bool(!used), "used": .bool(used), "price": used ? .null : .number(75),
            ]
            if !used { fields["card_argument"] = cardArgument }
            return record("remove", 0, fields)
        }
        let folded = try BoundActions.bind(publication("shop", [
            "choices": .array([service(used: false), potionChoice]), "cards": deck,
        ], [legal(remove, reference("shop_entry", "remove")), potionRow]))
        let foldedAction = CompleteAction.buy(shopEntry: "remove", cards: ["bash"])
        #expect(folded.space?.root(for: foldedAction) == .composition(.purchaseCards(shopEntry: "remove")))
        #expect(folded.route(foldedAction, expectedRevision: folded.revision) ==
            nativeCommand("remove_card", ["indices": .string("1")]))
        let opening = try BoundActions.bind(publication("shop", [
            "choices": .array([service(used: false, opens: true), potionChoice]), "cards": deck,
        ], [legal(remove, reference("shop_entry", "remove")), potionRow]))
        #expect(opening.route(.buy(shopEntry: "remove", cards: nil), expectedRevision: opening.revision) == remove)
        #expect(opening.route(foldedAction, expectedRevision: opening.revision) == nil)
        let used = try BoundActions.bind(publication("shop", [
            "choices": .array([service(used: true), potionChoice]),
        ], [potionRow]))
        #expect(used.space?.roots == [.finite(.buy(shopEntry: "potion-offer", cards: nil))])
    }

    @Test func rewardAlternativesUseIndependentReferencesAndTreasureKeepSkip() throws {
        let card = nativeCommand("select_card_reward", ["card_index": .number(0)])
        let skipCard = nativeCommand("select_reward_alternative", ["alternative_index": .number(0)])
        let rewardFields: [String: JSONValue] = [
            "prompt": .object([
                "kind": .string("card_reward"), "candidates": .array([record("reward-card", 0)]),
                "alternatives": .array([record("skip", 0, ["kind": .string("skip")])]),
            ]),
        ]
        let rewardRows = [legal(card, reference("reward_card", "reward-card")),
                          legal(skipCard, reference("reward_alternative", "skip"))]
        let reward = try BoundActions.bind(publication("card_reward", rewardFields, rewardRows, frame: ["can_skip": .bool(true)]))
        #expect(reward.route(.choose(selected: ["skip"], cards: nil), expectedRevision: reward.revision) == skipCard)
        let missingSkip = try publication("card_reward", rewardFields, [rewardRows[0]])
        #expect(throws: ActionContractError.incomplete("unrouted_cli_choice_candidate")) {
            try BoundActions.bind(missingSkip)
        }
        let take = nativeCommand("take_reward", ["reward_index": .number(0)])
        let skip = nativeCommand("skip_reward", ["reward_index": .number(0)])
        let treasureFields: [String: JSONValue] = ["rewards": .array([record("relic", 0, ["enabled": .bool(true)])])]
        let revealed: [String: JSONValue] = ["treasure_stage": .string("revealed")]
        let treasure = try BoundActions.bind(publication("treasure", treasureFields, [
            legal(take, reference("reward", "relic")), legal(skip, reference("reward", "relic")),
        ], frame: revealed))
        #expect(treasure.route(.takeReward("relic"), expectedRevision: treasure.revision) == take)
        #expect(treasure.route(.skipReward("relic"), expectedRevision: treasure.revision) == skip)
        let incomplete = try publication("treasure", treasureFields, [legal(take, reference("reward", "relic"))], frame: revealed)
        #expect(throws: ActionContractError.incomplete("missing_treasure_skip_route for relic")) {
            try BoundActions.bind(incomplete)
        }
    }

    @Test func trialAbandonConfirmationRequiresBothNativeAnswers() throws {
        func answer(_ name: String, _ index: Int, _ key: String) -> JSONValue {
            record(name, index, [
                "kind": .string("OPTION"), "enabled": .bool(true), "action": .string("choose_option"),
                "argument": .string("option_index"), "event_id": .string("EVENT.TRIAL"),
                "page_key": .string("ABANDON_RUN_CONFIRMATION.header"), "option_key": .string(key),
            ])
        }
        let confirm = answer("confirm", 0, "GENERIC_POPUP.confirm")
        let cancel = answer("cancel", 1, "GENERIC_POPUP.cancel")
        let confirmRow = legal(nativeCommand("choose_option", ["option_index": .number(0)]), reference("choice", "confirm"))
        let cancelRow = legal(nativeCommand("choose_option", ["option_index": .number(1)]), reference("choice", "cancel"))
        let valid = try BoundActions.bind(publication("event_choice", ["choices": .array([confirm, cancel])],
                                                      [confirmRow, cancelRow]))
        #expect(valid.space?.hasChoice == true)
        let incomplete = try publication("event_choice", ["choices": .array([confirm])], [confirmRow])
        #expect(throws: ActionContractError.incomplete("incomplete_trial_abandon_confirmation")) {
            try BoundActions.bind(incomplete)
        }
    }
}

private func publication(
    _ phase: String, _ extensionFields: [String: JSONValue], _ actions: [JSONValue], frame: [String: JSONValue] = [:]
) throws -> Publication {
    var envelope = extensionFields
    envelope["schema"] = .string("autospire-observation-v5")
    envelope["action_ir_schema"] = .string("autospire-action-ir-v2")
    envelope["revision"] = .string("act:0")
    envelope["legal_actions"] = .array(actions)
    var frame = frame
    frame["type"] = .string("decision")
    frame["decision"] = .string(phase)
    frame["autospire"] = .object(envelope)
    return try Publication(frame: .object(frame))
}

private func pending(
    _ cards: [String], minimum: Int, maximum: Int, ordered: Bool, cancelable: Bool,
    zone: String = "deck", definitions: [String]? = nil
) throws -> Publication {
    let refs = cards.enumerated().map { record($1, $0) }
    var prompt: [String: JSONValue] = [
        "kind": .string("card_select"), "candidates": .array(refs),
        "min_select": .number(Double(minimum)), "max_select": .number(Double(maximum)),
        "cancelable": .bool(cancelable), "allow_repeated": .bool(false), "parameter_role": .string("selected"),
        "selection_order": .string(ordered ? "ordered" : "unordered"), "selection_ui": .string("grid"),
        "selection_order_schema": .string("autospire-selection-order-v3"),
    ]
    if definitions != nil { prompt["submission_order_normalization"] = .string("definition_ordinal_v1") }
    return try publication("card_select", [
        "prompt": .object(prompt),
        "cards": .array(cards.enumerated().map { index, key in
            var fields: [String: JSONValue] = ["zone": .string(zone)]
            if let definitions { fields["kind"] = .string(definitions[index]) }
            return record(key, index, fields)
        }),
    ], [])
}

private func record(_ ref: String, _ index: Int, _ fields: [String: JSONValue] = [:]) -> JSONValue {
    var fields = fields
    fields["ref"] = .string(ref)
    fields["index"] = .number(Double(index))
    return .object(fields)
}

private func choice(_ ref: String, _ index: Int, _ kind: String, argument: JSONValue? = nil) -> JSONValue {
    var fields: [String: JSONValue] = [
        "action": .string("choose_option"), "argument": .string("option_index"),
        "kind": .string(kind), "enabled": .bool(true),
    ]
    fields["card_argument"] = argument
    return record(ref, index, fields)
}

private func cardArgument(_ keys: [String], opens: Bool) -> JSONValue {
    var fields: [String: JSONValue] = [
        "candidates": .array(keys.map(JSONValue.string)), "minimum": .number(2), "maximum": .number(2),
        "allow_repeated": .bool(false), "order": .string("ordered"),
    ]
    if opens { fields["submission"] = .string("open_selection") }
    return .object(fields)
}

private func nativeCommand(_ name: String, _ args: [String: JSONValue] = [:]) -> JSONValue {
    .object(["cmd": .string("action"), "action": .string(name), "args": .object(args)])
}

private func reference(_ role: String, _ ref: String) -> JSONValue {
    .object(["role": .string(role), "ref": .string(ref)])
}

private func value(_ role: String, _ value: JSONValue) -> JSONValue {
    .object(["role": .string(role), "value": value])
}

private func legal(_ command: JSONValue, _ parameters: JSONValue...) -> JSONValue {
    .object(["command": command, "parameters": .array(parameters)])
}
