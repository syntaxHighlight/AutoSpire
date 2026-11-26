import AutoSpireCore

public struct BoundActions: Sendable {
    public let revision: String
    public let space: ActionSpace?
    public let scene: JSONValue
    public let selectionRows: [JSONValue]
    private let finiteRoutes: [CompleteAction: JSONValue]
    private let selectionRoutes: [CompositionalAction: SelectionRoute]

    public var actions: JSONValue { space?.json ?? .object(["kind": .string("terminal")]) }

    public static func bind(_ publication: Publication) throws -> BoundActions {
        var binder = NativeActionBinder(publication: publication)
        return try binder.bind()
    }

    fileprivate init(
        revision: String, space: ActionSpace?, scene: JSONValue, selectionRows: [JSONValue] = [],
        finiteRoutes: [CompleteAction: JSONValue] = [:], selectionRoutes: [CompositionalAction: SelectionRoute] = [:]
    ) {
        self.revision = revision
        self.space = space
        self.scene = scene
        self.selectionRows = selectionRows
        self.finiteRoutes = finiteRoutes
        self.selectionRoutes = selectionRoutes
    }

    public func route(_ action: CompleteAction, expectedRevision: String) -> JSONValue? {
        guard expectedRevision == revision else { return nil }
        if let command = finiteRoutes[action] { return command }
        guard let (composition, indices) = space?.completedComposition(for: action),
              let route = selectionRoutes[composition] else { return nil }
        return route.command(indices: indices)
    }
}

private struct SelectionRoute: Sendable {
    let selection: CardSelection
    let action: String
    let arguments: [String: JSONValue]
    var wirePositions: [Int]?

    func command(indices: [Int]) -> JSONValue {
        var native = wirePositions.map { positions in indices.map { positions[$0] } } ?? indices
        if wirePositions != nil && !selection.ordered { native.sort() }
        var arguments = arguments
        arguments["indices"] = .string(native.map(String.init).joined(separator: ","))
        return .object(["cmd": .string("action"), "action": .string(action), "args": .object(arguments)])
    }
}

private struct ParentArgument {
    let selection: CardSelection?
    let opensSelector: Bool
}

private struct PendingSelection {
    let selection: JSONValue
    let rows: [JSONValue]
    let route: SelectionRoute
}

private struct PublishedAction {
    let command: JSONValue
    let name: String
    let args: [String: JSONValue]
    let parameters: [JSONValue]

    init(_ row: JSONValue) throws {
        guard actionFields(row, ["command", "parameters"]),
              let command = row["command"], actionFields(command, ["cmd", "action", "args"]),
              command["cmd"] == .string("action"), let name = actionKey(command["action"]),
              let args = command["args"]?.objectValue, let parameters = row["parameters"]?.arrayValue else {
            throw ActionContractError.invalid("malformed native action row")
        }
        self.command = command
        self.name = name
        self.args = args
        self.parameters = parameters
    }

    func requireArguments(_ count: Int, _ names: [String] = []) throws {
        try requireAction(parameters.count == count && args.count == names.count &&
                          names.allSatisfy { args[$0]?.wireIndex != nil }, "\(name) has unexpected arguments or roles")
    }

    func reference(_ index: Int, _ role: String) throws -> String {
        guard parameters.indices.contains(index) else {
            throw ActionContractError.invalid("\(name) missing \(role) reference")
        }
        let parameter = parameters[index]
        guard actionFields(parameter, ["role", "ref"]), parameter["role"] == .string(role),
              let ref = actionKey(parameter["ref"]) else {
            throw ActionContractError.invalid("\(name) requires a \(role) reference")
        }
        return ref
    }

    func value(_ index: Int, _ role: String) throws -> JSONValue {
        guard parameters.indices.contains(index) else {
            throw ActionContractError.invalid("\(name) missing \(role) value")
        }
        let parameter = parameters[index]
        guard actionFields(parameter, ["role", "value"]), parameter["role"] == .string(role),
              let result = parameter["value"] else {
            throw ActionContractError.invalid("\(name) requires a \(role) value")
        }
        return result
    }
}

private struct NativeActionBinder {
    let publication: Publication
    let type: String
    private var indices: [String: [String: JSONValue]] = [:]
    private var parentArguments: [String: ParentArgument] = [:]
    private var seenChoices: Set<String> = []
    private var seenClaims: Set<String> = []
    private var seenDrops: Set<String> = []

    private var frame: JSONValue { publication.frame }
    private var ext: JSONValue { publication.extensions }
    private var prompt: JSONValue? { ext["prompt"] }
    private var treasureStage: String? { frame["treasure_stage"]?.stringValue }
    private var isPicker: Bool { ["card_select", "card_reward", "bundle_select"].contains(type) }

    init(publication: Publication) {
        self.publication = publication
        switch publication.phase {
        case "combat_play": type = "combat"
        case "map_select": type = "map"
        case "event_choice": type = publication.frame["minigame"] == .string("crystal_sphere") ? "crystal" : "event"
        case "rest_site": type = "rest"
        case "reward_screen": type = "rewards"
        case "game_over": type = "terminal"
        default: type = publication.phase
        }
    }

    mutating func bind() throws -> BoundActions {
        var scene: [String: JSONValue] = ["type": .string(type)]
        if publication.isTerminal {
            try requireAction(publication.legalActions.isEmpty && prompt == nil, "terminal publication has actions")
            return BoundActions(revision: publication.revision, space: nil, scene: .object(scene))
        }
        let supportedPhases = [
            "combat_play", "map_select", "event_choice", "shop", "rest_site", "reward_screen",
            "card_select", "card_reward", "bundle_select", "treasure",
        ]
        guard supportedPhases.contains(publication.phase) else {
            throw ActionContractError.incomplete("unsupported CLI phase \(publication.phase)")
        }
        if type == "crystal" {
            try requireAction(frame["crystal_context"]?["grid_width"]?.intValue == 11 &&
                              frame["crystal_context"]?["grid_height"]?.intValue == 11, "missing 11×11 crystal grid")
        }
        if type == "treasure" {
            try requireAction(treasureStage == "unopened" || treasureStage == "revealed", "missing treasure stage")
        }
        if isPicker {
            guard prompt?["kind"] == .string(type) else {
                throw ActionContractError.incomplete("missing CLI \(type) prompt")
            }
        } else {
            try requireAction(prompt == nil, "selection prompt disagrees with its phase")
        }
        if type == "shop" || type == "rest" {
            let entries = try bindParentArguments()
            if !entries.isEmpty { scene["entries"] = actionKnown(.array(entries)) }
        }
        var roots: [ActionRoot] = []
        var finite: [CompleteAction: JSONValue] = [:]
        var selections: [CompositionalAction: SelectionRoute] = [:]
        var commands: Set<JSONValue> = []
        for raw in publication.legalActions {
            let row = try PublishedAction(raw)
            let root = try normalize(row)
            try requireAction(commands.insert(row.command).inserted, "duplicate native command")
            switch root {
            case .finite(let action):
                try requireAction(finite.updateValue(row.command, forKey: action) == nil, "duplicate complete action")
            case .composition(let composition):
                let key: String
                switch composition {
                case .purchaseCards(let entry), .optionCards(let entry): key = entry
                case .pendingCards: throw ActionContractError.invalid("unexpected native pending-selection row")
                }
                guard let selection = parentArguments[key]?.selection, selections[composition] == nil else {
                    throw ActionContractError.invalid("missing or duplicate composition \(key)")
                }
                selections[composition] = SelectionRoute(selection: selection, action: row.name, arguments: row.args)
            }
            roots.append(root)
        }
        try validateCoverage(actionCount: roots.count)
        var selectionRows: [JSONValue] = []
        if type == "card_select" {
            let pending = try bindPending()
            scene["selection"] = pending.selection
            roots.append(.composition(.pendingCards))
            selections[.pendingCards] = pending.route
            selectionRows = pending.rows
        }
        let space = try ActionSpace(roots: roots, selections: selections.mapValues(\.selection))
        return BoundActions(
            revision: publication.revision, space: space, scene: .object(scene),
            selectionRows: selectionRows, finiteRoutes: finite, selectionRoutes: selections
        )
    }

    private func rows(_ group: String) throws -> [JSONValue] {
        let value: JSONValue?
        switch group {
        case "crystal_cells": value = frame[group]
        case "candidates", "alternatives": value = prompt?[group]
        default: value = ext[group]
        }
        guard let rows = value?.arrayValue else { throw ActionContractError.invalid("\(group) is missing") }
        return rows
    }

    private mutating func lookup(_ group: String) throws -> [String: JSONValue] {
        if let found = indices[group] { return found }
        var byRef: [String: JSONValue] = [:]
        for row in try rows(group) {
            guard let ref = actionKey(row["ref"]), byRef.updateValue(row, forKey: ref) == nil else {
                throw ActionContractError.invalid("\(group) must have unique instance references")
            }
        }
        indices[group] = byRef
        return byRef
    }

    private mutating func match(_ group: String, ref: String, position: JSONValue?, role: String) throws -> JSONValue {
        guard let record = try lookup(group)[ref], position != nil, record["index"] == position else {
            throw ActionContractError.invalid("\(role) reference and index disagree")
        }
        return record
    }

    private mutating func normalize(_ row: PublishedAction) throws -> ActionRoot {
        switch row.name {
        case "play_card", "use_potion", "discard_potion":
            return .finite(try bindUse(row))
        case "end_turn":
            try requireAction(type == "combat", "end_turn outside combat")
            try row.requireArguments(0)
            return .finite(.endTurn)
        case "select_map_node":
            try requireAction(type == "map", "travel outside a map decision")
            try row.requireArguments(1, ["row", "col"])
            let ref = try row.reference(0, "map_node")
            let point = try lookup("map")[ref]
            guard let rank = row.args["row"]?.wireIndex, let col = row.args["col"]?.wireIndex,
                  point?["row"] == row.args["row"], point?["col"] == row.args["col"] else {
                throw ActionContractError.invalid("map reference disagrees with the joint destination")
            }
            return .finite(.travel(row: rank, col: col))
        case "choose_option":
            return try bindChoice(row)
        case "buy_card", "buy_relic", "buy_potion", "remove_card":
            return try bindBuy(row)
        case "leave_room":
            try requireAction(type == "shop" || type == "rest", "leave_room outside its phase")
            try row.requireArguments(1)
            let ref = try row.reference(0, "choice")
            try requireChoice(lookup("choices")[ref], command: row, argument: nil)
            seenChoices.insert(ref)
            return .finite(.leave(.room))
        case "leave_rewards":
            try requireAction(type == "rewards", "leave_rewards outside a reward screen")
            try row.requireArguments(0)
            return .finite(.leave(.rewards))
        case "open_chest":
            try requireAction(type == "treasure" && treasureStage == "unopened", "open_chest without an unopened chest")
            try row.requireArguments(0)
            return .finite(.openChest)
        case "take_reward", "skip_reward":
            try requireAction(type == "rewards" || (type == "treasure" && treasureStage == "revealed"),
                              "\(row.name) outside a revealed reward phase")
            try row.requireArguments(1, ["reward_index"])
            let ref = try row.reference(0, "reward")
            let entry = try match("rewards", ref: ref, position: row.args["reward_index"], role: "reward")
            if row.name == "take_reward" {
                try requireAction(entry["enabled"] == .bool(true), "take_reward refers to a disabled reward")
                seenClaims.insert(ref)
                return .finite(.takeReward(ref))
            }
            seenDrops.insert(ref)
            return .finite(.skipReward(ref))
        case "select_card_reward":
            return try bindPromptChoice(row, scene: "card_reward", group: "candidates", role: "reward_card", key: "card_index")
        case "select_reward_alternative":
            return try bindPromptChoice(row, scene: "card_reward", group: "alternatives", role: "reward_alternative", key: "alternative_index")
        case "select_bundle":
            return try bindPromptChoice(row, scene: "bundle_select", group: "candidates", role: "bundle", key: "bundle_index")
        default:
            throw ActionContractError.incomplete("unsupported CLI action \(row.name)")
        }
    }

    private mutating func bindUse(_ row: PublishedAction) throws -> CompleteAction {
        let potion = row.name != "play_card"
        try requireAction(potion || type == "combat", "play_card outside combat")
        let combatPicker = isPicker && (ext["enemies"]?.arrayValue != nil || ext["combat_pile_inspection"] != nil)
        try requireAction(!potion || !combatPicker, "pending combat choice cannot settle a potion")
        let sourceIndex = potion ? "potion_index" : "card_index"
        let targeted = row.args["target_index"] != nil
        try requireAction(!targeted || (type == "combat" && row.name != "discard_potion"),
                          "\(row.name) cannot have a target here")
        try row.requireArguments(targeted ? 2 : 1, targeted ? [sourceIndex, "target_index"] : [sourceIndex])
        let source = try row.reference(0, "source")
        let record = try match(potion ? "potions" : "cards", ref: source, position: row.args[sourceIndex], role: "source")
        try requireAction(potion || record["zone"] == .string("hand"), "card action does not refer to the current hand")
        if row.name == "discard_potion" { return .discard(source: source) }
        guard targeted else { return .use(source: source, target: nil) }
        let target = try row.reference(1, "target")
        _ = try match("enemies", ref: target, position: row.args["target_index"], role: "target")
        return .use(source: source, target: target)
    }

    private mutating func bindChoice(_ row: PublishedAction) throws -> ActionRoot {
        try requireAction(["event", "rest", "crystal"].contains(type), "choose_option outside its phase")
        try row.requireArguments(type == "crystal" ? 4 : 1, ["option_index"])
        let ref = try row.reference(0, "choice")
        let choice = try match("choices", ref: ref, position: row.args["option_index"], role: "choice")
        try requireChoice(choice, command: row, argument: "option_index")
        seenChoices.insert(ref)
        if type == "crystal" {
            return .finite(try bindCrystal(row, choice: choice))
        }
        if type == "rest" && deckOption(choice) {
            guard let argument = parentArguments[ref] else {
                throw ActionContractError.incomplete("unpublished_card_argument for \(ref)")
            }
            if !argument.opensSelector { return .composition(.optionCards(option: ref)) }
        }
        return .finite(.choose(selected: [ref], cards: nil))
    }

    private mutating func bindCrystal(_ row: PublishedAction, choice: JSONValue) throws -> CompleteAction {
        let rawTool = try row.value(1, "tool").stringValue
        let rawX = try row.value(2, "x")
        let rawY = try row.value(3, "y")
        guard let rawTool, let tool = DivinationTool(rawValue: rawTool), let x = rawX.wireIndex, let y = rawY.wireIndex,
              x <= 10, y <= 10, let cellRef = actionKey(choice["cell_ref"]),
              let cell = try lookup("crystal_cells")[cellRef],
              choice["tool"] == .string(rawTool), cell["x"] == rawX, cell["y"] == rawY, cell["hidden"] == .bool(true),
              row.args["option_index"]?.wireIndex == 2 * (y * 11 + x) + (tool == .small ? 0 : 1) else {
            throw ActionContractError.invalid("crystal action, original cell, and native option disagree")
        }
        return .divine(tool: tool, x: x, y: y)
    }

    private mutating func bindBuy(_ row: PublishedAction) throws -> ActionRoot {
        try requireAction(type == "shop", "\(row.name) outside a shop decision")
        let indices = ["buy_card": "card_index", "buy_relic": "relic_index", "buy_potion": "potion_index"]
        let index = indices[row.name]
        try row.requireArguments(1, index.map { [$0] } ?? [])
        let ref = try row.reference(0, "shop_entry")
        try requireChoice(lookup("choices")[ref], command: row, argument: index)
        seenChoices.insert(ref)
        if row.name == "remove_card" {
            guard let argument = parentArguments[ref] else {
                throw ActionContractError.incomplete("unpublished_card_argument for \(ref)")
            }
            if !argument.opensSelector { return .composition(.purchaseCards(shopEntry: ref)) }
        }
        return .finite(.buy(shopEntry: ref, cards: nil))
    }

    private mutating func bindPromptChoice(
        _ row: PublishedAction, scene: String, group: String, role: String, key: String
    ) throws -> ActionRoot {
        try requireAction(type == scene, "\(row.name) outside its pending choice phase")
        try row.requireArguments(1, [key])
        let ref = try row.reference(0, role)
        _ = try match(group, ref: ref, position: row.args[key], role: role)
        seenChoices.insert(ref)
        return .finite(.choose(selected: [ref], cards: nil))
    }

    private mutating func bindParentArguments() throws -> [JSONValue] {
        _ = try lookup("choices")
        var entries: [JSONValue] = []
        for row in try rows("choices") {
            let shop = type == "shop" && row["action"] == .string("remove_card")
            let rest = type == "rest" && deckOption(row)
            if let used = row["used"] {
                let hasArgument = row["card_argument"] != nil
                try requireAction(shop && row["offer_kind"] == .string("service") &&
                                  row["kind"] == .string("remove_card") && row["argument"] == .null &&
                                  used.boolValue != nil &&
                                  (used == .bool(true) ? row["enabled"] == .bool(false) &&
                                   (row["price"] == .null || row["price"] == nil) && !hasArgument :
                                   row["price"]?.wireIndex != nil && hasArgument),
                                  "invalid native shop removal service status")
            }
            if shop && row["enabled"] == .bool(false) && row["used"] == nil { continue }
            guard let raw = row["card_argument"] else { continue }
            guard shop || rest, let ref = actionKey(row["ref"]), let enabled = row["enabled"]?.boolValue,
                  let candidates = actionKeys(raw["candidates"]), let minimum = raw["minimum"]?.wireIndex,
                  raw["maximum"]?.wireIndex == minimum, raw["allow_repeated"] == .bool(false),
                  var argumentFields = raw.objectValue else {
                throw ActionContractError.invalid("malformed parent card argument")
            }
            let opens = raw["submission"] != nil
            let ordered = raw["order"] == .string("ordered")
            let cook = rest && row["kind"] == .string("COOK")
            let fields = ["candidates", "minimum", "maximum", "allow_repeated", "order"] + (opens ? ["submission"] : [])
            try requireAction(actionFields(raw, fields) && (!opens || (raw["submission"] == .string("open_selection") && enabled)) &&
                              (raw["order"] == .string("unordered") || cook && ordered) &&
                              (!shop || minimum == 1) && (!cook || minimum == 2) &&
                              (!enabled || (0 < minimum && minimum <= candidates.count)), "invalid parent card argument")
            let cards = try lookup("cards")
            try requireAction(candidates.allSatisfy { cards[$0]?["zone"] == .string("deck") } &&
                              Set(candidates).count == candidates.count,
                              "parent argument candidates must be distinct published deck instances")
            argumentFields["previews"] = .object(["state": .string("not_provided")])
            var fieldsForEntry: [String: JSONValue] = [
                "kind": .string(shop ? "removal_service" : "rest_option"),
                "key": .string(ref), "enabled": actionKnown(.bool(enabled)),
                "card_argument": .object(argumentFields),
            ]
            if rest { fieldsForEntry["option_kind"] = row["kind"] }
            let selection = enabled && !opens ? try CardSelection(
                candidates: candidates, minimum: minimum, maximum: minimum, ordered: ordered
            ) : nil
            parentArguments[ref] = ParentArgument(selection: selection, opensSelector: opens)
            entries.append(.object(fieldsForEntry))
        }
        return entries
    }

    private mutating func bindPending() throws -> PendingSelection {
        guard let prompt, prompt["selection_order_schema"] == .string("autospire-selection-order-v3"),
              prompt["allow_repeated"] == .bool(false), prompt["parameter_role"] == .string("selected"),
              let minimum = prompt["min_select"]?.wireIndex, let requestedMax = prompt["max_select"]?.wireIndex,
              let cancelable = prompt["cancelable"]?.boolValue, let ui = prompt["selection_ui"]?.stringValue,
              ui == "hand" || ui == "grid",
              let order = prompt["selection_order"]?.stringValue, order == "ordered" || order == "unordered",
              let candidates = prompt["candidates"]?.arrayValue, !candidates.isEmpty else {
            throw ActionContractError.invalid("invalid pending card selection contract")
        }
        try requireAction((frame["min_select"] == nil || frame["min_select"] == prompt["min_select"]) &&
                          (frame["max_select"] == nil || frame["max_select"] == prompt["max_select"]),
                          "card selection bounds disagree with the displayed counts")
        let maximum = min(candidates.count, requestedMax)
        let ordered = order == "ordered"
        let normalization = prompt["submission_order_normalization"]
        if normalization != nil {
            try requireAction(normalization == .string("definition_ordinal_v1") && ordered && ui == "grid" &&
                              minimum == 5 && requestedMax == 5 && candidates.count > 5 && !cancelable,
                              "invalid pending selection definition order")
        }
        let cards = try lookup("cards")
        var candidateRefs: [String] = []
        var seen: Set<String> = []
        var drawSlots: [Int] = []
        var definitions: [String: String] = [:]
        for (index, row) in candidates.enumerated() {
            guard row["index"]?.wireIndex == index, let ref = actionKey(row["ref"]),
                  let card = cards[ref], seen.insert(ref).inserted else {
                throw ActionContractError.invalid("pending candidates must be distinct cards with matching native indices")
            }
            candidateRefs.append(ref)
            if normalization != nil {
                guard card["zone"] == .string("deck"), let definition = card["kind"]?.stringValue,
                      actionCardDefinition(definition) else {
                    throw ActionContractError.invalid("selection definition order requires permanent card definitions")
                }
                definitions[ref] = definition
            }
            if card["zone"] == .string("draw") { drawSlots.append(index) }
        }
        let publicOrder = prompt["candidate_display_order_known"]
        let inspection = ext["combat_pile_inspection"]?.stringValue
        let concealedDraw = publicOrder?.boolValue != nil && drawSlots.isEmpty &&
            publication.cardRefScope == "combat_decision_v1" && (inspection == "blocked" || inspection == "unknown") &&
            candidateRefs.allSatisfy { cards[$0]?["zone"] == .string("offer") }
        try requireAction(publicOrder == nil || (publicOrder?.boolValue != nil && ui == "grid" &&
                          (drawSlots.count == candidates.count || concealedDraw)), "invalid draw display-order evidence")
        var publishedRows = candidates
        var positions: [Int]?
        if publicOrder == nil && drawSlots.count > 1 && ui == "grid" {
            let sorted = drawSlots.sorted { candidateRefs[$0].utf16.lexicographicallyPrecedes(candidateRefs[$1].utf16) }
            var ranks = Array(candidates.indices)
            for (slot, original) in zip(drawSlots, sorted) {
                ranks[slot] = original
            }
            publishedRows = ranks.map { candidates[$0] }
            candidateRefs = ranks.map { candidateRefs[$0] }
            positions = ranks
        }
        // The native selector resolves its cancel and empty list to one answer.
        let canCancel = minimum > 0 && cancelable
        var fields: [String: JSONValue] = [
            "candidates": .array(candidateRefs.map { .object(["kind": .string("reference"), "key": .string($0)]) }),
            "minimum": .number(Double(minimum)), "maximum": .number(Double(maximum)), "ui": .string(ui),
            "order": .string(order), "allow_repeated": .bool(false), "cancelable": .bool(canCancel),
        ]
        fields["submission_order_normalization"] = normalization
        if let source = prompt["transform_source"] {
            try requireAction(isDarvTransformPrompt(prompt) &&
                              candidateRefs.allSatisfy { cards[$0]?["zone"] == .string("deck") },
                              "invalid native transform selection source")
            fields["transform_source"] = source
        }
        if (!drawSlots.isEmpty || concealedDraw) && ui == "grid" {
            fields["candidate_display_order"] = .string(publicOrder?.boolValue == true ? "native" : "unverified")
        }
        let selection = try CardSelection(
            candidates: candidateRefs, minimum: minimum, maximum: maximum, ordered: ordered,
            cancelable: canCancel, definitions: normalization == nil ? nil : definitions
        )
        return PendingSelection(
            selection: .object(fields), rows: publishedRows,
            route: SelectionRoute(selection: selection, action: "select_cards", arguments: [:], wirePositions: positions)
        )
    }

    private mutating func validateCoverage(actionCount: Int) throws {
        if ["event", "crystal", "shop", "rest"].contains(type) {
            let choices = try lookup("choices")
            for row in try rows("choices") {
                if row["enabled"] == .bool(true), let ref = actionKey(row["ref"]), !seenChoices.contains(ref) {
                    throw ActionContractError.incomplete("missing_enabled_cli_choice for \(ref)")
                }
            }
            let header = "ABANDON_RUN_CONFIRMATION.header"
            if type == "event" && choices.values.contains(where: { $0["page_key"] == .string(header) }) {
                let answers = ["GENERIC_POPUP.confirm", "GENERIC_POPUP.cancel"]
                guard choices.count == answers.count, actionCount == answers.count,
                      choices.allSatisfy({ (ref, row) in
                          guard let index = row["index"]?.wireIndex, answers.indices.contains(index) else { return false }
                          return row["event_id"] == .string("EVENT.TRIAL") && row["page_key"] == .string(header) &&
                              row["enabled"] == .bool(true) && row["option_key"] == .string(answers[index]) &&
                              seenChoices.contains(ref)
                      }) else {
                    throw ActionContractError.incomplete("incomplete_trial_abandon_confirmation")
                }
            }
        }
        if type == "card_reward" || type == "bundle_select" {
            let candidates = try lookup("candidates")
            var refs = Set(candidates.keys)
            if type == "card_reward" {
                let alternatives = try lookup("alternatives")
                let limit = JSONValue.number(1)
                try requireAction(!candidates.isEmpty && (prompt?["min_select"] == nil || prompt?["min_select"] == limit) &&
                                  (prompt?["max_select"] == nil || prompt?["max_select"] == limit), "invalid card reward bounds")
                for (index, row) in try rows("candidates").enumerated() {
                    try requireAction(row["index"]?.wireIndex == index, "reward card index disagrees with native position")
                }
                for (index, row) in try rows("alternatives").enumerated() {
                    try requireAction(row["index"]?.wireIndex == index, "reward alternative index disagrees with native position")
                }
                try requireAction(refs.isDisjoint(with: alternatives.keys), "reward alternatives require their own references")
                let hasSkip = alternatives.values.contains { $0["kind"]?.stringValue?.lowercased() == "skip" }
                try requireAction(frame["can_skip"] == nil || frame["can_skip"] == .bool(hasSkip),
                                  "card reward can_skip disagrees with its alternatives")
                refs.formUnion(alternatives.keys)
            }
            guard refs.isSubset(of: seenChoices) else {
                throw ActionContractError.incomplete("unrouted_cli_choice_candidate")
            }
        }
        if type == "rewards" || (type == "treasure" && treasureStage == "revealed") {
            for (ref, row) in try lookup("rewards") {
                if row["enabled"] == .bool(true) && !seenClaims.contains(ref) {
                    throw ActionContractError.incomplete("missing_take_reward_route for \(ref)")
                }
                if type == "treasure" && !seenDrops.contains(ref) {
                    throw ActionContractError.incomplete("missing_treasure_skip_route for \(ref)")
                }
            }
        }
    }
}

public func isDarvTransformPrompt(_ prompt: JSONValue) -> Bool {
    prompt["kind"] == .string("card_select") &&
        prompt["source"] == .string("DARV.pages.INITIAL.options.ASTROLABE") &&
        prompt["transform_source"] == .string("RELIC.ASTROLABE") &&
        prompt["selection_order_schema"] == .string("autospire-selection-order-v3") &&
        prompt["selection_order"] == .string("ordered") && prompt["selection_ui"] == .string("grid") &&
        prompt["allow_repeated"] == .bool(false) && prompt["parameter_role"] == .string("selected") &&
        prompt["min_select"]?.intValue == 3 && prompt["max_select"]?.intValue == 3 &&
        prompt["cancelable"] == .bool(false) && (prompt["candidates"]?.arrayValue?.count ?? 0) > 3
}

private func deckOption(_ choice: JSONValue) -> Bool {
    choice["action"] == .string("choose_option") &&
        (choice["kind"] == .string("SMITH") || choice["kind"] == .string("COOK"))
}

private func requireChoice(_ choice: JSONValue?, command: PublishedAction, argument: String?) throws {
    let expected = argument.map(JSONValue.string) ?? .null
    guard let choice, choice["action"] == .string(command.name), choice["enabled"] == .bool(true),
          choice["argument"] == expected else {
        throw ActionContractError.invalid("\(command.name) disagrees with its scene entry")
    }
    if let argument {
        try requireAction(command.args[argument] != nil && command.args[argument] == choice["index"],
                          "\(command.name) index disagrees with its scene entry")
    }
}

private func requireAction(_ predicate: Bool, _ detail: String) throws {
    guard predicate else { throw ActionContractError.invalid(detail) }
}

private func actionKnown(_ value: JSONValue) -> JSONValue {
    .object(["state": .string("known"), "value": value])
}
