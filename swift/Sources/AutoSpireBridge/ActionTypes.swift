import AutoSpireCore

public enum ActionContractError: Error, Equatable, Sendable, CustomStringConvertible {
    case invalid(String)
    case incomplete(String)

    public var description: String {
        switch self {
        case .invalid(let detail): return "Invalid action contract: \(detail)"
        case .incomplete(let detail): return "Incomplete action domain: \(detail)"
        }
    }
}

public enum ActionOperation: String, Hashable, Sendable {
    case use, buy, choose, travel, divine, discard, leave
    case endTurn = "end_turn"
    case openChest = "open_chest"
    case takeReward = "take_reward"
    case skipReward = "skip_reward"
}

public enum ActionRole: String, Hashable, Sendable {
    case source, target, reward
    case shopEntry = "shop_entry"
    case choiceItem = "choice_item"
    case selectedCard = "selected_card"
    case argumentCard = "argument_card"
}

public enum DivinationTool: String, Hashable, Sendable {
    case small, big
}

public enum LeaveScope: String, Hashable, Sendable {
    case room, rewards
}

public enum ActionToken: Hashable, Sendable {
    case operation(ActionOperation)
    case object(ActionRole, String)
    case implicitTarget
    case listEnd
    case cancel
    case mapPosition(row: Int, col: Int)
    case divinationTool(DivinationTool)
    case crystalCell(x: Int, y: Int)
    case leaveScope(LeaveScope)

    var isWellFormed: Bool {
        switch self {
        case .object(_, let key): return !key.isEmpty
        case .mapPosition(let row, let col): return Int32(exactly: row) != nil && Int32(exactly: col) != nil
        case .crystalCell(let x, let y): return (0...10).contains(x) && (0...10).contains(y)
        default: return true
        }
    }

    public var json: JSONValue {
        switch self {
        case .operation(let operation):
            return .object(["kind": .string("operation"), "operation": .string(operation.rawValue)])
        case .object(let role, let key):
            return .object(["kind": .string("object"), "role": .string(role.rawValue), "key": .string(key)])
        case .implicitTarget: return .object(["kind": .string("implicit_target")])
        case .listEnd: return .object(["kind": .string("list_end")])
        case .cancel: return .object(["kind": .string("cancel")])
        case .mapPosition(let row, let col):
            return .object(["kind": .string("map_position"), "destination": actionPosition(row, col)])
        case .divinationTool(let tool):
            return .object(["kind": .string("divination_tool"), "tool": .string(tool.rawValue)])
        case .crystalCell(let x, let y):
            return .object(["kind": .string("crystal_cell"), "x": .number(Double(x)), "y": .number(Double(y))])
        case .leaveScope(let scope):
            return .object(["kind": .string("leave_scope"), "scope": .string(scope.rawValue)])
        }
    }

    public init(json: JSONValue) throws {
        switch json["kind"]?.stringValue {
        case "operation" where actionFields(json, ["kind", "operation"]):
            if let raw = json["operation"]?.stringValue, let operation = ActionOperation(rawValue: raw) {
                self = .operation(operation)
                return
            }
        case "object" where actionFields(json, ["kind", "role", "key"]):
            if let raw = json["role"]?.stringValue, let role = ActionRole(rawValue: raw),
               let key = actionKey(json["key"]) {
                self = .object(role, key)
                return
            }
        case "implicit_target" where actionFields(json, ["kind"]): self = .implicitTarget; return
        case "list_end" where actionFields(json, ["kind"]): self = .listEnd; return
        case "cancel" where actionFields(json, ["kind"]): self = .cancel; return
        case "map_position" where actionFields(json, ["kind", "destination"]):
            if let (row, col) = readActionPosition(json["destination"]) {
                self = .mapPosition(row: row, col: col)
                return
            }
        case "divination_tool" where actionFields(json, ["kind", "tool"]):
            if let raw = json["tool"]?.stringValue, let tool = DivinationTool(rawValue: raw) {
                self = .divinationTool(tool)
                return
            }
        case "crystal_cell" where actionFields(json, ["kind", "x", "y"]):
            if let x = json["x"]?.intValue, let y = json["y"]?.intValue,
               (0...10).contains(x), (0...10).contains(y) {
                self = .crystalCell(x: x, y: y)
                return
            }
        case "leave_scope" where actionFields(json, ["kind", "scope"]):
            if let raw = json["scope"]?.stringValue, let scope = LeaveScope(rawValue: raw) {
                self = .leaveScope(scope)
                return
            }
        default: break
        }
        throw ActionContractError.invalid("malformed action token")
    }
}

public enum CompleteAction: Hashable, Sendable {
    case use(source: String, target: String?)
    case buy(shopEntry: String, cards: [String]?)
    case choose(selected: [String], cards: [String]?)
    case cancel
    case travel(row: Int, col: Int)
    case divine(tool: DivinationTool, x: Int, y: Int)
    case discard(source: String)
    case endTurn
    case openChest
    case takeReward(String)
    case skipReward(String)
    case leave(LeaveScope)

    public var operation: ActionOperation {
        switch self {
        case .use: return .use
        case .buy: return .buy
        case .choose, .cancel: return .choose
        case .travel: return .travel
        case .divine: return .divine
        case .discard: return .discard
        case .endTurn: return .endTurn
        case .openChest: return .openChest
        case .takeReward: return .takeReward
        case .skipReward: return .skipReward
        case .leave: return .leave
        }
    }

    public var json: JSONValue {
        var fields: [String: JSONValue] = ["operation": .string(operation.rawValue)]
        switch self {
        case .use(let source, let target):
            fields["source"] = .string(source)
            fields["target"] = target.map(JSONValue.string) ?? .null
        case .discard(let source):
            fields["source"] = .string(source)
        case .buy(let shopEntry, let cards):
            fields["shop_entry"] = .string(shopEntry)
            fields["cards"] = cards.map(actionKeyArray)
        case .choose(let selected, let cards):
            fields["control"] = .string("submit")
            fields["selected"] = actionKeyArray(selected)
            fields["cards"] = cards.map(actionKeyArray)
        case .cancel:
            fields["control"] = .string("cancel")
        case .travel(let row, let col):
            fields["destination"] = actionPosition(row, col)
        case .divine(let tool, let x, let y):
            fields["tool"] = .string(tool.rawValue)
            fields["x"] = .number(Double(x))
            fields["y"] = .number(Double(y))
        case .takeReward(let key), .skipReward(let key):
            fields["reward"] = .string(key)
        case .leave(let scope):
            fields["scope"] = .string(scope.rawValue)
        case .endTurn, .openChest:
            break
        }
        return .object(fields)
    }

    public init(json: JSONValue) throws {
        let invalid = ActionContractError.invalid("malformed complete action")
        guard let raw = json["operation"]?.stringValue, let operation = ActionOperation(rawValue: raw) else {
            throw invalid
        }
        switch operation {
        case .use:
            guard actionFields(json, ["operation", "source", "target"]),
                  let source = actionKey(json["source"]), let value = json["target"],
                  value == .null || actionKey(value) != nil else { throw invalid }
            self = .use(source: source, target: actionKey(value))
        case .discard:
            guard actionFields(json, ["operation", "source"]),
                  let source = actionKey(json["source"]) else { throw invalid }
            self = .discard(source: source)
        case .buy:
            let cards = try readActionCards(json, base: ["operation", "shop_entry"])
            guard let entry = actionKey(json["shop_entry"]) else { throw invalid }
            self = .buy(shopEntry: entry, cards: cards)
        case .choose:
            if json["control"]?.stringValue == "cancel" && actionFields(json, ["operation", "control"]) {
                self = .cancel
                return
            }
            let cards = try readActionCards(json, base: ["operation", "control", "selected"])
            guard json["control"]?.stringValue == "submit",
                  let selected = actionKeys(json["selected"]), cards == nil || selected.count == 1 else { throw invalid }
            self = .choose(selected: selected, cards: cards)
        case .travel:
            guard actionFields(json, ["operation", "destination"]),
                  let (row, col) = readActionPosition(json["destination"]) else { throw invalid }
            self = .travel(row: row, col: col)
        case .divine:
            guard actionFields(json, ["operation", "tool", "x", "y"]),
                  let rawTool = json["tool"]?.stringValue, let tool = DivinationTool(rawValue: rawTool),
                  let x = json["x"]?.intValue, let y = json["y"]?.intValue,
                  (0...10).contains(x), (0...10).contains(y) else { throw invalid }
            self = .divine(tool: tool, x: x, y: y)
        case .takeReward, .skipReward:
            guard actionFields(json, ["operation", "reward"]),
                  let reward = actionKey(json["reward"]) else { throw invalid }
            self = operation == .takeReward ? .takeReward(reward) : .skipReward(reward)
        case .leave:
            guard actionFields(json, ["operation", "scope"]), let rawScope = json["scope"]?.stringValue,
                  let scope = LeaveScope(rawValue: rawScope) else { throw invalid }
            self = .leave(scope)
        case .endTurn, .openChest:
            guard actionFields(json, ["operation"]) else { throw invalid }
            self = operation == .endTurn ? .endTurn : .openChest
        }
    }

    /// Only finite, fixed-length declarations have these tokens. A singleton
    /// pending selection and an ordinary choice share a CompleteAction value.
    var finiteTokens: [ActionToken]? {
        let start = ActionToken.operation(operation)
        switch self {
        case .use(let source, let target):
            return [start, .object(.source, source), target.map { .object(.target, $0) } ?? .implicitTarget]
        case .discard(let source): return [start, .object(.source, source)]
        case .buy(let entry, nil): return [start, .object(.shopEntry, entry)]
        case .choose(let selected, nil) where selected.count == 1:
            return [start, .object(.choiceItem, selected[0])]
        case .travel(let row, let col): return [start, .mapPosition(row: row, col: col)]
        case .divine(let tool, let x, let y): return [start, .divinationTool(tool), .crystalCell(x: x, y: y)]
        case .takeReward(let key), .skipReward(let key): return [start, .object(.reward, key)]
        case .leave(let scope): return [start, .leaveScope(scope)]
        case .endTurn, .openChest: return [start]
        default: return nil
        }
    }
}

public enum CompositionalAction: Hashable, Sendable {
    case pendingCards
    case purchaseCards(shopEntry: String)
    case optionCards(option: String)

    public var prefix: [ActionToken] {
        switch self {
        case .pendingCards: return [.operation(.choose)]
        case .purchaseCards(let entry): return [.operation(.buy), .object(.shopEntry, entry)]
        case .optionCards(let entry): return [.operation(.choose), .object(.choiceItem, entry)]
        }
    }

    public var json: JSONValue {
        switch self {
        case .pendingCards: return .object(["kind": .string("pending_cards")])
        case .purchaseCards(let entry):
            return .object(["kind": .string("purchase_cards"), "shop_entry": .string(entry)])
        case .optionCards(let option):
            return .object(["kind": .string("option_cards"), "option": .string(option)])
        }
    }

    var role: ActionRole { self == .pendingCards ? .selectedCard : .argumentCard }

    func action(cards: [String]) -> CompleteAction {
        switch self {
        case .pendingCards: return .choose(selected: cards, cards: nil)
        case .purchaseCards(let entry): return .buy(shopEntry: entry, cards: cards)
        case .optionCards(let entry): return .choose(selected: [entry], cards: cards)
        }
    }

    func cards(in action: CompleteAction) -> [String]? {
        switch (self, action) {
        case (.pendingCards, .choose(let selected, nil)): return selected
        case (.purchaseCards(let expected), .buy(let actual, let cards)) where expected == actual:
            return cards
        case (.optionCards(let expected), .choose(let actual, let cards)) where actual == [expected]:
            return cards
        default: return nil
        }
    }
}

public enum ActionRoot: Hashable, Sendable {
    case finite(CompleteAction)
    case composition(CompositionalAction)

    public var prefix: [ActionToken] {
        switch self {
        case .finite(let action): return action.finiteTokens ?? []
        case .composition(let composition): return composition.prefix
        }
    }
}

public enum ActionPrefix: Equatable, Sendable {
    case invalid
    case complete(CompleteAction)
    case branch([ActionToken])
}

func actionFields(_ value: JSONValue?, _ names: [String]) -> Bool {
    guard let fields = value?.objectValue else { return false }
    return fields.count == names.count && names.allSatisfy { fields[$0] != nil }
}

func actionKey(_ value: JSONValue?) -> String? {
    guard let key = value?.stringValue, !key.isEmpty else { return nil }
    return key
}

func actionKeys(_ value: JSONValue?) -> [String]? {
    guard let values = value?.arrayValue else { return nil }
    let keys = values.compactMap { actionKey($0) }
    return keys.count == values.count ? keys : nil
}

func actionKeyArray(_ keys: [String]) -> JSONValue {
    .array(keys.map(JSONValue.string))
}

func actionPosition(_ row: Int, _ col: Int) -> JSONValue {
    .object(["row": .number(Double(row)), "col": .number(Double(col))])
}

private func readActionPosition(_ value: JSONValue?) -> (Int, Int)? {
    guard actionFields(value, ["row", "col"]), let row = value?["row"]?.intValue,
          let col = value?["col"]?.intValue, Int32(exactly: row) != nil, Int32(exactly: col) != nil else {
        return nil
    }
    return (row, col)
}

private func readActionCards(_ value: JSONValue, base: [String]) throws -> [String]? {
    if actionFields(value, base) { return nil }
    guard actionFields(value, base + ["cards"]), let cards = actionKeys(value["cards"]) else {
        throw ActionContractError.invalid("malformed card argument")
    }
    return cards
}
