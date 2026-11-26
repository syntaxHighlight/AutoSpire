import AutoSpireCore

extension ActionSpace {
    /// Reconstruct the legal domain from the normalized observation in an
    /// archive. Live routing is separately bound to the native publication.
    public init(actions: JSONValue, observation: JSONValue) throws {
        guard actions["kind"] == .string("active"), let rules = actions["rules"]?.arrayValue,
              let scene = observation["scene"], !rules.isEmpty else {
            throw ActionContractError.invalid("expected active rules and a current observation")
        }
        var roots: [ActionRoot] = []
        var selections: [CompositionalAction: CardSelection] = [:]
        let sceneType = scene["type"]?.stringValue
        var cachedEntries: [String: JSONValue]?

        func entries() throws -> [String: JSONValue] {
            if let cachedEntries { return cachedEntries }
            guard scene["entries"]?["state"] == .string("known"),
                  let rows = scene["entries"]?["value"]?.arrayValue else {
                throw ActionContractError.invalid("parameterized rules require known scene entries")
            }
            var indexed: [String: JSONValue] = [:]
            for row in rows {
                guard let key = actionKey(row["key"]), indexed.updateValue(row, forKey: key) == nil else {
                    throw ActionContractError.invalid("scene entries require unique instance keys")
                }
            }
            cachedEntries = indexed
            return indexed
        }

        for rule in rules {
            let composition: CompositionalAction
            let contract: JSONValue
            switch rule["kind"]?.stringValue {
            case "finite":
                guard actionFields(rule, ["kind", "legal"]), let legal = rule["legal"]?.arrayValue, !legal.isEmpty else {
                    throw ActionContractError.invalid("empty or malformed finite rule")
                }
                for value in legal {
                    let action = try CompleteAction(json: value)
                    let entryKey: String?
                    switch (sceneType, action) {
                    case ("shop", .buy(let key, nil)): entryKey = key
                    case ("rest", .choose(let keys, nil)) where keys.count == 1: entryKey = keys[0]
                    default: entryKey = nil
                    }
                    if let entryKey, scene["entries"]?["state"] == .string("known"),
                       let argument = try entries()[entryKey]?["card_argument"],
                       argument["submission"] != .string("open_selection") {
                        throw ActionContractError.invalid("folded card argument requires a parameterized action")
                    }
                    roots.append(.finite(action))
                }
                continue
            case "pending_cards":
                guard actionFields(rule, ["kind"]), sceneType == "card_select",
                      let selection = scene["selection"] else {
                    throw ActionContractError.invalid("pending_cards requires a card selection scene")
                }
                composition = .pendingCards
                contract = selection
            case "purchase_cards":
                guard actionFields(rule, ["kind", "shop_entry"]), sceneType == "shop",
                      let key = actionKey(rule["shop_entry"]), let entry = try entries()[key],
                      entry["kind"] == .string("removal_service"), entry["enabled"]?["state"] == .string("known"),
                      entry["enabled"]?["value"] == .bool(true), let argument = entry["card_argument"] else {
                    throw ActionContractError.invalid("purchase_cards requires an enabled shop removal service")
                }
                composition = .purchaseCards(shopEntry: key)
                contract = argument
            case "option_cards":
                guard actionFields(rule, ["kind", "option"]), sceneType == "rest",
                      let key = actionKey(rule["option"]), let entry = try entries()[key],
                      entry["kind"] == .string("rest_option"),
                      entry["option_kind"] == .string("SMITH") || entry["option_kind"] == .string("COOK"),
                      entry["enabled"]?["state"] == .string("known"), entry["enabled"]?["value"] == .bool(true),
                      let argument = entry["card_argument"] else {
                    throw ActionContractError.invalid("option_cards requires an enabled SMITH or COOK option")
                }
                composition = .optionCards(option: key)
                contract = argument
            default:
                throw ActionContractError.invalid("unknown action rule")
            }
            let selection = try normalizedCardSelection(contract, composition: composition, observation: observation)
            guard selections.updateValue(selection, forKey: composition) == nil else {
                throw ActionContractError.invalid("duplicate card selection rule")
            }
            roots.append(.composition(composition))
        }
        try self.init(roots: roots, selections: selections)
    }
}

private func normalizedCardSelection(
    _ contract: JSONValue, composition: CompositionalAction, observation: JSONValue
) throws -> CardSelection {
    let pending = composition == .pendingCards
    guard let candidates = contract["candidates"]?.arrayValue,
          let minimum = contract["minimum"]?.wireIndex, let requestedMax = contract["maximum"]?.wireIndex,
          let order = contract["order"]?.stringValue, order == "ordered" || order == "unordered",
          contract["allow_repeated"] == .bool(false) else {
        throw ActionContractError.invalid("malformed card selection contract")
    }
    let maximum = min(requestedMax, candidates.count)
    let cancelable: Bool
    if pending {
        guard requestedMax == maximum, let flag = contract["cancelable"]?.boolValue else {
            throw ActionContractError.invalid("invalid pending card selection bounds")
        }
        cancelable = flag
    } else {
        guard contract["submission"] == nil else {
            throw ActionContractError.invalid("separate card picker requires a finite opening action")
        }
        cancelable = false
    }
    let normalization = contract["submission_order_normalization"]
    if normalization != nil {
        guard pending, order == "ordered", normalization == .string("definition_ordinal_v1"),
              candidates.allSatisfy({ $0["kind"] == .string("reference") }) else {
            throw ActionContractError.invalid("definition order requires an ordered pending deck selection")
        }
    }
    let keys = try candidates.map { candidate -> String in
        let key: String?
        if !pending {
            key = actionKey(candidate)
        } else if candidate["kind"] == .string("reference") {
            key = actionKey(candidate["key"])
        } else if candidate["kind"] == .string("inline"), candidate["card"]?["zone"] == .string("offer") {
            key = actionKey(candidate["card"]?["key"])
        } else {
            key = nil
        }
        guard let key else { throw ActionContractError.invalid("invalid public selection candidate") }
        return key
    }
    let definitions = normalization == nil ? nil : try deckDefinitions(observation, candidates: Set(keys))
    return try CardSelection(candidates: keys, minimum: minimum, maximum: maximum,
                             ordered: order == "ordered", cancelable: cancelable, definitions: definitions)
}

private func deckDefinitions(_ observation: JSONValue, candidates: Set<String>) throws -> [String: String] {
    let deck = observation["player"]?["deck"]
    guard deck?["state"] == .string("known"), deck?["value"]?["kind"] == .string("inline"),
          let groups = deck?["value"]?["value"]?["groups"]?.arrayValue,
          let refs = observation["card_refs"]?.arrayValue else {
        throw ActionContractError.invalid("definition order requires an expanded public deck")
    }
    var definitions: [String: String] = [:]
    for ref in refs {
        guard let key = actionKey(ref["key"]), candidates.contains(key) else { continue }
        guard ref["zone"] == .string("deck"), let group = ref["group"]?.wireIndex, groups.indices.contains(group),
              let definition = groups[group]["description"]?["definition"], definition["state"] == .string("known"),
              let id = definition["value"]?.stringValue, actionCardDefinition(id),
              definitions.updateValue(id, forKey: key) == nil else {
            throw ActionContractError.invalid("definition order requires exactly one known deck definition per candidate")
        }
    }
    guard definitions.count == candidates.count else {
        throw ActionContractError.invalid("definition-normalized candidate missing a public deck reference")
    }
    return definitions
}

/// Snapshot-scoped canonical token encoding. The same token prefix can
/// describe another action on another revision, hence the identity envelope.
public struct ActionCodec: Sendable {
    public static let version = "action-prefix-v1"
    public let space: ActionSpace
    private let identity: [String: JSONValue]

    public init(_ decision: DecisionSnapshot) throws {
        guard let domain = decision.actions, !decision.ref.runID.isEmpty,
              (0...9_007_199_254_740_991).contains(decision.ref.revision),
              !decision.catalogID.isEmpty, !decision.publicationID.isEmpty else {
            throw ActionContractError.invalid("expected an active decision and its publication identity")
        }
        space = domain
        identity = [
            "codec": .string(Self.version),
            "decision": .object(["run_id": .string(decision.ref.runID), "revision": .number(Double(decision.ref.revision))]),
            "catalog_id": .string(decision.catalogID),
            "publication_id": .string(decision.publicationID),
        ]
    }

    public func encode(_ action: CompleteAction) -> JSONValue? {
        guard let tokens = space.tokens(for: action) else { return nil }
        var fields = identity
        fields["tokens"] = .array(tokens.map(\.json))
        return .object(fields)
    }

    public func decode(_ envelope: JSONValue) -> CompleteAction? {
        guard actionFields(envelope, ["codec", "decision", "catalog_id", "publication_id", "tokens"]),
              identity.allSatisfy({ key, value in envelope[key] == value }),
              let rows = envelope["tokens"]?.arrayValue,
              let prefix = try? rows.map(ActionToken.init(json:)),
              case .complete(let action) = space.inspect(prefix: prefix) else { return nil }
        return action
    }
}
