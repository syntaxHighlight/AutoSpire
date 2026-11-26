import AutoSpireCore
import Foundation

public struct NativeMilestones: Equatable, Sendable {
    public let floorsByAct: [Int]
    public let bossesByAct: [Int]

    public var value: JSONValue {
        .object([
            "floors_by_act": .array(floorsByAct.map { .number(Double($0)) }),
            "bosses_by_act": .array(bossesByAct.map { .number(Double($0)) })
        ])
    }

    public init(floorsByAct: [Int], bossesByAct: [Int]) {
        self.floorsByAct = floorsByAct
        self.bossesByAct = bossesByAct
    }

    /// A measured nonzero step can credit a milestone only to the originating act.
    public init(value: JSONValue, beforeAct: Int, isTravel: Bool, beforeRoom: String?, afterAct: Int?) throws {
        guard (1...3).contains(beforeAct), value.hasWireFields("floors_by_act", "bosses_by_act") else {
            throw PublicationError.invalid("Invalid native execution progress")
        }
        func counts(_ key: String) throws -> [Int] {
            guard let rows = value[key]?.arrayValue, rows.count == 3 else {
                throw PublicationError.invalid("Invalid native execution progress")
            }
            return try rows.enumerated().map { index, row in
                guard let count = row.intValue, count == 0 || count == 1 && index == beforeAct - 1 else {
                    throw PublicationError.invalid("Invalid native execution progress")
                }
                return count
            }
        }

        let floors = try counts("floors_by_act")
        let bosses = try counts("bosses_by_act")
        let floor = floors[beforeAct - 1] != 0
        let boss = bosses[beforeAct - 1] != 0
        guard (!floor || isTravel && beforeAct == afterAct),
              (!boss || beforeRoom == "Boss" || floor) else {
            throw PublicationError.invalid("Native milestone disagrees with its execution")
        }
        self.init(floorsByAct: floors, bossesByAct: bosses)
    }
}

public enum NativeProgress: Equatable, Sendable {
    case unknown
    case known(NativeMilestones)

    public var value: JSONValue {
        switch self {
        case .unknown: .object(["state": .string("unknown")])
        case .known(let counts): .object(["state": .string("known"), "value": counts.value])
        }
    }

    init(owner: JSONValue, before: Publication, command: JSONValue, after: Publication) throws {
        guard let value = owner["execution_progress"] else {
            self = .unknown
            return
        }
        guard let act = before.frame["context"]?["act"]?.wireIndex,
              (1...3).contains(act) else { throw PublicationError.invalid("Invalid native progress act") }
        if value.intValue == 0 {
            self = .known(.init(floorsByAct: [0, 0, 0], bossesByAct: [0, 0, 0]))
            return
        }
        let counts = try NativeMilestones(
            value: value, beforeAct: act,
            isTravel: command["action"]?.stringValue == "select_map_node",
            beforeRoom: before.frame["context"]?["room_type"]?.stringValue,
            afterAct: after.frame["context"]?["act"]?.wireIndex
        )
        guard counts.floorsByAct.contains(1) || counts.bossesByAct.contains(1) else {
            throw PublicationError.invalid("Invalid empty native execution progress")
        }
        self = .known(counts)
    }
}

public enum DisclosureCoverage: String, Sendable {
    case notProvided = "not_provided"
    case partial
}

public struct ExecutionEvidence: Equatable, Sendable {
    public let progress: NativeProgress
    public let disclosures: [JSONValue]
    public let disclosureCoverage: DisclosureCoverage
    public let disclosureSources: [String]
    public let collectionIssues: [String]

    init(
        archiveProgress: NativeProgress, disclosures: [JSONValue], disclosureCoverage: DisclosureCoverage,
        disclosureSources: [String] = [], collectionIssues: [String] = []
    ) {
        progress = archiveProgress
        self.disclosures = disclosures
        self.disclosureCoverage = disclosureCoverage
        self.disclosureSources = disclosureSources
        self.collectionIssues = collectionIssues
    }

    public init(before: Publication, command: JSONValue, after: Publication, owner: JSONValue? = nil) throws {
        let owner = owner ?? after.frame
        progress = try NativeProgress(owner: owner, before: before, command: command, after: after)
        collectionIssues = after.collectionIssues
        if let batch = owner["disclosures"] {
            let decoder = DisclosureDecoder(before: before, command: command, after: after,
                                            completed: owner["completed"]?.boolValue != false)
            let decoded = try decoder.decode(batch)
            disclosures = decoded.records
            disclosureSources = decoded.sources
            disclosureCoverage = .partial
        } else {
            disclosures = []
            disclosureSources = []
            disclosureCoverage = .notProvided
        }
    }
}

private struct DecodedDisclosures {
    var records: [JSONValue]
    var sources: [String] = []
}

private struct DisclosureDecoder {
    let before: Publication
    let command: JSONValue
    let after: Publication
    let completed: Bool

    private var from: JSONValue? { before.frame["context"] }
    private var to: JSONValue? { after.frame["context"] }
    private var args: JSONValue? { command["args"] }
    private var action: String? { command["action"]?.stringValue }
    private var routes: [JSONValue] { before.legalActions.filter { $0["command"] == command } }
    private var isAction: Bool {
        command.hasWireFields("cmd", "action", "args") && command["cmd"]?.stringValue == "action"
    }

    func decode(_ batch: JSONValue) throws -> DecodedDisclosures {
        switch batch["scope"]?.stringValue {
        case "merchant_purchase_failure_v1":
            return .init(records: [try merchantFailure(batch)])
        case "card_cmd_preview_single_combat_v1", "card_cmd_preview_combat_v2":
            return try cardPreviews(batch)
        case "event_completion_page_v2":
            try requireCompleted()
            return .init(records: [try eventCompletion(batch)])
        case "wongo_downgrade_page_v1":
            try requireCompleted()
            let notice = try eventCompletion(batch, includesCard: true)
            guard batch["source"]?["event_id"]?.stringValue == "EVENT.WELCOME_TO_WONGOS",
                  batch["source"]?["page_key"]?.stringValue == "WELCOME_TO_WONGOS.pages.INITIAL.description",
                  batch["source"]?["option_key"]?.stringValue == "WELCOME_TO_WONGOS.pages.INITIAL.options.LEAVE",
                  notice["event_page"]?["page_key"]?.stringValue == "WELCOME_TO_WONGOS.pages.LEAVE.description",
                  from?["act"]?.intValue == 2, let actID = from?["act_id"]?.stringValue, visibleText(actID),
                  from?["act_id"] == to?["act_id"], from?["ascension"]?.wireIndex != nil,
                  after.frame["player"]?["hp"]?.intValue.map({ $0 > 0 }) == true,
                  sameMapNode(), let card = batch["card"], card["upgrade"]?.intValue == 0 else {
                throw PublicationError.invalid("Wongo downgrade does not match its direct Leave settlement")
            }
            return .init(records: [try disclosedCard(card), notice])
        case "whispering_earring_talk_v1":
            try requireCompleted()
            return .init(records: [try whisperingEarring(batch)])
        case "self_help_book_selection_completion_v1":
            try requireCompleted()
            return .init(records: [try bookCompletion(batch)])
        case "event_combat_completion_page_v1":
            try requireCompleted()
            return .init(records: [try dummyCompletion(batch)])
        case "event_combat_upgrade_previews_v1":
            try requireCompleted()
            return .init(records: try dummyUpgrades(batch))
        case "card_preview_and_event_combat_completion_v1", "event_combat_disclosures_v2":
            try requireCompleted()
            return try combinedDummy(batch)
        case "pandoras_box_cards_view_v1":
            try requireCompleted()
            return .init(records: [try pandorasBoxCards(batch)])
        case "card_cmd_transform_astrolabe_v1":
            return .init(records: try astrolabeTransforms(batch))
        default:
            throw PublicationError.invalid("Invalid sts2-cli disclosure batch")
        }
    }

    private func requireCompleted() throws {
        guard completed else { throw PublicationError.invalid("Disclosure requires a completed CLI step") }
    }

    private func merchantFailure(_ batch: JSONValue) throws -> JSONValue {
        guard batch.hasWireFields("scope", "shop_entry", "status"), let entry = batch["shop_entry"]?.nonemptyWireString,
              let status = batch["status"]?.stringValue, ["FailureForbidden", "FailureSpace"].contains(status),
              before.phase == "shop", after.phase == "shop", before.isDirectSuccessor(after),
              isAction, action == "buy_potion", args?.hasWireFields("potion_index") == true,
              let index = args?["potion_index"]?.wireIndex else {
            throw PublicationError.invalid("Invalid CLI merchant purchase failure or direct shop successor")
        }
        func sameSlot(_ row: JSONValue) -> Bool {
            row["action"]?.stringValue == "buy_potion" && row["argument"]?.stringValue == "potion_index" &&
                row["offer_kind"]?.stringValue == "potion" && row["index"]?.wireIndex == index
        }
        let offers = before.extensions["choices"]?.arrayValue?.filter(sameSlot)
        let remaining = after.extensions["choices"]?.arrayValue?.filter(sameSlot)
        guard let offer = offers?.first, offers?.count == 1, offer["ref"]?.stringValue == entry,
              offer["enabled"]?.boolValue == true, offer["definition_id"]?.nonemptyWireString != nil,
              let successor = remaining?.first, remaining?.count == 1, successor["ref"]?.stringValue == entry,
              offer["definition_id"] == successor["definition_id"], routes.count == 1,
              onlyReference(routes.first?["parameters"]?.arrayValue ?? [], role: "shop_entry") == entry else {
            throw PublicationError.invalid("Merchant decline does not match its purchase and remaining potion")
        }
        return .object(["kind": .string("merchant_purchase_failure"), "shop_entry": .string(entry), "status": .string(status)])
    }

    private func isBoundCardPlay() -> Bool {
        guard before.phase == "combat_play", before.isDirectSuccessor(after), isAction, action == "play_card",
              let args, let cardIndex = args["card_index"]?.wireIndex, routes.count == 1,
              let parameters = routes.first?["parameters"]?.arrayValue else { return false }
        let targeted = args.hasWireFields("card_index", "target_index") && args["target_index"]?.wireIndex != nil
        guard targeted || args.hasWireFields("card_index"),
              parameters.count == (targeted ? 2 : 1), let source = parameters.first,
              let reference = onlyReference([source], role: "source"),
              before.extensions["cards"]?.arrayValue?.contains(where: {
                  $0["ref"]?.stringValue == reference && $0["zone"]?.stringValue == "hand" &&
                      $0["index"]?.wireIndex == cardIndex && $0["can_play"]?.boolValue != false
              }) == true else { return false }
        if !targeted { return true }
        guard let target = parameters.last, let ref = onlyReference([target], role: "target") else { return false }
        return before.extensions["enemies"]?.arrayValue?.contains {
            $0["ref"]?.stringValue == ref && $0["index"]?.wireIndex == args["target_index"]?.wireIndex
        } == true
    }

    private func cardPreviews(_ batch: JSONValue) throws -> DecodedDisclosures {
        guard isBoundCardPlay() else {
            throw PublicationError.invalid("Card preview is not bound to a published combat action and direct successor")
        }
        if batch["scope"]?.stringValue == "card_cmd_preview_single_combat_v1" {
            guard batch.hasWireFields("scope", "cards"), let cards = batch["cards"]?.arrayValue,
                  (1...51).contains(cards.count) else { throw PublicationError.invalid("Invalid single combat preview") }
            return .init(records: try cards.map { try disclosedCard($0) })
        }
        guard batch.hasWireFields("scope", "before_revision", "after_revision", "args", "reveals"),
              let reveals = batch["reveals"]?.arrayValue, (1...51).contains(reveals.count),
              !before.isRecovered, batch["before_revision"]?.stringValue == before.revision,
              batch["after_revision"]?.stringValue == after.revision, batch["args"] == args,
              before.extensions["character"]?.nonemptyWireString != nil,
              ["act", "floor", "ascension"].allSatisfy({ from?[$0]?.wireIndex != nil && from?[$0] == to?[$0] }),
              from?["act_id"] == to?["act_id"] else {
            throw PublicationError.invalid("Ordered combat previews cross their paid action or run context")
        }
        var decoded = DecodedDisclosures(records: [])
        for reveal in reveals {
            guard reveal.hasWireFields("source", "card"), let source = reveal["source"]?.stringValue,
                  ["preview", "pile_add"].contains(source), let card = reveal["card"] else {
                throw PublicationError.invalid("Invalid combat card preview source")
            }
            decoded.records.append(try disclosedCard(card))
            decoded.sources.append(source)
        }
        guard decoded.sources.contains("pile_add") else {
            throw PublicationError.invalid("Ordered combat card preview lacks a pile-add display")
        }
        return decoded
    }

    private func completionPage(_ batch: JSONValue, extra: [String] = []) throws -> JSONValue {
        let keys = Set(["scope", "pages", "source", "before_revision", "after_revision"] + extra)
        guard let fields = batch.objectValue, Set(fields.keys) == keys,
              let pages = batch["pages"]?.arrayValue, pages.count == 1, let page = pages.first,
              page.hasWireFields("event_id", "page_key", "language", "description") ||
              page.hasWireFields("event_id", "page_key", "language", "description", "title") else {
            throw PublicationError.invalid("Invalid CLI completion disclosure")
        }
        return page
    }

    private func completionMapSuccessor(_ batch: JSONValue) -> Bool {
        !before.isRecovered && before.isDirectSuccessor(after) &&
            batch["before_revision"]?.stringValue == before.revision &&
            batch["after_revision"]?.stringValue == after.revision &&
            after.phase == "map_select" && after.extensions["event_page"] == nil && after.extensions["prompt"] == nil &&
            from?["room_type"]?.stringValue == "Event" && to?["room_type"]?.stringValue == "Map" &&
            ["act", "floor"].allSatisfy { from?[$0]?.wireIndex != nil && from?[$0] == to?[$0] } &&
            before.extensions["character"]?.nonemptyWireString != nil
    }

    private func publishedEventOption() -> JSONValue? {
        guard before.phase == "event_choice", let source = before.extensions["event_page"],
              isAction, action == "choose_option", args?.hasWireFields("option_index") == true,
              let index = args?["option_index"]?.wireIndex, let choices = before.extensions["choices"]?.arrayValue,
              routes.count == 1 else { return nil }
        let matching = choices.filter { $0["index"]?.wireIndex == index }
        guard matching.count == 1, let option = matching.first, option["enabled"]?.boolValue == true,
              let ref = option["ref"]?.nonemptyWireString, choices.filter({ $0["ref"]?.stringValue == ref }).count == 1,
              option["event_id"] == source["event_id"], option["page_key"] == source["page_key"],
              option["option_key"]?.nonemptyWireString != nil, option["kind"] == option["option_key"],
              option["action"]?.stringValue == action, option["argument"]?.stringValue == "option_index",
              onlyReference(routes.first?["parameters"]?.arrayValue ?? [], role: "choice") == ref else { return nil }
        return option
    }

    private func eventCompletion(_ batch: JSONValue, includesCard: Bool = false) throws -> JSONValue {
        let page = try completionPage(batch, extra: includesCard ? ["card"] : [])
        guard let source = before.extensions["event_page"], before.extensions["prompt"] == nil,
              completionMapSuccessor(batch), let option = publishedEventOption(), let origin = batch["source"],
              origin.hasWireFields("event_id", "page_key", "option_key", "option_ref", "option_index"),
              origin["event_id"] == source["event_id"], origin["page_key"] == source["page_key"],
              origin["option_key"] == option["option_key"], origin["option_ref"] == option["ref"],
              origin["option_index"] == option["index"],
              let eventID = page["event_id"]?.stringValue, let pageKey = page["page_key"]?.stringValue,
              let originKey = origin["page_key"]?.stringValue, let optionKey = origin["option_key"]?.stringValue,
              page["event_id"] == origin["event_id"], pageKey != originKey,
              boundCompletionKeys(event: eventID, origin: originKey, option: optionKey, page: pageKey),
              let language = page["language"]?.stringValue, ["en", "zh"].contains(language),
              page["language"] == source["language"],
              eventID == "EVENT.THE_LANTERN_KEY" ? page["title"] == nil :
                  page["title"] != nil && page["title"] == source["title"] else {
            throw PublicationError.invalid("Event completion disagrees with its published source and direct map successor")
        }
        return try notice(page)
    }

    private func boundCompletionKeys(event: String, origin: String, option: String, page: String) -> Bool {
        guard matches(event, #"^EVENT\.[A-Z][A-Z0-9_]*$"#) else { return false }
        let entry = String(event.dropFirst("EVENT.".count))
        let initial = entry + ".pages.INITIAL.description"
        switch entry {
        case "THE_LANTERN_KEY":
            return origin == initial && option == "THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY" &&
                page == "THE_LANTERN_KEY.pages.DONE.options.RETURN_THE_KEY.description"
        case "SUNKEN_TREASURY":
            return origin == initial && ["FIRST_CHEST", "SECOND_CHEST"].contains {
                option == "SUNKEN_TREASURY.pages.INITIAL.options." + $0 &&
                    page == "SUNKEN_TREASURY.pages." + $0 + ".description"
            }
        case "TRIAL":
            return origin == "TRIAL.trialFormat" && page == "TRIAL.trialResult" &&
                matches(option, #"^TRIAL\.pages\.(MERCHANT|NOBLE|NONDESCRIPT)\.options\.(GUILTY|INNOCENT)$"#)
        case "SLIPPERY_BRIDGE":
            return (origin == initial || matches(origin, #"^SLIPPERY_BRIDGE\.pages\.HOLD_ON_([0-6]|LOOP)\.description$"#)) &&
                option == "SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME" &&
                page == "SLIPPERY_BRIDGE.pages.OVERCOME.description"
        case "DARV", "NEOW", "NONUPEIPE", "OROBAS", "PAEL", "TANX", "TEZCATARA", "VAKUU",
             "FAKE_MERCHANT", "PUNCH_OFF", "THE_ARCHITECT", "BATTLEWORN_DUMMY":
            return false
        default:
            let prefix = entry + ".pages."
            let pagePattern = #"^[A-Z][A-Z0-9_]*\.pages\.[A-Z0-9_]+\.description$"#
            guard origin.hasPrefix(prefix), page.hasPrefix(prefix), matches(origin, pagePattern),
                  matches(page, pagePattern) else { return false }
            if option == "PROCEED" {
                return entry == "RELIC_TRADER" && origin == initial && page == "RELIC_TRADER.pages.DONE.description"
            }
            return option.hasPrefix(prefix) &&
                matches(option, #"^[A-Z][A-Z0-9_]*\.pages\.[A-Z0-9_]+\.options\.[A-Z0-9_]+$"#)
        }
    }

    private func notice(_ page: JSONValue) throws -> JSONValue {
        guard let eventID = page["event_id"]?.stringValue, let pageKey = page["page_key"]?.stringValue,
              let language = page["language"], language.stringValue != nil,
              let description = page["description"]?.stringValue, visibleText(description), pageKey != description
        else { throw PublicationError.invalid("Invalid completion visible text") }
        let title = page["title"]?.stringValue
        if page["title"] != nil {
            guard let title, visibleText(title), title != String(eventID.dropFirst("EVENT.".count)) + ".title" else {
                throw PublicationError.invalid("Invalid completion title")
            }
        }
        let content = try disclosureContent(title: title, description: description)
        guard content["value"]?["description"]?["value"]?.arrayValue?.isEmpty == false,
              title == nil || content["value"]?["title"]?["value"]?.arrayValue?.isEmpty == false
        else { throw PublicationError.invalid("Invalid CLI completion visible text") }
        return .object(["kind": .string("notice"), "content": content,
                        "event_page": .object(["event_id": .string(eventID), "page_key": .string(pageKey), "language": language])])
    }

    private func currentMapNode(_ scene: Publication) -> JSONValue? {
        let current = scene.extensions["map"]?.arrayValue?.filter { $0["current"]?.boolValue == true }
        guard current?.count == 1, let row = current?.first, row["ref"]?.nonemptyWireString != nil,
              row["row"]?.wireIndex != nil, row["col"]?.wireIndex != nil else { return nil }
        return row
    }

    private func sameMapNode() -> Bool {
        guard let previous = currentMapNode(before), let next = currentMapNode(after) else { return false }
        return ["ref", "row", "col"].allSatisfy { previous[$0] == next[$0] }
    }

    private func whisperingEarring(_ batch: JSONValue) throws -> JSONValue {
        let earring = "RELIC.WHISPERING_EARRING"
        guard batch.hasWireFields("scope", "source", "speaker", "loc_table", "loc_key", "language", "text"),
              batch["source"]?.stringValue == earring, batch["speaker"]?.stringValue == "player",
              batch["loc_table"]?.stringValue == "relics", let key = batch["loc_key"]?.stringValue,
              ["WHISPERING_EARRING.approval", "WHISPERING_EARRING.warning"].contains(key),
              let language = batch["language"]?.stringValue, ["en", "zh"].contains(language),
              let text = batch["text"]?.stringValue, visibleText(text), text != key,
              before.phase == "map_select", after.phase == "combat_play", before.isDirectSuccessor(after),
              isAction, action == "select_map_node", args?.hasWireFields("col", "row") == true,
              let col = args?["col"]?.wireIndex, let row = args?["row"]?.wireIndex,
              before.extensions["character"]?.nonemptyWireString != nil, to?["room_type"]?.stringValue == "Monster",
              after.frame["round"]?.intValue == 1, after.extensions["player_turn"]?.intValue == 1,
              after.frame["player"]?["hp"]?.intValue.map({ $0 > 0 }) == true,
              before.extensions["relics"]?.arrayValue?.contains(where: { $0["kind"]?.stringValue == earring }) == true,
              after.extensions["relics"]?.arrayValue?.contains(where: { $0["kind"]?.stringValue == earring }) == true,
              routes.count == 1, let ref = onlyReference(routes.first?["parameters"]?.arrayValue ?? [], role: "map_node")
        else { throw PublicationError.invalid("Whispering Earring lacks its direct first-turn combat entry") }
        func atDestination(_ node: JSONValue) -> Bool {
            node["ref"]?.stringValue == ref && node["kind"]?.stringValue == "Monster" &&
                node["row"]?.wireIndex == row && node["col"]?.wireIndex == col
        }
        guard before.extensions["map"]?.arrayValue?.contains(where: atDestination) == true,
              after.extensions["map"]?.arrayValue?.contains(where: {
                  $0["current"]?.boolValue == true && atDestination($0)
              }) == true else { throw PublicationError.invalid("Whispering Earring disagrees with the map destination") }
        let content = try disclosureContent(title: nil, description: text)
        guard content["value"]?["description"]?["value"]?.arrayValue?.isEmpty == false else {
            throw PublicationError.invalid("Invalid Whispering Earring visible text")
        }
        return .object(["kind": .string("dialogue"), "source": .string(earring), "speaker": .string("player"),
                        "loc_table": .string("relics"), "loc_key": .string(key), "language": .string(language), "content": content])
    }

    private func bookCompletion(_ batch: JSONValue) throws -> JSONValue {
        let page = try completionPage(batch)
        let prompt = before.extensions["prompt"]
        let origin = prompt?["event_origin"]
        let claim = batch["source"]
        let results = [
            "READ_THE_BACK": ("Attack", "ENCHANTMENT.SHARP"),
            "READ_PASSAGE": ("Skill", "ENCHANTMENT.NIMBLE"),
            "READ_ENTIRE_BOOK": ("Power", "ENCHANTMENT.SWIFT")
        ]
        let initial = "SELF_HELP_BOOK.pages.INITIAL.description"
        let optionPrefix = "SELF_HELP_BOOK.pages.INITIAL.options."
        guard before.phase == "card_select", before.extensions["event_page"] == nil,
              completionMapSuccessor(batch), sameMapNode(),
              origin?.hasWireFields("event_id", "page_key", "option_key", "language", "title") == true,
              origin?["event_id"]?.stringValue == "EVENT.SELF_HELP_BOOK", origin?["page_key"]?.stringValue == initial,
              let option = origin?["option_key"]?.stringValue, option.hasPrefix(optionPrefix),
              let result = results[String(option.dropFirst(optionPrefix.count))],
              let language = origin?["language"]?.stringValue, ["en", "zh"].contains(language),
              let title = origin?["title"]?.stringValue, visibleText(title),
              validGridPrompt(prompt, order: "unordered", minimum: 1, maximum: 1),
              prompt?["source"]?.stringValue == option, let candidates = prompt?["candidates"]?.arrayValue,
              candidates.count > 1, claim?.hasWireFields("event_id", "page_key", "option_key", "selected_ref") == true,
              ["event_id", "page_key", "option_key"].allSatisfy({ claim?[$0] == origin?[$0] }),
              let indices = submittedIndices(), indices.count == 1, let index = indices.first,
              candidates.indices.contains(index), let ref = candidates[index]["ref"]?.nonemptyWireString,
              candidates[index]["index"]?.wireIndex == index, claim?["selected_ref"]?.stringValue == ref,
              candidates.filter({ $0["ref"]?.stringValue == ref }).count == 1 else {
            throw PublicationError.invalid("Self Help Book disclosure lacks its native selection and direct successor")
        }
        func owns(_ row: JSONValue) -> Bool { row["zone"]?.stringValue == "deck" && row["ref"]?.stringValue == ref }
        let earlier = before.extensions["cards"]?.arrayValue?.filter(owns)
        let later = after.extensions["cards"]?.arrayValue?.filter(owns)
        guard earlier?.count == 1, let old = earlier?.first, later?.count == 1, let new = later?.first,
              old["card_type"]?.stringValue == result.0, old["enchantment"] == .null,
              old["kind"]?.stringValue?.hasPrefix("CARD.") == true, old["upgrade"]?.wireIndex != nil,
              old["kind"] == new["kind"], old["upgrade"] == new["upgrade"], new["card_type"]?.stringValue == result.0,
              new["enchantment"]?["kind"]?.stringValue == result.1, new["enchantment"]?["amount"]?.wireIndex == 2,
              page["event_id"] == origin?["event_id"], page["language"]?.stringValue == language,
              page["title"]?.stringValue == title,
              page["page_key"]?.stringValue == "SELF_HELP_BOOK.pages." + option.dropFirst(optionPrefix.count) + ".description"
        else { throw PublicationError.invalid("Self Help Book disclosure disagrees with deck enchantment or finished page") }
        return try notice(page)
    }

    private func validGridPrompt(_ prompt: JSONValue?, order: String, minimum: Int, maximum: Int) -> Bool {
        prompt?["kind"]?.stringValue == "card_select" &&
            prompt?["selection_order_schema"]?.stringValue == "autospire-selection-order-v3" &&
            prompt?["selection_order"]?.stringValue == order && prompt?["selection_ui"]?.stringValue == "grid" &&
            prompt?["allow_repeated"]?.boolValue == false && prompt?["parameter_role"]?.stringValue == "selected" &&
            prompt?["min_select"]?.wireIndex == minimum && prompt?["max_select"]?.wireIndex == maximum &&
            prompt?["cancelable"]?.boolValue == false
    }

    private func submittedIndices() -> [Int]? {
        guard isAction, action == "select_cards", args?.hasWireFields("indices") == true,
              let csv = args?["indices"]?.stringValue else { return nil }
        if csv.isEmpty { return [] }
        let pieces = csv.split(separator: ",", omittingEmptySubsequences: false)
        let indices = pieces.compactMap { Int($0) }
        guard indices.count == pieces.count, Set(indices).count == indices.count,
              indices.allSatisfy({ (0...Int(Int32.max)).contains($0) }),
              indices.map(String.init).joined(separator: ",") == csv else { return nil }
        return indices
    }

    private func dummySource() -> (origin: JSONValue, encounter: String, selection: Bool)? {
        let dummy = "EVENT.BATTLEWORN_DUMMY"
        let actions: [String: Set<String>] = [
            "combat_play": ["play_card", "end_turn", "use_potion"],
            "reward_screen": ["take_reward", "leave_rewards"], "card_select": ["select_cards"],
            "card_reward": ["select_card_reward", "select_reward_alternative"], "bundle_select": ["select_bundle"]
        ]
        guard let origin = before.extensions["event_combat_origin"],
              origin.hasWireFields("event_id", "encounter_id"), origin["event_id"]?.stringValue == dummy,
              let encounter = origin["encounter_id"]?.stringValue,
              matches(encounter, #"^ENCOUNTER\.BATTLEWORN_DUMMY_EVENT_V[123]_ENCOUNTER$"#),
              !before.isRecovered, before.isDirectSuccessor(after), isAction, let action,
              actions[before.phase]?.contains(action) == true,
              ["floor", "act"].allSatisfy({ from?[$0]?.wireIndex != nil && from?[$0] == to?[$0] }),
              from?["act_id"] == to?["act_id"], before.extensions["character"]?.nonemptyWireString != nil,
              sameMapNode(), before.extensions["event_page"] == nil, after.extensions["event_page"] == nil,
              after.extensions["prompt"] == nil, after.frame["player"]?["hp"]?.intValue.map({ $0 > 0 }) == true
        else { return nil }
        var selection = false
        if before.phase == "card_select", let prompt = before.extensions["prompt"], let indices = submittedIndices(),
           prompt["kind"]?.stringValue == "card_select", prompt["allow_repeated"]?.boolValue == false,
           let order = prompt["selection_order"]?.stringValue, ["ordered", "unordered"].contains(order),
           let min = prompt["min_select"]?.wireIndex, let max = prompt["max_select"]?.wireIndex,
           let candidates = prompt["candidates"]?.arrayValue {
            selection = indices.count <= max && (indices.count >= min || indices.isEmpty && prompt["cancelable"]?.boolValue == true)
                && indices.enumerated().allSatisfy { offset, index in
                    candidates.indices.contains(index) && candidates[index]["index"]?.wireIndex == index &&
                        (order == "ordered" || offset == 0 || indices[offset - 1] < index)
                }
        }
        return routes.count == 1 || selection ? (origin, encounter, selection) : nil
    }

    private func matchesCommandReceipt(_ batch: JSONValue) -> Bool {
        batch["before_revision"]?.stringValue == before.revision && batch["after_revision"]?.stringValue == after.revision &&
            batch["command"] == command
    }

    private func dummyCompletion(_ batch: JSONValue) throws -> JSONValue {
        let page = try completionPage(batch, extra: ["command"])
        let outcomes = ["victory": "BATTLEWORN_DUMMY.pages.VICTORY.description",
                        "timeout": "BATTLEWORN_DUMMY.pages.DEFEAT.description"]
        guard let boundary = dummySource(), matchesCommandReceipt(batch),
              let source = batch["source"], source.hasWireFields("event_id", "encounter_id", "result"),
              source["event_id"] == boundary.origin["event_id"], source["encounter_id"]?.stringValue == boundary.encounter,
              let result = source["result"]?.stringValue, let pageKey = outcomes[result],
              page["event_id"] == source["event_id"], page["page_key"]?.stringValue == pageKey,
              let language = page["language"]?.stringValue, ["en", "zh"].contains(language), page["title"] != nil else {
            throw PublicationError.invalid("Battleworn Dummy completion disagrees with its bound combat and overlay")
        }
        let eligible = from?["room_type"]?.stringValue == "Monster" ? ["combat_play", "card_select"].contains(before.phase) :
            from?["room_type"]?.stringValue == "Event" && result == "victory" &&
                ["reward_screen", "card_reward", "card_select", "bundle_select"].contains(before.phase)
        guard eligible, after.phase == "map_select", to?["room_type"]?.stringValue == "Map",
              after.extensions["event_combat_origin"] == nil else {
            throw PublicationError.invalid("Battleworn Dummy completion lacks an eligible direct successor")
        }
        return try notice(page)
    }

    private func dummyUpgrades(_ batch: JSONValue) throws -> [JSONValue] {
        guard batch.hasWireFields("scope", "command", "source", "cards", "before_revision", "after_revision"),
              let cards = batch["cards"]?.arrayValue, (1...2).contains(cards.count),
              let boundary = dummySource(), matchesCommandReceipt(batch),
              boundary.encounter == "ENCOUNTER.BATTLEWORN_DUMMY_EVENT_V2_ENCOUNTER",
              boundary.origin == batch["source"], from?["room_type"]?.stringValue == "Monster" else {
            throw PublicationError.invalid("Battleworn Dummy upgrades are not bound to a second-setting action")
        }
        let eligible = before.phase == "card_select" ? boundary.selection :
            before.phase == "combat_play" && (action != "play_card" || isBoundCardPlay())
        let linked = after.phase == "map_select"
            ? to?["room_type"]?.stringValue == "Map" && after.extensions["event_combat_origin"] == nil
            : after.phase == "reward_screen" && to?["room_type"]?.stringValue == "Event" &&
                after.extensions["rewards"]?.arrayValue != nil && after.extensions["event_combat_origin"] == boundary.origin
        guard eligible, linked else { throw PublicationError.invalid("Battleworn Dummy upgrades lack their direct successor") }
        return try cards.map { card in
            guard let count = card["upgrade"]?.wireIndex, count > 0 else {
                throw PublicationError.invalid("Invalid Battleworn Dummy upgraded card face")
            }
            return try disclosedCard(card)
        }
    }

    private func combinedDummy(_ batch: JSONValue) throws -> DecodedDisclosures {
        guard batch.hasWireFields("scope", "batches"), let batches = batch["batches"]?.arrayValue,
              (2...3).contains(batches.count) else { throw PublicationError.invalid("Invalid combined combat disclosure") }
        let previewKinds = ["card_cmd_preview_combat_v2", "card_cmd_preview_single_combat_v1"]
        let mayHavePreview = previewKinds.contains(batches[0]["scope"]?.stringValue ?? "")
        if batch["scope"]?.stringValue == "card_preview_and_event_combat_completion_v1" {
            guard batches.count == 2, mayHavePreview,
                  batches[1]["scope"]?.stringValue == "event_combat_completion_page_v1" else {
                throw PublicationError.invalid("Invalid combined combat preview and completion")
            }
            var preview = try cardPreviews(batches[0])
            preview.records.append(try dummyCompletion(batches[1]))
            return preview
        }
        let upgrade = batches[mayHavePreview ? 1 : 0]
        let hasCompletion = !mayHavePreview || batches.count == 3
        let completion = hasCompletion ? batches.last : nil
        guard upgrade["scope"]?.stringValue == "event_combat_upgrade_previews_v1",
              mayHavePreview || batches.count == 2 else { throw PublicationError.invalid("Invalid combined combat upgrades") }
        var result = mayHavePreview ? try cardPreviews(batches[0]) : DecodedDisclosures(records: [])
        result.records.append(contentsOf: try dummyUpgrades(upgrade))
        if let completion {
            guard completion["scope"]?.stringValue == "event_combat_completion_page_v1",
                  completion["source"]?["result"]?.stringValue == "victory" else {
                throw PublicationError.invalid("Invalid combined combat victory")
            }
            result.records.append(try dummyCompletion(completion))
        }
        return result
    }

    private func boundDarvOption(_ suffix: String) -> Bool {
        let source = before.extensions["event_page"]
        return source?["event_id"]?.stringValue == "EVENT.DARV" &&
            source?["page_key"]?.stringValue == "DARV.pages.INITIAL.description" &&
            publishedEventOption()?["option_key"]?.stringValue == "DARV.pages.INITIAL.options." + suffix
    }

    private func pandorasBoxCards(_ batch: JSONValue) throws -> JSONValue {
        let relic = "RELIC.PANDORAS_BOX"
        let source = batch["source"]
        func owns(_ row: JSONValue) -> Bool { row["kind"]?.stringValue == relic }
        guard batch.hasWireFields("scope", "command", "source", "cards", "before_revision", "after_revision"),
              source?.hasWireFields("event_id", "option_key", "relic_id") == true,
              source?["event_id"]?.stringValue == "EVENT.DARV", source?["relic_id"]?.stringValue == relic,
              source?["option_key"]?.stringValue == "DARV.pages.INITIAL.options.PANDORAS_BOX",
              let cards = batch["cards"]?.arrayValue, !cards.isEmpty, boundDarvOption("PANDORAS_BOX"),
              matchesCommandReceipt(batch), completionMapSuccessor(batch), before.extensions["prompt"] == nil,
              let act = from?["act"]?.wireIndex, [2, 3].contains(act), from?["act_id"] == to?["act_id"],
              let language = before.extensions["event_page"]?["language"]?.stringValue, ["en", "zh"].contains(language),
              sameMapNode(), before.extensions["relics"]?.arrayValue?.contains(where: owns) == false,
              after.extensions["relics"]?.arrayValue?.contains(where: owns) == true else {
            throw PublicationError.invalid("Pandora’s Box result page does not match the direct Darv option and acquisition")
        }
        return .object(["kind": .string("card_result_batch"), "source": .string(relic),
                        "cards": .array(try cards.map(pandoraFace))])
    }

    private func astrolabeTransforms(_ batch: JSONValue) throws -> [JSONValue] {
        guard batch.hasWireFields("scope", "pairs"), let pairs = batch["pairs"]?.arrayValue,
              (1...3).contains(pairs.count), before.isDirectSuccessor(after), after.phase == "map_select",
              let priorCards = before.extensions["cards"]?.arrayValue, let nextCards = after.extensions["cards"]?.arrayValue
        else { throw PublicationError.invalid("Astrolabe disclosure lacks its deck or direct map successor") }
        let deck = priorCards.filter { $0["zone"]?.stringValue == "deck" }
        var selected: [String]
        if boundDarvOption("ASTROLABE") {
            guard deck.allSatisfy({ $0["card_type"]?.stringValue != nil && $0["keywords"]?.arrayValue != nil }) else {
                throw PublicationError.invalid("Astrolabe requires the published deck types and keywords")
            }
            selected = deck.filter {
                $0["card_type"]?.stringValue != "Quest" && $0["keywords"]?.arrayValue?.contains(.string("Eternal")) == false
            }.compactMap { $0["ref"]?.nonemptyWireString }
        } else {
            let prompt = before.extensions["prompt"]
            guard before.phase == "card_select", validGridPrompt(prompt, order: "ordered", minimum: 3, maximum: 3),
                  prompt?["source"]?.stringValue == "DARV.pages.INITIAL.options.ASTROLABE",
                  prompt?["transform_source"]?.stringValue == "RELIC.ASTROLABE",
                  let candidates = prompt?["candidates"]?.arrayValue, candidates.count > 3,
                  let indices = submittedIndices(), indices.count == 3 else {
                throw PublicationError.invalid("Astrolabe is not bound to a direct Darv transform selection")
            }
            selected = try indices.map { index in
                guard candidates.indices.contains(index), candidates[index]["index"]?.wireIndex == index,
                      let ref = candidates[index]["ref"]?.nonemptyWireString else {
                    throw PublicationError.invalid("Invalid Astrolabe candidate index")
                }
                return ref
            }
        }
        guard selected.count == pairs.count, Set(selected).count == selected.count else {
            throw PublicationError.invalid("Astrolabe disclosure differs from the number of selected cards")
        }
        var oldByRef = [String: JSONValue]()
        for card in deck {
            guard let reference = card["ref"]?.nonemptyWireString, oldByRef.updateValue(card, forKey: reference) == nil
            else { throw PublicationError.invalid("Invalid prior Astrolabe deck identity") }
        }
        var nextRefs = Set<String>()
        var additions = [JSONValue]()
        for card in nextCards where card["zone"]?.stringValue == "deck" {
            guard let reference = card["ref"]?.nonemptyWireString, nextRefs.insert(reference).inserted
            else { throw PublicationError.invalid("Invalid successor Astrolabe deck identity") }
            if oldByRef[reference] == nil { additions.append(card) }
        }
        func matchesCard(_ row: JSONValue, _ face: JSONValue) -> Bool {
            ["kind", "card_type", "upgrade"].allSatisfy { row[$0] == face[$0] }
        }
        var next = 0
        return try zip(pairs, selected).map { pair, reference in
            guard pair.hasWireFields("original_ref", "original", "replacement"),
                  pair["original_ref"]?.stringValue == reference, let original = pair["original"],
                  let replacement = pair["replacement"], let old = oldByRef[reference], matchesCard(old, original),
                  original["card_type"]?.stringValue != "Quest",
                  original["keywords"]?.arrayValue?.contains(.string("Eternal")) == false,
                  !nextRefs.contains(reference) else {
                throw PublicationError.invalid("Astrolabe disclosure differs from the selected deck card")
            }
            while next < additions.count, !matchesCard(additions[next], replacement) { next += 1 }
            guard next < additions.count else {
                throw PublicationError.invalid("Astrolabe replacements disagree with successor deck order")
            }
            next += 1
            return try disclosedCard(replacement, original: original, reference: reference)
        }
    }
}

func visibleText(_ text: String) -> Bool {
    !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
        !text.unicodeScalars.contains { scalar in
            (scalar.value <= 0x1F && ![0x09, 0x0A, 0x0D].contains(scalar.value)) || scalar.value == 0x7F
        }
}

func matches(_ text: String, _ pattern: String) -> Bool {
    text.range(of: pattern, options: .regularExpression) != nil
}
