import AutoSpireCore
import Foundation

private typealias Fields = ObservationFields
typealias ObservationShopShelves = (slots: [String: JSONValue], display: [String: [Int: JSONValue]])

extension ObservationInput {
    func map() throws -> JSONValue {
        guard let rows = wire["map"]?.arrayValue, !rows.isEmpty else { return Fields.absent }
        guard let act = context["act"]?.intValue, (1...3).contains(act) else {
            throw ObservationProjectionError("invalid map act")
        }
        let icons: Set<String> = ["EVENT.NEOW", "EVENT.DARV", "EVENT.NONUPEIPE", "EVENT.OROBAS",
                                  "EVENT.PAEL", "EVENT.TANX", "EVENT.TEZCATARA", "EVENT.VAKUU"]
        var coordinates = [String: JSONValue]()
        var positions = Set<Int>()
        for entry in rows {
            let ref = try Fields.requiredString(entry["ref"], "map node reference")
            guard let row = entry["row"]?.intValue, let col = entry["col"]?.intValue,
                  (0..<18).contains(row), (0..<7).contains(col),
                  entry["children"]?.arrayValue != nil, entry["visited"]?.boolValue != nil,
                  entry["current"]?.boolValue != nil else {
                throw ObservationProjectionError("invalid map node, visibility or edge list")
            }
            guard coordinates[ref] == nil, positions.insert(row * 7 + col).inserted else {
                throw ObservationProjectionError("duplicate map node")
            }
            coordinates[ref] = .object(["row": .number(Double(row)), "col": .number(Double(col))])
        }
        var current = JSONValue.null
        var visited = [JSONValue]()
        var questMarkers = [JSONValue]()
        var markedRows = 0
        var hasAncientIcon = false
        let nodes: [JSONValue] = try rows.map { entry in
            guard let ref = entry["ref"]?.stringValue, let position = coordinates[ref],
                  let childRefs = entry["children"]?.arrayValue else {
                throw ObservationProjectionError("invalid map node")
            }
            if entry["visited"] == .bool(true) { visited.append(position) }
            if entry["current"] == .bool(true) {
                guard current == .null else { throw ObservationProjectionError("multiple current map coordinates") }
                current = position
            }
            if let marker = entry["quest_marker_visible"] {
                guard let visible = marker.boolValue else {
                    throw ObservationProjectionError("invalid map quest marker visibility")
                }
                markedRows += 1
                if visible { questMarkers.append(position) }
            }
            let children = try childRefs.map { raw in
                guard let ref = raw.stringValue, let child = coordinates[ref] else {
                    throw ObservationProjectionError("unknown map edge endpoint")
                }
                return child
            }
            let isBoss = entry["kind"] == .string("Boss")
            let encounter = Fields.nonNull(entry["encounter_id"]) == nil && !isBoss
                ? Fields.inapplicable : try Fields.string(entry["encounter_id"])
            var node: [String: JSONValue] = [
                "position": position, "kind": try Fields.string(entry["kind"]), "children": .array(children), "encounter": encounter,
            ]
            if let icon = entry["ancient_icon_id"] {
                guard !hasAncientIcon, entry["kind"] == .string("Ancient"), entry["row"] == .number(0),
                      let id = icon.stringValue, icons.contains(id) else {
                    throw ObservationProjectionError("invalid Ancient starting map icon")
                }
                node["ancient_icon_id"] = Fields.known(icon)
                hasAncientIcon = true
            } else if entry["kind"] == .string("Ancient") {
                node["ancient_icon_id"] = Fields.absent
            }
            return .object(node)
        }
        guard markedRows == 0 || markedRows == rows.count else {
            throw ObservationProjectionError("incomplete map quest marker publication")
        }
        return Fields.known(.object([
            "layout": Fields.inline(.object(["act": .number(Double(act)), "nodes": .array(nodes)])),
            "current": Fields.known(current), "visited": Fields.known(.array(visited)),
            "quest_markers": markedRows == 0 ? Fields.absent : Fields.known(.array(questMarkers)),
        ]))
    }

    func bossDetails(map: JSONValue, query: JSONValue?) throws -> [(subject: JSONValue, name: JSONValue)] {
        let primary = Fields.nonNull(context["boss"])
        let nodes = wire["map"]?.arrayValue ?? []
        func position(_ node: JSONValue?) -> Int? {
            guard let row = node?["row"]?.intValue, let col = node?["col"]?.intValue,
                  (0..<18).contains(row), (0..<7).contains(col) else { return nil }
            return row * 7 + col
        }
        func identity(_ mapNode: JSONValue) -> JSONValue? {
            mapNode["encounter_id"]?.stringValue?.split(separator: ".").last.map { .string(String($0)) }
        }
        if let query {
            let current = map["value"]?["current"]?["value"]
            let queried = query["current_coord"]
            let sameCurrent = current == .null || queried == .null
                ? current == queried : position(current) == position(queried)
            guard query["type"] == .string("map"), map["state"] == .string("known"), sameCurrent,
                  let queryRows = query["rows"]?.arrayValue, queryRows.allSatisfy({ $0.arrayValue != nil }),
                  ["act", "act_id", "floor", "room_type"].allSatisfy({ query["context"]?[$0] == context[$0] }),
                  primary == nil || query["boss"]?["id"] == primary?["id"],
                  Fields.nonNull(primary?["name"]) == nil || query["boss"]?["name"] == primary?["name"]
            else { throw ObservationProjectionError("map query disagrees with its decision") }

            var lookup = [Int: JSONValue]()
            var iconStart: JSONValue?
            for node in nodes {
                if let key = position(node) { lookup[key] = node }
                if node["ancient_icon_id"] != nil { iconStart = node }
            }
            let hasMarkers = map["value"]?["quest_markers"]?["state"] == .string("known")
            var checkedMarkers = Set<String>()
            func matchNode(_ row: JSONValue?) -> JSONValue? {
                guard let row, let coordinate = position(row), let node = lookup[coordinate],
                      row["type"] == node["kind"], row["quest_marker_visible"] == node["quest_marker_visible"],
                      row["ancient_icon_id"] == node["ancient_icon_id"] else { return nil }
                if hasMarkers, let ref = node["ref"]?.stringValue { checkedMarkers.insert(ref) }
                return node
            }
            for row in queryRows.flatMap({ $0.arrayValue ?? [] }) {
                guard let node = matchNode(row), row["visited"] == node["visited"], row["current"] == node["current"],
                      let children = row["children"]?.arrayValue else {
                    throw ObservationProjectionError("map query node disagrees with its decision")
                }
                let refs = children.map { child in position(child).flatMap { lookup[$0]?["ref"] } }
                guard refs.count == node["children"]?.arrayValue?.count, let expected = node["children"]?.arrayValue,
                      zip(refs, expected).allSatisfy({ $0 == $1 }) else {
                    throw ObservationProjectionError("map query edge disagrees with its decision")
                }
            }
            for field in ["boss", "second_boss"] {
                guard let boss = Fields.nonNull(query[field]) else { continue }
                guard let node = matchNode(boss), identity(node) == boss["id"] else {
                    throw ObservationProjectionError("map query boss disagrees with its decision")
                }
            }
            if hasMarkers || iconStart != nil || query["start"] != nil {
                guard let start = matchNode(query["start"]), iconStart == nil || iconStart == start else {
                    throw ObservationProjectionError("map query start disagrees with its decision")
                }
            }
            guard !hasMarkers || checkedMarkers.count == nodes.count else {
                throw ObservationProjectionError("map query quest marker coverage disagrees with its decision")
            }
        }
        let primaryNode = primary.flatMap { boss in
            guard let id = boss["id"] else { return nil as JSONValue? }
            return nodes.first(where: { identity($0) == id })
        }
        func detail(_ node: JSONValue?, name: JSONValue?) -> (JSONValue, JSONValue)? {
            guard let name = Fields.nonNull(name) else { return nil }
            if let row = node?["row"], let col = node?["col"] {
                return (.object(["kind": .string("map_node"), "position": .object(["row": row, "col": col])]), name)
            }
            return (.object(["kind": .string("map")]), name)
        }
        return [
            detail(Fields.nonNull(query?["boss"]) ?? primaryNode, name: Fields.nonNull(query?["boss"]?["name"]) ?? primary?["name"]),
            detail(query?["second_boss"], name: query?["second_boss"]?["name"]),
        ].compactMap { $0 }
    }

    func topBarFloor() throws -> JSONValue {
        if frame["top_bar_floor"] != nil {
            throw ObservationProjectionError("top-bar floor belongs to the authoritative publication")
        }
        guard let floor = wire["top_bar_floor"] else { return Fields.absent }
        let value = try Fields.int(floor)
        let room = context["room_type"]?.stringValue
        let inMap = phase == "map_select" && room == "Map"
        let inCombat = phase == "combat_play" && room.map { ["Monster", "Elite", "Boss"].contains($0) } == true
        guard let number = value["value"]?.intValue, number >= 0, inMap || inCombat else {
            throw ObservationProjectionError("invalid native top-bar floor")
        }
        return publication.isRecovered ? Fields.absent : value
    }

    func topBarBoss() throws -> JSONValue? {
        if frame["top_bar_boss"] != nil {
            throw ObservationProjectionError("top-bar boss belongs to the authoritative publication")
        }
        guard let boss = wire["top_bar_boss"] else { return nil }
        let glory: Set<String> = ["ENCOUNTER.AEONGLASS_BOSS", "ENCOUNTER.QUEEN_BOSS", "ENCOUNTER.TEST_SUBJECT_BOSS"]
        let allowed = glory.union([
            "ENCOUNTER.CEREMONIAL_BEAST_BOSS", "ENCOUNTER.THE_KIN_BOSS", "ENCOUNTER.VANTOM_BOSS",
            "ENCOUNTER.LAGAVULIN_MATRIARCH_BOSS", "ENCOUNTER.SOUL_FYSH_BOSS", "ENCOUNTER.WATERFALL_GIANT_BOSS",
            "ENCOUNTER.KAISER_CRAB_BOSS", "ENCOUNTER.KNOWLEDGE_DEMON_BOSS", "ENCOUNTER.THE_INSATIABLE_BOSS",
        ])
        guard phase == "map_select" || phase == "combat_play",
              let fields = boss.objectValue, Set(fields.keys).isSubset(of: ["icons", "title", "description"]),
              let rows = boss["icons"]?.arrayValue, rows.count <= 2,
              !rows.isEmpty || (phase == "combat_play" && context["room_type"] == .string("Boss")) else {
            throw ObservationProjectionError("invalid native top-bar boss icons")
        }
        let icons = Set(rows.compactMap(\.stringValue))
        guard icons.count == rows.count, icons.isSubset(of: icons.count == 2 ? glory : allowed) else {
            throw ObservationProjectionError("invalid native top-bar boss icons")
        }
        for field in ["title", "description"] {
            guard boss[field] != nil else { continue }
            guard !icons.isEmpty, let text = boss[field]?.stringValue, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  Fields.publicText(.string(text)) != Fields.absent else {
                throw ObservationProjectionError("invalid native top-bar boss tooltip")
            }
        }
        return publication.isRecovered ? nil : boss
    }

    func sceneFields(
        type: String, binding: BoundActions, cards: inout ObservationCards, shelves: ObservationShopShelves?
    ) throws -> [String: JSONValue] {
        let prompt = wire["prompt"]
        if type != "card_select" && ["enchantment_selection", "hand_instruction", "combat_pile_instruction", "sly_gold_candidates"].contains(where: { prompt?[$0] != nil }) {
            throw ObservationProjectionError("native selection information outside a card selection")
        }
        switch type {
        case "combat", "map":
            return [:]
        case "terminal":
            guard let victory = frame["victory"]?.boolValue else { throw ObservationProjectionError("missing terminal outcome") }
            return ["result": .string(victory ? "victory" : "defeat")]
        case "event":
            return try eventFields()
        case "shop", "rest":
            let entries = try Fields.references(binding.scene["entries"]?["value"]?.arrayValue ?? [], field: "key")
            let choices = try Fields.entries(wire["choices"]) { row in
                let ref = try Fields.requiredString(row["ref"], "choice reference")
                return type == "shop" ? try shopEntry(row, display: shelves?.display ?? [:], bound: entries[ref], cards: &cards)
                    : try restEntry(row, bound: entries[ref], cards: &cards)
            }
            return shelves.map { ["entries": choices, "slots": .object($0.slots)] } ?? ["entries": choices]
        case "rewards":
            return ["entries": try Fields.entries(wire["rewards"]) { try reward($0, cards: &cards, showDisplayText: true) }]
        case "treasure":
            let rows = wire["rewards"]?.arrayValue ?? []
            if frame["treasure_stage"] == .string("unopened") {
                guard rows.isEmpty else { throw ObservationProjectionError("unopened chest exposes relics") }
                return ["stage": .string("unopened")]
            }
            guard frame["treasure_stage"] == .string("revealed"), !rows.isEmpty,
                  rows.allSatisfy({ $0["kind"] == .string("relic") }) else {
                throw ObservationProjectionError("invalid chest reveal")
            }
            return ["stage": .string("revealed"), "relics": try .array(rows.map { try reward($0, cards: &cards) })]
        case "card_reward":
            guard let candidates = prompt?["candidates"]?.arrayValue, let alternatives = prompt?["alternatives"]?.arrayValue else {
                throw ObservationProjectionError("missing card reward candidates or alternatives")
            }
            let fromEvent = prompt?["from_event"]
            if let fromEvent {
                guard fromEvent.boolValue != nil, frame["from_event"] == nil || frame["from_event"] == fromEvent else {
                    throw ObservationProjectionError("event reward source disagrees with its display copy")
                }
            }
            let cardUses = try candidates.map { try cards.promptCard($0) }
            let alternativeRows = try alternatives.map { row -> JSONValue in
                guard let kind = row["kind"], let after = row["after_selected"] else {
                    throw ObservationProjectionError("missing card reward alternative")
                }
                return .object(["key": .string(try Fields.requiredString(row["ref"], "reward alternative")), "kind": kind, "after_selected": after])
            }
            return [
                "source": try Fields.string(prompt?["source"]), "from_event": try Fields.bool(fromEvent),
                "cards": .array(cardUses), "alternatives": .array(alternativeRows),
            ]
        case "card_select":
            guard let prompt, var selection = binding.scene["selection"]?.objectValue,
                  let candidates = selection["candidates"]?.arrayValue, candidates.count == binding.selectionRows.count,
                  zip(candidates, binding.selectionRows).allSatisfy({ ($0["key"] ?? $0["card"]?["key"]) == $1["ref"] })
            else {
                throw ObservationProjectionError("bound selection candidates disagree with published order")
            }
            let rows = binding.selectionRows
            selection["source"] = try Fields.string(prompt["source"])
            selection["candidates"] = try .array(rows.map { try cards.promptCard($0) })
            selection["instruction"] = try selectionInstruction(prompt, rows: rows, cards: cards)
            selection["sly_gold_candidates"] = try slyGoldCandidates(prompt, rows: rows, cards: cards)
            selection["enchantment"] = try enchantmentSelection(prompt, rows: rows, cards: cards)
            if let previews = try transformPreviews(prompt, rows: rows, cards: cards) {
                selection["transform_previews"] = previews
            }
            return ["selection": .object(selection)]
        case "bundle_select":
            guard let bundles = prompt?["candidates"]?.arrayValue else {
                throw ObservationProjectionError("missing bundle candidates")
            }
            let displayed = try Fields.indexed(frame["bundles"]?.arrayValue ?? [])
            let values: [JSONValue] = try bundles.map { bundle in
                let ref = try Fields.requiredString(bundle["ref"], "bundle reference")
                guard let keys = bundle["cards"]?.arrayValue else { throw ObservationProjectionError("missing bundle cards") }
                let displays = bundle["index"]?.intValue.flatMap { displayed[$0]?["cards"]?.arrayValue } ?? []
                let items = try keys.enumerated().map { index, key in
                    try cards.use(Fields.requiredString(key, "bundle card"), display: index < displays.count ? displays[index] : nil)
                }
                return .object(["key": .string(ref), "cards": .array(items)])
            }
            return ["source": try Fields.string(prompt?["source"]), "bundles": .array(values)]
        case "crystal":
            return try crystalFields()
        default:
            throw ObservationProjectionError("unhandled scene type: \(type)")
        }
    }

    private func reward(_ row: JSONValue, cards: inout ObservationCards, showDisplayText: Bool = false) throws -> JSONValue {
        let ref = try Fields.requiredString(row["ref"], "reward reference")
        let kind = try Fields.requiredString(row["kind"], "reward kind")
        var entry: [String: JSONValue] = ["key": .string(ref), "enabled": try Fields.bool(row["enabled"]), "kind": .string(kind)]
        if row["potion_hover_tips"] != nil && (!showDisplayText || kind != "potion") {
            throw ObservationProjectionError("potion reward tips belong to the displayed potion offer")
        }
        if let icon = row["icon_variant"], (!showDisplayText || kind != "card"
            || icon.stringValue.map({ ["standard", "uncommon", "rare"].contains($0) }) != true) {
            throw ObservationProjectionError("invalid native card reward icon")
        }
        if showDisplayText {
            if let text = row["display_text"],
               text.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != false {
                throw ObservationProjectionError("invalid native reward display text")
            }
            entry["display_text"] = Fields.publicText(row["display_text"])
        }
        switch kind {
        case "gold": entry["amount"] = try Fields.int(row["amount"])
        case "potion", "relic": entry["definition"] = try Fields.string(row["model_id"])
        case "special_card": entry["card"] = try cards.use(Fields.requiredString(row["card"], "reward card"))
        case "card": entry["icon_variant"] = try Fields.string(row["icon_variant"])
        case "card_removal": break
        default: throw ObservationProjectionError("unknown reward kind")
        }
        return .object(entry)
    }

    private func priced(_ row: JSONValue, stats: JSONValue?) throws -> [String: JSONValue] {
        let key = try Fields.requiredString(row["ref"], "priced entry reference")
        return [
            "key": .string(key), "enabled": try Fields.bool(row["enabled"]),
            "price": try Fields.int(row["price"], missing: Fields.inapplicable), "parameters": try Fields.parameters(stats, owner: key),
        ]
    }

    func shopShelves() throws -> ObservationShopShelves {
        var slots = [String: JSONValue]()
        var displays = [String: [Int: JSONValue]]()
        let room = context["room_type"]?.stringValue
        let fakeInventory = frame["shop_relic_inspection_source"] == .string("fake_merchant_inventory_v1")
        if frame["shop_relic_inspection_source"] != nil && !(fakeInventory && room == "Event" && phase == "shop" && !publication.isRecovered) {
            throw ObservationProjectionError("invalid native shop relic inspection source")
        }
        let rows = wire["choices"]?.arrayValue ?? []
        if let removal = rows.first(where: { $0["action"] == .string("remove_card") }), let used = removal["used"], let price = frame["card_removal_cost"],
           (used == .bool(true) ? price != .null : price != removal["price"]) {
            throw ObservationProjectionError("shop removal price disagrees with the authoritative service status")
        }
        for kind in ["card", "relic", "potion"] {
            let field = kind + "s"
            let offers = try Fields.indexed(rows.filter { $0["offer_kind"] == .string(kind) })
            for offer in offers.values {
                guard offer["action"] == .string("buy_\(kind)"), offer["argument"] == .string("\(kind)_index"),
                      let definition = offer["definition_id"]?.stringValue, definition.hasPrefix(kind.uppercased() + "."),
                      offer["kind"] == .string(definition) else {
                    throw ObservationProjectionError("shop offer has a mismatched identity")
                }
            }
            guard let shelf = frame[field] else {
                slots[field] = Fields.absent
                continue
            }
            guard let display = shelf.arrayValue else { throw ObservationProjectionError("invalid shop \(kind) shelf") }
            let indexed = try Fields.indexed(display)
            displays[kind] = indexed
            var projected = [JSONValue]()
            for index in indexed.keys.sorted() {
                guard let row = indexed[index] else { continue }
                let offer = offers[index]
                if row["potion_hover_tips"] != nil {
                    throw ObservationProjectionError("potion shop hover belongs to the authoritative shop choice")
                }
                guard row["is_stocked"] == .bool(offer != nil) else {
                    throw ObservationProjectionError("shop \(kind) slot stock disagrees with its offer")
                }
                if let offer, let cost = row["cost"], cost != offer["price"] {
                    throw ObservationProjectionError("shop \(kind) slot price disagrees with its offer")
                }
                if row["relic_inspection"] != nil && (kind != "relic" || offer == nil || (room != "Shop" && !fakeInventory)) {
                    throw ObservationProjectionError("relic inspection outside an occupied native merchant slot")
                }
                var slot: [String: JSONValue] = ["ordinal": .number(Double(index)), "stocked": .bool(offer != nil)]
                slot["entry"] = offer?["ref"]
                projected.append(.object(slot))
            }
            guard offers.keys.allSatisfy({ indexed[$0] != nil }) else {
                throw ObservationProjectionError("shop \(kind) offer has no published slot")
            }
            slots[field] = Fields.known(.array(projected))
        }
        return (slots, displays)
    }

    private func shopEntry(_ row: JSONValue, display: [String: [Int: JSONValue]], bound: JSONValue?, cards: inout ObservationCards) throws -> JSONValue {
        let ref = try Fields.requiredString(row["ref"], "shop entry reference")
        if row["action"] == .string("leave_room") {
            return .object(["key": .string(ref), "enabled": try Fields.bool(row["enabled"]), "kind": .string("exit")])
        }
        var fields = try priced(row, stats: row["stats"])
        switch row["offer_kind"]?.stringValue {
        case "card":
            let shown = row["index"]?.intValue.flatMap { display["card"]?[$0] }
            let card = try cards.use(Fields.requiredString(row["card"], "shop card"), display: shown)
            guard card["kind"] == .string("inline"), card["card"]?["description"]?["definition"]?["value"] == row["definition_id"] else {
                throw ObservationProjectionError("shop card does not match its offer definition")
            }
            fields["kind"] = .string("card")
            fields["card"] = card
            fields["on_sale"] = try Fields.bool(shown?["on_sale"])
        case "potion", "relic":
            fields["kind"] = row["offer_kind"]
            fields["definition"] = try Fields.string(row["definition_id"])
        case "service":
            fields["kind"] = .string("removal_service")
            if row["used"] == .bool(true) {
                fields["used"] = Fields.known(.bool(true))
                fields["price"] = Fields.inapplicable
            } else if row["used"] == nil && row["enabled"] == .bool(false) {
                fields["price"] = Fields.absent
            } else {
                if row["used"] == .bool(false) { fields["used"] = Fields.known(.bool(false)) }
                fields["card_argument"] = try deckArgument(row, bound: bound, cards: &cards)
            }
        default:
            throw ObservationProjectionError("unknown shop entry")
        }
        return .object(fields)
    }

    private func restEntry(_ row: JSONValue, bound: JSONValue?, cards: inout ObservationCards) throws -> JSONValue {
        if row["action"] == .string("leave_room") {
            return .object(["key": .string(try Fields.requiredString(row["ref"], "rest exit reference")),
                            "enabled": try Fields.bool(row["enabled"]), "kind": .string("exit")])
        }
        var fields = try priced(row, stats: row["stats"])
        let kind = try Fields.requiredString(row["kind"], "rest option")
        fields["kind"] = .string("rest_option")
        fields["option_kind"] = .string(kind)
        if kind == "COOK" || kind == "SMITH" {
            fields["card_argument"] = try deckArgument(row, bound: bound, cards: &cards)
        }
        return .object(fields)
    }

    private func deckArgument(_ row: JSONValue, bound: JSONValue?, cards: inout ObservationCards) throws -> JSONValue? {
        if row["enabled"] != .bool(false) && (row["card_argument"] == nil || bound?["card_argument"] == nil) {
            throw ObservationProjectionError("enabled entry has no bound CLI card argument")
        }
        guard let source = bound?["card_argument"] ?? row["card_argument"] else { return nil }
        guard let candidates = source["candidates"]?.arrayValue,
              Set(candidates.compactMap(\.stringValue)).count == candidates.count,
              let minimum = source["minimum"]?.intValue, minimum >= 1,
              let maximum = source["maximum"]?.intValue, maximum >= minimum, source["allow_repeated"] == .bool(false),
              let order = source["order"]?.stringValue,
              order == "unordered" || (order == "ordered" && row["kind"] == .string("COOK")) else {
            throw ObservationProjectionError("invalid public deck card argument")
        }
        let previews = try cards.deckArguments(candidates, showPreviews: row["kind"] == .string("SMITH"))
        var argument: [String: JSONValue] = [
            "candidates": .array(candidates), "minimum": .number(Double(minimum)), "maximum": .number(Double(maximum)),
            "allow_repeated": .bool(false), "order": .string(order), "previews": previews,
        ]
        if source["submission"] == .string("open_selection") { argument["submission"] = source["submission"] }
        return .object(argument)
    }

    private func eventFields() throws -> [String: JSONValue] {
        let rows = wire["choices"]?.arrayValue ?? []
        let current = wire["event_page"] ?? rows.first ?? .object([:])
        let language = wire["event_page"]?["language"]
        guard rows.allSatisfy({ $0["event_id"] == current["event_id"] && $0["page_key"] == current["page_key"] }) else {
            throw ObservationProjectionError("event option disagrees with current page")
        }
        let options = try Fields.entries(wire["choices"]) { row in
            if let warning = row["lethal_warning"],
               warning.boolValue == nil || row["action"] != .string("choose_option") || row["argument"] != .string("option_index")
                || row["page_key"] == .string("ABANDON_RUN_CONFIRMATION.header")
                || (warning == .bool(true) && row["enabled"] != .bool(true)) {
                throw ObservationProjectionError("invalid native event button warning")
            }
            let stats = try eventOptionStats(row)
            var fields = try priced(row, stats: stats)
            fields["option_identity"] = try Fields.string(row["option_key"])
            fields["lethal_warning"] = try Fields.bool(row["lethal_warning"])
            fields["subjects"] = Fields.absent
            return .object(fields)
        }
        return [
            "event": try Fields.string(current["event_id"]), "page": try Fields.string(current["page_key"]),
            "language": language == .string("") ? Fields.known(.string("")) : try Fields.string(language),
            "options": options,
        ]
    }

    private func eventOptionStats(_ choice: JSONValue) throws -> JSONValue? {
        guard let rows = choice["stats"] else { return nil }
        guard let stats = rows.arrayValue else { throw ObservationProjectionError("invalid event option parameters") }
        let controlFields: [String: Set<String>] = [
            "OROBAS.pages.INITIAL.options.ARCHAIC_TOOTH": ["StarterCard", "AncientCard"],
            "OROBAS.pages.INITIAL.options.TOUCH_OF_OROBAS": ["StarterRelic", "UpgradedRelic"],
            "DARV.pages.INITIAL.options.DUSTY_TOME": ["AncientCard"],
            "PAEL.pages.INITIAL.options.PAELS_TOOTH": ["CardTitles"],
        ]
        let option = choice["option_key"]?.stringValue ?? ""
        let event = choice["event_id"]?.stringValue ?? ""
        let authentic = option.split(separator: ".").first.map { event == "EVENT." + $0 } ?? false
        if !authentic { return rows }
        let controls = controlFields[option] ?? []
        return .array(stats.filter { stat in
            guard let producer = stat["namespace"]?.stringValue, let name = stat["field_key"]?.stringValue else { return true }
            if producer == "sts2.localization.option" && controls.contains(name) { return false }
            guard let text = stat["metadata"]?["text_value"]?.stringValue,
                  let expression = eventEcho(option, field: producer == "sts2.localization.option" ? "description"
                    : producer == "sts2.localization.option_title" ? "title" : "") else { return true }
            let names = event == "EVENT.WELCOME_TO_WONGOS" ? ["RandomRelic"] : ["Potion", "Rarity", "Type"]
            return !names.contains(name) || text.range(of: expression, options: .regularExpression) == nil
        })
    }

    func eventEcho(_ option: String, field: String) -> String? {
        switch (option, field) {
        case ("WELCOME_TO_WONGOS.pages.INITIAL.options.FEATURED_ITEM", "description"):
            return #"\b[A-Z][A-Z0-9_]*\.title\b"#
        case ("THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION", "title"):
            return #"\bPOTION_RARITY\.[A-Z_]+\b"#
        case ("THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION", "description"):
            return #"\b(?:[A-Z][A-Z0-9_]*\.title|(?:CARD_RARITY|CARD_TYPE)\.[A-Z_]+)\b"#
        default:
            return nil
        }
    }

    private func crystalFields() throws -> [String: JSONValue] {
        let context = frame["crystal_context"]
        guard context?["grid_width"] == .number(11), context?["grid_height"] == .number(11),
              let rows = frame["crystal_cells"]?.arrayValue, rows.count == 121 else {
            throw ObservationProjectionError("crystal board must have 121 cells")
        }
        let source = context?["cell_visibility_source"]
        let mask = source == .string("native_mask_border_clipped")
        guard mask || source == .string("fully_revealed_items") else {
            throw ObservationProjectionError("invalid crystal cell visibility source")
        }
        var coordinates = Set<Int>()
        let cells: [JSONValue] = try rows.map { row in
            guard let x = row["x"]?.intValue, let y = row["y"]?.intValue, (0..<11).contains(x), (0..<11).contains(y),
                  coordinates.insert(y * 11 + x).inserted, let hidden = row["hidden"]?.boolValue else {
                throw ObservationProjectionError("invalid or duplicate crystal coordinate")
            }
            var cell: [String: JSONValue] = ["x": .number(Double(x)), "y": .number(Double(y)),
                                          "visibility": .string(hidden ? "hidden" : "revealed")]
            let kind = Fields.nonNull(row["visible_item_kind"])
            if hidden {
                guard [kind, Fields.nonNull(row["visible_rarity"]), Fields.nonNull(row["visible_big_gold"])].allSatisfy({ $0 == nil }) else {
                    throw ObservationProjectionError("hidden crystal cell contains item attributes")
                }
            } else if kind == nil || (!mask && kind == .string("empty")) {
                cell["item"] = Fields.unknown
            } else {
                let name = try Fields.requiredString(kind, "crystal item kind")
                var item: [String: JSONValue] = ["kind": .string(name)]
                switch name {
                case "gold": item["big_gold"] = try Fields.bool(row["visible_big_gold"])
                case "potion", "card": item["rarity"] = try Fields.string(row["visible_rarity"])
                case "empty", "relic", "curse": break
                default: throw ObservationProjectionError("unknown crystal item kind")
                }
                cell["item"] = Fields.known(.object(item))
            }
            return .object(cell)
        }
        return ["grid_width": .number(11), "grid_height": .number(11),
                "divinations_remaining": try Fields.int(context?["divinations_remaining"]), "cells": .array(cells)]
    }
}
