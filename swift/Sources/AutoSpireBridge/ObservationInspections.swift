import AutoSpireCore
import Foundation

private typealias Fields = ObservationFields

extension ObservationInput {
    func inspections(
        type: String, topBarBoss: JSONValue?, shopDisplay: [String: [Int: JSONValue]]?,
        bosses: [(subject: JSONValue, name: JSONValue)]
    ) throws -> JSONValue {
        if frame["potion_hover_tips"] != nil || wire["potion_hover_tips"] != nil
            || frame["choices"]?.arrayValue?.contains(where: { $0["potion_hover_tips"] != nil }) == true {
            throw ObservationProjectionError("potion offer hover belongs to its authoritative offer row")
        }
        let page = wire["event_page"]
        var details = [JSONValue]()
        func add(_ kind: String, title: JSONValue?, description: JSONValue? = nil) {
            appendDetail(.object(["kind": .string(kind)]), face: Fields.face(title, description), to: &details)
        }
        if let page {
            add("scene", title: page["title"], description: page["description"])
        } else if type == "event" {
            add("scene", title: frame["event_name"], description: frame["description"])
        }
        add("player", title: rawPlayer["name"])
        add("map", title: context["act_name"])
        for boss in bosses {
            appendDetail(boss.subject, face: Fields.face(boss.name), to: &details)
        }
        if let topBarBoss, let content = Fields.face(topBarBoss["title"], topBarBoss["description"])["value"] {
            details.append(tooltip(
                .object(["kind": .string("top_bar_boss")]), tips: [.object(["kind": .string("text"), "content": content])]
            ))
        }
        let relicDisplays = rawPlayer["relics"]?.arrayValue ?? []
        for (index, row) in (wire["relics"]?.arrayValue ?? []).enumerated() {
            let display = index < relicDisplays.count ? relicDisplays[index] : nil
            let title = try relicTitle(row, reward: false)
            if let title, let shown = Fields.nonNull(display?["name"]), shown != title {
                throw ObservationProjectionError("conflicting native relic inspection titles")
            }
            appendDetail(indexSubject("relic", index), face: Fields.face(title ?? display?["name"], display?["description"]), to: &details)
        }
        if type == "rewards" {
            for row in wire["rewards"]?.arrayValue ?? [] {
                let subject = try objectSubject(row)
                if let title = try relicTitle(row, reward: true) {
                    appendDetail(subject, face: Fields.face(title), to: &details)
                }
                if let batch = row["potion_hover_tips"] {
                    guard !publication.isRecovered, row["kind"] == .string("potion") else {
                        throw ObservationProjectionError("unbound native potion reward hover")
                    }
                    details.append(try potionTip(batch, subject: subject, definition: row["model_id"], surface: "reward"))
                }
            }
        }
        try addPotionInspections(type: type, details: &details)
        if let shopDisplay {
            for row in wire["choices"]?.arrayValue ?? [] {
                guard let kind = row["offer_kind"]?.stringValue, ["relic", "potion"].contains(kind),
                      let index = row["index"]?.intValue, let display = shopDisplay[kind]?[index] else { continue }
                let subject = try objectSubject(row)
                appendDisplayDetail(subject, display: display, to: &details)
                if let inspection = display["relic_inspection"] {
                    details.append(contentsOf: try shopRelic(row, inspection: inspection, subject: subject))
                }
            }
        }
        try addEnemyInspections(details: &details)
        try addOrbInspections(details: &details)
        let optionDisplay = type == "event" ? try Fields.indexed(frame["options"]?.arrayValue ?? []) : [:]
        for row in wire["choices"]?.arrayValue ?? [] {
            if let batch = row["potion_hover_tips"] {
                guard type == "shop", phase == "shop", context["room_type"] == .string("Shop"),
                      !publication.isRecovered, row["offer_kind"] == .string("potion"),
                      let i = row["index"]?.intValue, shopDisplay?["potion"]?[i]?["is_stocked"] == .bool(true) else {
                    throw ObservationProjectionError("unbound native potion shop hover")
                }
                details.append(try potionTip(batch, subject: objectSubject(row), definition: row["definition_id"], surface: "shop"))
            }
            if let batch = row["hover_tips"] {
                guard type == "event", row["enabled"] == .bool(true), row["action"] == .string("choose_option"),
                      row["argument"] == .string("option_index"),
                      let page, page["event_id"]?.stringValue?.isEmpty == false, page["event_id"] == row["event_id"],
                      row["event_id"] != .string("EVENT.THE_ARCHITECT"),
                      page["page_key"]?.stringValue?.isEmpty == false, page["page_key"] == row["page_key"],
                      row["page_key"] != .string("ABANDON_RUN_CONFIRMATION.header") else {
                    throw ObservationProjectionError("invalid native event option focus")
                }
                details.append(try tooltip(objectSubject(row), source: "event_option_focus",
                                           tips: nativeTips(batch), complete: batch["complete"]))
            }
            if row["lethal_warning"] != nil && type != "event" {
                throw ObservationProjectionError("event button warning outside event")
            }
            if Fields.nonNull(row["event_id"]) == nil { continue }
            let display = row["index"]?.intValue.flatMap { optionDisplay[$0] }
            if let key = Fields.nonNull(display?["text_key"]), key != row["option_key"] {
                throw ObservationProjectionError("event option identity does not match its display")
            }
            if let display, display["lethal_warning"] != row["lethal_warning"] {
                throw ObservationProjectionError("conflicting native event button warning")
            }
            let title = Fields.nonNull(row["title"]) ?? display?["title"]
            let description = Fields.nonNull(row["description"]) ?? display?["description"]
            let face = Fields.face(title, description)
            if let shared = face["value"], var text = shared["value"]?.objectValue,
               let option = row["option_key"]?.stringValue, eventEcho(option, field: "description") != nil,
               option.split(separator: ".").first.map({ row["event_id"] == .string("EVENT." + $0) }) == true {
                for field in ["title", "description"] {
                    if let pattern = eventEcho(option, field: field),
                       text[field]?["value"]?.arrayValue?.contains(where: {
                           $0["kind"] == .string("text") && $0["text"]?.stringValue?.range(of: pattern, options: .regularExpression) != nil
                       }) == true {
                        text[field] = Fields.absent
                    }
                }
                try appendDetail(objectSubject(row), face: Fields.known(Fields.inline(.object(text))), to: &details)
            } else {
                try appendDetail(objectSubject(row), face: face, to: &details)
            }
        }
        return details.isEmpty ? Fields.absent : Fields.known(.array(details))
    }

    private func addPotionInspections(type: String, details: inout [JSONValue]) throws {
        let displayed = try Fields.indexed(rawPlayer["potions"]?.arrayValue ?? [])
        if displayed.values.contains(where: { $0["holder_hover_tips"] != nil }) {
            throw ObservationProjectionError("potion hover tips belong to the authoritative holder row")
        }
        let holders = wire["potions"]?.arrayValue ?? []
        let battle = type == "combat" && phase == "combat_play" && wire["combat_pile_inspection"] == .string("available")
        let map = type == "map" && phase == "map_select" && context["room_type"] == .string("Map")
            && publication.legalActions.contains(where: { $0["command"]?["action"] == .string("select_map_node") })
        for (position, row) in holders.enumerated() {
            let display = row["index"]?.intValue.flatMap { displayed[$0] }
            if let display, display["slot"] != row["slot"] {
                throw ObservationProjectionError("potion display references a different slot")
            }
            let subject = try objectSubject(row)
            appendDisplayDetail(subject, display: display, to: &details)
            guard let batch = row["holder_hover_tips"] else { continue }
            guard battle || map, !publication.isRecovered, display != nil,
                  let slot = row["slot"]?.intValue, let capacity = rawPlayer["max_potion_count"]?.intValue,
                  slot >= 0, slot < capacity,
                  row["kind"]?.stringValue?.wholeMatch(of: /POTION\.[A-Z0-9_]+/) != nil,
                  !holders.enumerated().contains(where: { other in
                      other.offset != position && ["ref", "slot", "index"].contains { key in row[key] == other.element[key] }
                  })
            else { throw ObservationProjectionError("unbound native potion holder hover tips") }
            let tips = try nativeTips(batch)
            guard tips.allSatisfy({ $0["kind"] == .string("card") || $0["kind"] == .string("text") }) else {
                throw ObservationProjectionError("invalid native potion holder tip type")
            }
            details.append(tooltip(subject, source: "potion_holder_hover", tips: tips, complete: batch["complete"]))
        }
    }

    private func addEnemyInspections(details: inout [JSONValue]) throws {
        guard let enemies = wire["enemies"]?.arrayValue else { return }
        let displays = try Fields.indexed(frame["enemies"]?.arrayValue ?? [])
        var powerDisplays: [String: (owner: JSONValue, rows: [JSONValue]?)] = [
            "player": (.object(["kind": .string("player")]), frame["player_powers"]?.arrayValue),
        ]
        for (position, row) in enemies.enumerated() {
            let ref = try Fields.requiredString(row["ref"], "enemy reference")
            let display = row["index"]?.intValue.flatMap { displays[$0] }
            try appendDisplayDetail(objectSubject(row), display: display, to: &details)
            guard powerDisplays.updateValue((.object(["kind": .string("creature"), "key": .string(ref)]), display?["powers"]?.arrayValue),
                                            forKey: ref) == nil else {
                throw ObservationProjectionError("duplicate native enemy reference")
            }
            try addIntentInspections(row, position: position, details: &details)
        }
        let osty = frame["osty"]
        if let ref = osty?["ref"]?.stringValue,
           wire["pets"]?.arrayValue?.contains(where: { $0["ref"] == .string(ref) && $0["kind"] == .string("MONSTER.OSTY") }) == true {
            appendDisplayDetail(.object(["kind": .string("object"), "key": .string(ref)]), display: osty, to: &details)
        }
        var indices = [String: Int]()
        for power in wire["effects"]?.arrayValue ?? [] {
            guard let owner = power["owner"]?.stringValue, let source = powerDisplays[owner], let rows = source.rows else { continue }
            let index = indices[owner, default: 0]
            indices[owner] = index + 1
            if index < rows.count {
                appendDisplayDetail(.object(["kind": .string("power"), "owner": source.owner, "index": .number(Double(index))]),
                                    display: rows[index], to: &details)
            }
        }
    }

    private func addIntentInspections(_ enemy: JSONValue, position: Int, details: inout [JSONValue]) throws {
        let kinds: Set<String> = ["Attack", "Buff", "Debuff", "Defend", "Escape", "Heal", "Summon", "Sleep",
                                  "Stun", "StatusCard", "CardDebuff", "DeathBlow", "Unknown"]
        for (index, intent) in (enemy["intents"]?.arrayValue ?? []).enumerated() {
            guard let tip = intent["hover_tip"] else { continue }
            guard phase == "combat_play", !publication.isRecovered, enemy["index"]?.intValue == position,
                  let ref = enemy["ref"]?.stringValue, !ref.isEmpty else {
                throw ObservationProjectionError("unbound native intent hover")
            }
            let tips: [JSONValue]
            if tip["state"] == .string("none") {
                guard intent["type"] == .string("Hidden"), tip.objectValue?.count == 1 else {
                    throw ObservationProjectionError("invalid empty native intent hover")
                }
                tips = []
            } else {
                guard tip["state"] == .string("visible"), intent["type"]?.stringValue.map(kinds.contains) == true,
                      tip.objectValue?.count == 3, let text = try checkedTextTip(tip, detail: "invalid visible native intent hover")["value"]
                else { throw ObservationProjectionError("invalid visible native intent hover") }
                tips = [.object(["kind": .string("text"), "content": text])]
            }
            details.append(tooltip(.object(["kind": .string("intent"), "enemy": .string(ref), "index": .number(Double(index))]),
                                   source: "intent_hover", tips: tips))
        }
    }

    private func addOrbInspections(details: inout [JSONValue]) throws {
        let empty = "empty_orb_slot_hover_tip"
        func presentation(_ row: JSONValue) -> Bool { row["hover_tip"] != nil || row["numeric_labels"] != nil }
        if frame[empty] != nil || frame["orbs"]?.arrayValue?.contains(where: presentation) == true {
            throw ObservationProjectionError("orb presentation belongs to the authoritative combat publication")
        }
        let orbs = wire["orbs"]?.arrayValue ?? []
        if wire[empty] != nil || orbs.contains(where: presentation) {
            let handPeek = phase == "card_select" && wire["prompt"]?["kind"] == .string("card_select")
                && wire["prompt"]?["selection_ui"] == .string("hand") && wire["combat_pile_inspection"] == .string("available")
            guard activeCombat, phase == "combat_play" || handPeek, !publication.isRecovered,
                  wire["orbs"]?.arrayValue != nil, let capacity = wire["orb_slots"]?.intValue,
                  capacity >= orbs.count, wire[empty] == nil || capacity > orbs.count
            else { throw ObservationProjectionError("unbound native orb presentation") }
            let labels = ["ORB.LIGHTNING_ORB": "passive", "ORB.FROST_ORB": "passive", "ORB.GLASS_ORB": "passive",
                          "ORB.DARK_ORB": "passive_and_evoke", "ORB.PLASMA_ORB": "none"]
            var refs = Set<String>()
            for (index, row) in orbs.enumerated() {
                guard row["position"]?.intValue == index, let ref = row["ref"]?.stringValue,
                      !ref.isEmpty, refs.insert(ref).inserted else {
                    throw ObservationProjectionError("invalid native orb slot binding")
                }
                if presentation(row) {
                    guard let kind = row["kind"]?.stringValue, let label = labels[kind], row["numeric_labels"] == .string(label)
                    else { throw ObservationProjectionError("invalid native orb numeric labels") }
                }
            }
        }
        if !activeCombat { return }
        let displayed = try Fields.indexed(frame["orbs"]?.arrayValue ?? [])
        func addTip(_ subject: JSONValue, tip: JSONValue) throws {
            guard tip.objectValue?.count == 2,
                  let content = try checkedTextTip(tip, detail: "invalid native orb hover tip")["value"] else {
                throw ObservationProjectionError("invalid native orb hover tip")
            }
            details.append(tooltip(subject, source: "orb_hover", tips: [.object(["kind": .string("text"), "content": content])]))
        }
        for orb in orbs {
            guard let index = orb["position"]?.intValue else { throw ObservationProjectionError("missing orb position") }
            let subject = indexSubject("orb", index)
            if let tip = orb["hover_tip"] { try addTip(subject, tip: tip) }
            else { appendDisplayDetail(subject, display: displayed[index], to: &details) }
        }
        if let tip = wire[empty] { try addTip(.object(["kind": .string("resource"), "resource": .string("orb_slots")]), tip: tip) }
    }

    private func shopRelic(_ offer: JSONValue, inspection: JSONValue, subject: JSONValue) throws -> [JSONValue] {
        let allowed: Set<String> = ["offer_ref", "model_id", "visibility", "title", "description", "rarity", "tips"]
        let rarities: Set<String> = ["None", "Starter", "Common", "Uncommon", "Rare", "Shop", "Event", "Ancient"]
        let visibility = inspection["visibility"]?.stringValue
        guard let fields = inspection.objectValue, Set(fields.keys).isSubset(of: allowed),
              inspection["offer_ref"] == offer["ref"], inspection["model_id"] == offer["definition_id"],
              visibility.map({ ["visible", "locked", "undiscovered"].contains($0) }) == true,
              visibility == "visible" ? inspection["rarity"]?.stringValue.map(rarities.contains) == true
                : inspection["rarity"] == nil,
              visibility != "undiscovered" || inspection["tips"] == nil else {
            throw ObservationProjectionError("invalid native shop relic inspection")
        }
        for field in ["title", "description"] where fields[field] != nil && fields[field]?.stringValue == nil {
            throw ObservationProjectionError("invalid native shop relic inspection text")
        }
        var relic: [String: JSONValue] = [:]
        relic["visibility"] = inspection["visibility"]
        if visibility == "visible" { relic["rarity"] = inspection["rarity"] }
        let content = Fields.face(inspection["title"], inspection["description"])["value"] ?? emptyFace
        var facts: [JSONValue] = [
            .object(["kind": .string("detail"), "subject": subject, "content": content, "shop_relic": .object(relic)]),
        ]
        if let value = inspection["tips"] {
            guard let displayed = value.arrayValue else { throw ObservationProjectionError("invalid native shop relic tips") }
            let tips: [JSONValue] = try displayed.map { row in
                guard row.objectValue?.count == 2,
                      let content = try checkedTextTip(row, detail: "invalid native shop relic tip", requireWords: false)["value"] else {
                    throw ObservationProjectionError("invalid native shop relic tip")
                }
                return .object(["kind": .string("text"), "content": content])
            }
            facts.append(tooltip(subject, source: "shop_relic_preview", tips: tips))
        }
        return facts
    }

    private func relicTitle(_ row: JSONValue, reward: Bool) throws -> JSONValue? {
        guard let title = row["inspection_title"] else { return nil }
        guard title.objectValue?.count == 2, let key = title["key"]?.stringValue,
              let raw = title["text"], let text = raw.stringValue,
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !text.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 }),
              text != key, Fields.publicText(raw) != Fields.absent else {
            throw ObservationProjectionError("invalid native relic inspection title")
        }
        let wax = "TOY_BOX.waxRelicPrefix"
        let seaGlass = ["DEFECT", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT"].map { "SEA_GLASS.\($0).title" }
        let supported = reward ? row["kind"] == .string("relic") && key == wax
            && row["model_id"]?.stringValue?.wholeMatch(of: /RELIC\.[A-Z0-9_]+/) != nil
            : row["kind"] == .string("RELIC.SEA_GLASS") ? seaGlass.contains(key) : row["wax"] == .bool(true) && key == wax
        guard supported else { throw ObservationProjectionError("invalid native relic inspection title source") }
        return raw
    }

    private func potionTip(_ batch: JSONValue, subject: JSONValue, definition: JSONValue?, surface: String) throws -> JSONValue {
        guard let main = batch["items"]?.arrayValue?.first, main["kind"] == .string("potion"), main["model_id"] == definition,
              batch["complete"] != .bool(true) || main["title"]?.stringValue != nil else {
            throw ObservationProjectionError("unbound native potion \(surface) hover")
        }
        let tips = try nativeTips(batch)
        guard tips.dropFirst().allSatisfy({ $0["kind"] == .string("card") || $0["kind"] == .string("text") }) else {
            throw ObservationProjectionError("invalid native potion \(surface) extra tip")
        }
        return tooltip(subject, source: "potion_\(surface)_hover", tips: tips, complete: batch["complete"])
    }

    private func nativeTips(_ batch: JSONValue) throws -> [JSONValue] {
        guard batch.objectValue?.count == 2, let complete = batch["complete"]?.boolValue,
              let items = batch["items"]?.arrayValue else {
            throw ObservationProjectionError("invalid native event option focus or public tips")
        }
        return try items.map { row in
            guard let fields = row.objectValue, let kind = row["kind"]?.stringValue else {
                throw ObservationProjectionError("invalid native event option tip")
            }
            if kind == "card" {
                let allowed: Set<String> = ["kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost",
                                            "star_cost_kind", "star_cost", "keywords", "replay_count", "name", "description"]
                guard fields.count == 2, let card = row["card"], let keys = card.objectValue?.keys,
                      Set(keys).isSubset(of: allowed),
                      card["kind"]?.stringValue?.wholeMatch(of: /CARD\.[A-Z0-9_]+/) != nil,
                      ["name", "description"].allSatisfy({ field in
                          card[field] == .null ? !complete : card[field]?.stringValue?.contains("{") == false
                      }) else { throw ObservationProjectionError("invalid native event option card tip") }
                return .object(["kind": .string(kind), "card": try ObservationCards.detachedFacts(card)])
            }
            let model = kind == "potion" || kind == "relic"
            let allowed: Set<String> = model ? ["kind", "title", "description", "model_id"] : ["kind", "title", "description"]
            let definition = row["model_id"]
            let requiredPrefix = kind == "potion" ? "POTION." : "RELIC."
            guard model || kind == "text", Set(fields.keys).isSubset(of: allowed),
                  !model || (definition?.stringValue?.hasPrefix(requiredPrefix) == true
                    && definition?.stringValue?.dropFirst(requiredPrefix.count).wholeMatch(of: /[A-Z0-9_]+/) != nil),
                  !complete || row["description"] != nil, model || row["description"] != nil || row["title"] != nil else {
                throw ObservationProjectionError("invalid native event option text or object tip")
            }
            for field in ["title", "description"] where row[field] != nil {
                guard row[field]?.stringValue?.contains("{") == false else {
                    throw ObservationProjectionError("invalid native event option tip content")
                }
            }
            var details: [String: JSONValue] = [
                "kind": .string(kind), "content": Fields.face(row["title"], row["description"])["value"] ?? emptyFace,
            ]
            if let definition, model { details["definition"] = Fields.known(definition) }
            return .object(details)
        }
    }

    private func checkedTextTip(_ row: JSONValue, detail: String, requireWords: Bool = true) throws -> JSONValue {
        for field in ["title", "description"] {
            guard let text = row[field]?.stringValue,
                  !requireWords || !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  Fields.publicText(row[field]) != Fields.absent else {
                throw ObservationProjectionError(detail)
            }
        }
        return Fields.face(row["title"], row["description"])
    }

    private var emptyFace: JSONValue { Fields.inline(.object(["title": Fields.absent, "description": Fields.absent, "notes": Fields.absent])) }

    private func tooltip(_ subject: JSONValue, source: String? = nil, tips: [JSONValue], complete: JSONValue? = nil) -> JSONValue {
        var detail: [String: JSONValue] = ["kind": .string("tooltip"), "subject": subject, "tips": .array(tips)]
        detail["source"] = source.map(JSONValue.string)
        detail["complete"] = complete
        return .object(detail)
    }

    private func appendDetail(_ subject: JSONValue, face: JSONValue, to details: inout [JSONValue]) {
        if let content = face["value"] {
            details.append(.object(["kind": .string("detail"), "subject": subject, "content": content]))
        }
    }

    private func appendDisplayDetail(_ subject: JSONValue, display: JSONValue?, to details: inout [JSONValue]) {
        appendDetail(subject, face: Fields.face(display?["name"], display?["description"]), to: &details)
    }

    private func objectSubject(_ row: JSONValue) throws -> JSONValue {
        .object(["kind": .string("object"), "key": .string(try Fields.requiredString(row["ref"], "inspection reference"))])
    }

    private func indexSubject(_ kind: String, _ index: Int) -> JSONValue {
        .object(["kind": .string(kind), "index": .number(Double(index))])
    }
}
