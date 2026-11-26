import AutoSpireCore
import Foundation

private typealias Fields = ObservationFields

extension ObservationInput {
    func selectionInstruction(_ prompt: JSONValue, rows: [JSONValue], cards: ObservationCards) throws -> JSONValue {
        let hand = prompt["hand_instruction"], pile = prompt["combat_pile_instruction"]
        guard let instruction = hand ?? pile else { return Fields.absent }
        let isHand = hand != nil
        let zone = rows.first?["ref"]?.stringValue.flatMap { cards.rawRows[$0]?["zone"]?.stringValue }
        let concealedPile = zone == "offer" && publication.cardRefScope == "combat_decision_v1"
            && [.string("blocked"), .string("unknown")].contains(wire["combat_pile_inspection"])
        let combatZone = zone == "hand" || zone == "play" || (zone.map(ObservationCards.pileZones.contains) ?? false)
        guard !(isHand && pile != nil), prompt["kind"] == .string("card_select"),
              prompt["selection_ui"] == .string(isHand ? "hand" : "grid"),
              isHand ? zone == "hand" : (combatZone || concealedPile),
              rows.allSatisfy({ row in row["ref"]?.stringValue.flatMap { cards.rawRows[$0]?["zone"]?.stringValue } == zone }),
              ["enchantment_selection", "transform_source", "transform_previews"].allSatisfy({ prompt[$0] == nil }) else {
            throw ObservationProjectionError("native selection instruction disagrees with its current picker")
        }
        return try displayedText(instruction, detail: "invalid native selection instruction text")
    }

    func slyGoldCandidates(_ prompt: JSONValue, rows: [JSONValue], cards: ObservationCards) throws -> JSONValue {
        guard let raw = prompt["sly_gold_candidates"] else { return Fields.absent }
        guard let refs = raw.arrayValue, cards.combat != nil, prompt["kind"] == .string("card_select"),
              prompt["selection_ui"] == .string("hand"), prompt["selection_order_schema"] == .string("autospire-selection-order-v3"),
              ["enchantment_selection", "transform_source", "transform_previews"].allSatisfy({ prompt[$0] == nil }) else {
            throw ObservationProjectionError("native Sly gold highlights disagree with their current picker")
        }
        var next = 0
        for row in rows {
            guard let ref = row["ref"]?.stringValue, let card = cards.rawRows[ref], card["zone"] == .string("hand") else {
                throw ObservationProjectionError("native Sly gold picker has a non-hand candidate")
            }
            if next < refs.count && refs[next] == .string(ref) {
                guard card["sly_this_turn"] == .bool(true) else {
                    throw ObservationProjectionError("native Sly gold card has no published Sly state")
                }
                next += 1
            }
        }
        guard next == refs.count else { throw ObservationProjectionError("native Sly gold references are not in current candidate order") }
        return Fields.known(raw)
    }

    func enchantmentSelection(_ prompt: JSONValue, rows: [JSONValue], cards: ObservationCards) throws -> JSONValue {
        guard let raw = prompt["enchantment_selection"] else { return Fields.absent }
        let refs = try rows.map { try Fields.requiredString($0["ref"], "enchantment candidate") }
        guard prompt["kind"] == .string("card_select"), prompt["selection_ui"] == .string("grid"),
              prompt["selection_order_schema"] == .string("autospire-selection-order-v3"),
              prompt["max_select"] != .number(0), prompt["transform_source"] == nil, prompt["transform_previews"] == nil,
              refs.allSatisfy({ cards.rawRows[$0]?["zone"] == .string("deck") }) else {
            throw ObservationProjectionError("native deck enchantment does not match its current selection")
        }
        let confirmation = prompt["max_select"] == .number(1) ? "enchanted_card" : "selected_cards"
        let fields: Set<String> = ["source", "kind", "title", "description", "instruction", "confirmation", "previews"]
        guard raw["source"] == .string("native_deck_enchant_v1"),
              let keys = raw.objectValue?.keys, Set(keys).isSubset(of: fields),
              let kind = raw["kind"]?.stringValue, kind.wholeMatch(of: /ENCHANTMENT\.[A-Z0-9_]+/) != nil,
              raw["confirmation"] == .string(confirmation) else {
            throw ObservationProjectionError("invalid native deck enchantment selection")
        }
        for field in ["title", "description", "instruction"] {
            if let text = raw[field] { _ = try displayedText(text, detail: "invalid native deck enchantment text") }
        }
        var byRef = [String: JSONValue]()
        if let published = raw["previews"] {
            let allowed = Set(refs)
            guard confirmation == "enchanted_card", let previews = published.arrayValue, !previews.isEmpty else {
                throw ObservationProjectionError("invalid native deck enchantment previews")
            }
            for row in previews {
                let ref = try Fields.requiredString(row["ref"], "enchantment preview reference")
                guard allowed.contains(ref), byRef[ref] == nil, let keys = row.objectValue?.keys,
                      Set(keys).isSubset(of: ["ref", "card", "before"]),
                      let card = row["card"], let current = cards.rawRows[ref], card["upgrade"] == current["upgrade"],
                      card["kind"] == current["kind"],
                      !["name", "description"].contains(where: { card[$0]?.stringValue.map(hasTemplate) == true }) else {
                    throw ObservationProjectionError("native deck enchantment preview face disagrees with its current candidate")
                }
                let enchantment = try previewEnchantment(card["enchantment"], source: "deck enchantment")
                guard enchantment?["kind"] == raw["kind"],
                      enchantment?["status"]?.stringValue?.isEmpty == false,
                      enchantment?["description_key"]?.stringValue?.isEmpty == false else {
                    throw ObservationProjectionError("native deck enchantment preview does not show the pending enchantment")
                }
                if let title = Fields.nonNull(enchantment?["name"]) {
                    _ = try displayedText(title, detail: "invalid native deck enchantment name")
                }
                let before = row["before"]
                if let before {
                    guard let facts = before.objectValue, !facts.isEmpty, Set(facts.keys).isSubset(of: ["name", "description"]) else {
                        throw ObservationProjectionError("invalid native deck enchantment original face")
                    }
                    for value in facts.values {
                        _ = try displayedText(value, detail: "invalid native deck enchantment original face")
                    }
                }
                byRef[ref] = .object([
                    "card": .string(ref), "before": .object(["face": Fields.face(before?["name"], before?["description"])]),
                    "description": try ObservationCards.detachedFacts(card, enchantment: enchantment),
                ])
            }
        }
        let previews = raw["previews"] != nil ? Fields.known(.array(refs.compactMap { byRef[$0] }))
            : confirmation == "enchanted_card" ? Fields.absent : Fields.inapplicable
        return Fields.known(.object([
            "source": .string("native_deck_enchant_v1"), "definition": Fields.known(.string(kind)),
            "face": Fields.face(raw["title"], raw["description"]), "instruction": Fields.publicText(raw["instruction"]),
            "confirmation": .string(confirmation), "previews": previews,
        ]))
    }

    func transformPreviews(_ prompt: JSONValue, rows: [JSONValue], cards: ObservationCards) throws -> JSONValue? {
        guard let raw = prompt["transform_previews"], raw["source"] == .string("claws_confirm_preview_v1") else { return nil }
        guard let previews = raw["candidates"]?.arrayValue, previews.count == rows.count else {
            throw ObservationProjectionError("Claws previews do not cover the current candidates")
        }
        return try Fields.known(.array(zip(previews, rows).map { preview, row in
            let ref = try Fields.requiredString(preview["ref"], "Claws preview reference")
            guard preview["ref"] == row["ref"], cards.rawRows[ref]?["zone"] == .string("deck") else {
                throw ObservationProjectionError("Claws preview does not match a permanent deck candidate")
            }
            guard let card = preview["card"], card["kind"] == .string("CARD.MAUL") else {
                throw ObservationProjectionError("unexpected Claws preview card")
            }
            return .object(["card": .string(ref),
                            "description": try ObservationCards.detachedFacts(card, enchantment: previewEnchantment(card["enchantment"], source: "Claws"))])
        }))
    }

    private func previewEnchantment(_ raw: JSONValue?, source: String) throws -> JSONValue? {
        if raw == .null { return raw }
        guard let raw, let fields = raw.objectValue,
              Set(fields.keys).isSubset(of: ["kind", "amount", "status", "name", "description_key"]),
              raw["kind"]?.stringValue?.hasPrefix("ENCHANTMENT.") == true,
              raw["status"]?.stringValue != nil, raw["description_key"]?.stringValue != nil,
              raw["name"] == .null || raw["name"]?.stringValue != nil,
              raw["amount"] == .null || raw["amount"]?.intValue != nil else {
            throw ObservationProjectionError("invalid \(source) preview enchantment")
        }
        return raw
    }

    private func displayedText(_ raw: JSONValue, detail: String) throws -> JSONValue {
        guard let text = raw.stringValue, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !hasTemplate(text) else { throw ObservationProjectionError(detail) }
        return Fields.publicText(raw)
    }

    private func hasTemplate(_ text: String) -> Bool {
        text.range(of: #"\{[^}]+\}"#, options: .regularExpression) != nil
    }
}
