import AutoSpireCore

private let cardFields: Set<String> = [
    "kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost", "star_cost_kind", "star_cost",
    "keywords", "replay_count", "name", "description"
]

private func checkedCardFace(_ card: JSONValue, enchantment: JSONValue? = nil) throws -> JSONValue {
    guard let fields = card.objectValue, Set(fields.keys) == cardFields else {
        throw PublicationError.invalid("Invalid sts2-cli disclosed card face")
    }
    return try ObservationCards.detachedFacts(card, enchantment: enchantment)
}

func disclosedCard(_ card: JSONValue, original: JSONValue? = nil, reference: String? = nil) throws -> JSONValue {
    var result: [String: JSONValue] = [
        "kind": .string("card_result"), "before": ObservationFields.absent,
        "after": ObservationFields.known(try checkedCardFace(card)), "content": ObservationFields.absent
    ]
    if let original { result["before"] = ObservationFields.known(try checkedCardFace(original)) }
    if let reference { result["original_ref"] = .string(reference) }
    return .object(result)
}

func disclosureContent(title: String?, description: String) throws -> JSONValue {
    let face = ObservationFields.face(title.map(JSONValue.string), .string(description))
    guard let content = face["value"] else { throw PublicationError.invalid("Disclosure has no public face") }
    return content
}

func pandoraFace(_ card: JSONValue) throws -> JSONValue {
    guard var current = card.objectValue else { throw PublicationError.invalid("Invalid Pandora’s Box card") }
    let base = current.removeValue(forKey: "unupgraded_preview")
    let upgraded = current.removeValue(forKey: "upgrade_preview")
    let projected = try pandoraDetachedFace(.object(current))
    guard var result = projected.objectValue, let level = projected["upgrade"]?["value"]?.intValue else {
        throw PublicationError.invalid("Invalid Pandora’s Box card upgrade")
    }
    var comparisons: [JSONValue] = []
    for (variant, candidate, expected) in [("base", base, 0), ("upgrade", upgraded, level + 1)] {
        guard let candidate else { continue }
        let face = try pandoraDetachedFace(candidate)
        guard expected != level, face["definition"] == projected["definition"],
              face["upgrade"]?["value"]?.intValue == expected else {
            throw PublicationError.invalid("Pandora’s Box comparison disagrees with its actual result card")
        }
        comparisons.append(.object([
            "variant": .string(variant), "certainty": .string("exact_preview"), "card": face,
            "tips": ObservationFields.absent
        ]))
    }
    result["views"] = comparisons.isEmpty ? ObservationFields.absent : ObservationFields.known(.array(comparisons))
    return .object(result)
}

private func pandoraDetachedFace(_ card: JSONValue) throws -> JSONValue {
    guard var mapped = card.objectValue else { throw PublicationError.invalid("Invalid Pandora’s Box card") }
    guard let enchantment = mapped.removeValue(forKey: "enchantment") else {
        return try checkedCardFace(card, enchantment: .null)
    }
    guard enchantment.hasWireFields("kind", "amount", "status", "description_key", "name"),
          let kind = enchantment["kind"]?.stringValue, matches(kind, #"^ENCHANTMENT\.[A-Z0-9_]+$"#),
          enchantment["amount"] == .null || enchantment["amount"]?.intValue != nil,
          let status = enchantment["status"]?.stringValue, visibleText(status),
          let key = enchantment["description_key"]?.stringValue, visibleText(key),
          enchantment["name"] == .null || enchantment["name"]?.stringValue.map({
              visibleText($0) && !$0.contains("{")
          }) == true else {
        throw PublicationError.invalid("Invalid Pandora’s Box public card enchantment")
    }
    return try checkedCardFace(.object(mapped), enchantment: enchantment)
}
