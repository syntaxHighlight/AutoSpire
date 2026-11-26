import AutoSpireBridge
import AutoSpireCore

public struct EntityRecord: Equatable, Sendable {
    public let kind: String
    public let fields: [String: JSONValue]

    public init(kind: String, fields: [String: JSONValue]) {
        self.kind = kind
        self.fields = fields
    }

    /// A scene-local address can be retained in the public record for exact lookup.
    /// Only the content of that record belongs in a model token.
    var modelContent: EntityRecord {
        EntityRecord(kind: kind, fields: fieldsForModel(fields, kind: kind))
    }

    /// The public identity of this entity, excluding subjects of nested previews and references.
    var primaryDefinitionID: String? {
        if let definition = publicValue(fields["definition"])?.stringValue { return definition }
        switch kind {
        case "card", "card_group":
            return publicValue(fields["description"]?["definition"])?.stringValue
        case "player":
            return publicValue(fields["character"])?.stringValue
        case "scene":
            return fields["type"] == .string("event") ? publicValue(fields["event"])?.stringValue : nil
        case "map_node":
            return publicValue(fields["encounter"])?.stringValue
                ?? publicValue(fields["ancient_icon_id"])?.stringValue
        default:
            return nil
        }
    }
}

public struct EntityAddress: Hashable, Sendable {
    public let collection: String
    public let index: Int

    public init(collection: String, index: Int) {
        self.collection = collection
        self.index = index
    }
}

public struct SceneEntity: Equatable, Sendable {
    public let address: EntityAddress
    public let record: EntityRecord
    public let owner: EntityAddress?
    // Used at the observation boundary for matching or routing, never embedded.
    let nativeReference: String?
}

public struct SceneRelation: Hashable, Sendable {
    public enum Kind: Int, CaseIterable, Hashable, Sendable {
        case ownerToEffect, effectToOwner
    }

    public let source: Int
    public let target: Int
    public let kind: Kind

    public init(source: Int, target: Int, kind: Kind) {
        self.source = source
        self.target = target
        self.kind = kind
    }
}

public enum ModelInputError: Error, Equatable {
    case invalidObservation(String)
    case duplicateReference(String)
    case unresolvedReference(String)
    case invalidAction(String)
}

public struct SceneRecords: Sendable {
    public let entities: [SceneEntity]
    public let sceneType: String
    public let mapLayout: JSONValue?
    public let attentionRelations: [SceneRelation]
    let knownCollections: Set<String>
    private let bindings: [String: EntityAddress]
    private let positions: [EntityAddress: Int]

    public init(observation: JSONValue) throws {
        try self.init(projectedObservation: ModelObservationProjection.observation(observation))
    }

    init(projectedObservation observation: JSONValue) throws {
        guard let player = observation["player"]?.objectValue,
              let scene = observation["scene"]?.objectValue,
              let type = scene["type"]?.stringValue else {
            throw ModelInputError.invalidObservation("Expected the canonical player and scene records")
        }
        var layout = SceneRecordBuilder()
        try layout.singleton(
            "scene", fields: scene, excluding: ["battle", "map", "entries", "options", "relics",
                "cards", "alternatives", "bundles", "cells", "selection"])
        try layout.singleton(
            "player", fields: player, excluding: ["combat", "deck", "relics", "potions", "powers"])
        try layout.rows("player.powers", kind: "power", player["powers"], owner: EntityAddress(collection: "player", index: 0))
        try layout.rows("inventory.relics", kind: "relic", player["relics"])
        try layout.potions(in: player)
        try layout.cardCollection("deck", player["deck"])

        if let combat = publicValue(player["combat"])?.objectValue {
            try layout.singleton(
                "combat", fields: combat,
                excluding: ["hand", "play", "draw", "discard", "exhaust", "pets", "orbs"])
            try layout.rows("hand", kind: "card", combat["hand"])
            try layout.rows("play", kind: "card", combat["play"])
            for zone in ["draw", "discard", "exhaust"] {
                try layout.cardCollection(zone, combat[zone])
            }
            try layout.creatures("pets", kind: "pet", combat["pets"])
            try layout.rows("orbs", kind: "orb", combat["orbs"])
        }
        if let battle = publicValue(scene["battle"])?.objectValue {
            try layout.singleton("battle", fields: battle, excluding: ["enemies", "retained_enemy_bodies"])
            try layout.creatures("enemies", kind: "enemy", battle["enemies"])
            try layout.rows("fallen", kind: "retained_enemy_body", battle["retained_enemy_bodies"])
        }
        try layout.map(scene["map"])
        try layout.rows("scene.entries", kind: type == "rewards" ? "reward" : "scene_entry", scene["entries"])
        try layout.rows("scene.options", kind: "event_option", scene["options"])
        try layout.rows("scene.relics", kind: "reward", scene["relics"])
        try layout.rows("scene.alternatives", kind: "reward_alternative", scene["alternatives"])
        try layout.rows("scene.bundles", kind: "bundle", scene["bundles"])
        try layout.rows("scene.cells", kind: "crystal_cell", scene["cells"])
        try layout.cardAliases(observation["card_refs"])
        try layout.cardUses("scene.cards", scene["cards"])
        if let selection = scene["selection"]?.objectValue {
            try layout.singleton("selection", fields: selection, excluding: ["candidates"])
            try layout.cardUses("selection.cards", selection["candidates"])
        }
        try layout.rows("inspections", kind: "inspection", observation["inspections"])
        // Finish indexing all public entities before any report can reference them.
        try layout.registerNestedCards()
        entities = try layout.resolvedRows(shopSlots: type == "shop" ? scene["slots"] : nil)
        bindings = layout.bindings
        knownCollections = layout.knownCollections
        sceneType = type
        mapLayout = try resolvedPublicValue(publicValue(scene["map"])?["layout"])
        let positions = Dictionary(uniqueKeysWithValues: entities.enumerated().map { ($1.address, $0) })
        self.positions = positions
        var relations: [SceneRelation] = []
        for (position, row) in entities.enumerated() {
            guard let owner = row.owner else { continue }
            guard let ownerPosition = positions[owner] else {
                throw ModelInputError.invalidObservation("Power owner did not resolve to a scene row")
            }
            relations.append(SceneRelation(source: position, target: ownerPosition, kind: .effectToOwner))
            relations.append(SceneRelation(source: ownerPosition, target: position, kind: .ownerToEffect))
        }
        attentionRelations = relations
    }

    public func entity(referencedBy key: String) throws -> SceneEntity {
        guard let address = bindings[key],
              let entity = entity(at: address) else {
            throw ModelInputError.unresolvedReference(key)
        }
        return entity
    }

    public func entity(at address: EntityAddress) -> SceneEntity? {
        position(of: address).map { entities[$0] }
    }

    public func position(of address: EntityAddress) -> Int? {
        positions[address]
    }

    public func feature(_ entity: SceneEntity) -> ModelToken {
        ModelToken(entity.record)
    }

    /// Target-conditioned facts stay linked to their exact current scene rows.
    public func targetedPreviews(from source: EntityAddress, to target: EntityAddress) -> [JSONValue] {
        let description = entity(at: source)?.record.fields["description"]
        return (publicValue(description?["previews"])?.arrayValue ?? []).filter { preview in
            let location = preview["target"]?["location"]
            return preview["scope"] == .string("targeted_preview")
                && location?["collection"]?.stringValue == target.collection
                && location?["index"]?.intValue == target.index
        }
    }
}

private func locationFields(_ address: EntityAddress) -> [String: JSONValue] {
    ["collection": .string(address.collection), "index": .number(Double(address.index))]
}

private func fieldsForModel(_ fields: [String: JSONValue], kind: String?) -> [String: JSONValue] {
    var projected = fields.filter { !metadataFields.contains($0.key) }
    if kind == "enemy" { projected.removeValue(forKey: "position") }
    if kind == "card" || kind == "card_group" { projected.removeValue(forKey: "group") }
    switch kind {
    case "intent", "power", "relic":
        // Inspection subjects use current collection ordinals for lookup.
        projected.removeValue(forKey: "index")
    case "orb":
        // Orb inspections are published from the public queue slot.
        if let slot = projected.removeValue(forKey: "index") { projected["position"] = slot }
    default: break
    }
    if fields["entity_type"] != nil, let collection = fields["collection"]?.stringValue {
        projected.removeValue(forKey: "index")
        if collection.hasSuffix(".powers"), let ownerCollection = collection.split(separator: ".").first {
            projected["collection"] = .string("\(ownerCollection).powers")
        }
    }
    return projected.mapValues(valueForModel)
}

private func valueForModel(_ value: JSONValue) -> JSONValue {
    switch value {
    case .object(var fields):
        // Historical collection records wrap their entity fields separately.
        if let kind = fields["entity_kind"]?.stringValue, let record = fields["fields"]?.objectValue {
            fields["fields"] = .object(fieldsForModel(record, kind: kind))
            return .object(fields)
        }
        return .object(fieldsForModel(fields, kind: fields["kind"]?.stringValue))
    case .array(let rows): return .array(rows.map(valueForModel))
    default: return value
    }
}

func publicValue(_ value: JSONValue?) -> JSONValue? {
    guard let value else { return nil }
    if let state = value["state"]?.stringValue {
        return state == "known" ? value["value"] : nil
    }
    return value
}

private func resolvedPublicValue(_ value: JSONValue?) throws -> JSONValue? {
    guard let payload = publicValue(value) else { return nil }
    switch payload["kind"]?.stringValue {
    case "inline":
        guard let inline = payload["value"] else {
            throw ModelInputError.invalidObservation("Inline shared record has no value")
        }
        return inline
    case "reference":
        throw ModelInputError.invalidObservation("Scene input still contains an unresolved shared reference")
    default:
        return payload
    }
}

func known(_ value: JSONValue) -> JSONValue {
    .object(["state": .string("known"), "value": value])
}

private struct SceneRecordBuilder {
    var rows: [SceneEntity] = []
    var bindings: [String: EntityAddress] = [:]
    var knownCollections: Set<String> = []
    var cardMemberships: [EntityAddress: String] = [:]

    mutating func append(
        _ collection: String, _ index: Int, kind: String, _ record: [String: JSONValue],
        excluding children: Set<String> = [], owner: EntityAddress? = nil
    ) throws {
        let address = EntityAddress(collection: collection, index: index)
        let nativeReference = record["key"]?.stringValue
        if let nativeReference, bindings.updateValue(address, forKey: nativeReference) != nil {
            throw ModelInputError.duplicateReference(nativeReference)
        }
        var fields = record.filter { !children.contains($0.key) }
        // Retain availability separately when the values live on child entities.
        for name in children {
            if let state = record[name]?["state"] {
                fields[name] = .object(["state": state])
            }
        }
        rows.append(SceneEntity(
            address: address, record: EntityRecord(kind: kind, fields: fields),
            owner: owner, nativeReference: nativeReference))
    }

    mutating func singleton(
        _ collection: String, fields: [String: JSONValue], excluding: Set<String> = []
    ) throws {
        knownCollections.insert(collection)
        try append(collection, 0, kind: collection, fields, excluding: excluding)
    }

    mutating func rows(_ collection: String, kind: String, _ source: JSONValue?, owner: EntityAddress? = nil) throws {
        guard let values = publicValue(source)?.arrayValue else { return }
        knownCollections.insert(collection)
        for (index, value) in values.enumerated() {
            guard var record = value.objectValue else {
                throw ModelInputError.invalidObservation("Expected an object in \(collection)[\(index)]")
            }
            if kind == "card", record["zone"] == nil { record["zone"] = .string(collection) }
            try append(collection, index, kind: kind, record, owner: owner)
        }
    }

    mutating func creatures(_ collection: String, kind: String, _ source: JSONValue?) throws {
        guard let values = publicValue(source)?.arrayValue else { return }
        knownCollections.insert(collection)
        for (index, value) in values.enumerated() {
            guard let record = value.objectValue else {
                throw ModelInputError.invalidObservation("Expected a creature in \(collection)[\(index)]")
            }
            try append(collection, index, kind: kind, record, excluding: ["powers"])
            try rows("\(collection).\(index).powers", kind: "power", record["powers"],
                owner: EntityAddress(collection: collection, index: index))
        }
    }

    mutating func cardCollection(_ zone: String, _ source: JSONValue?) throws {
        guard let publicCollection = try resolvedPublicValue(source) else { return }
        guard let collection = publicCollection.objectValue,
              let groups = collection["groups"]?.arrayValue else {
            throw ModelInputError.invalidObservation("Expected a public card collection in \(zone)")
        }
        knownCollections.insert(zone)
        let display = publicValue(collection["display_order"])
        let sequence = publicValue(collection["sequence"])
        let displayPositions = try display.map { value -> [Int: [JSONValue]] in
            guard let order = value.arrayValue else {
                throw ModelInputError.invalidObservation("Invalid display order in \(zone)")
            }
            return try orderPositions(order.enumerated().map { ($0, $1) }, groupCount: groups.count, zone: zone)
        }
        let sequencePositions = try sequence.map { value -> [Int: [JSONValue]] in
            switch value["kind"]?.stringValue {
            case "complete":
                if let order = value["groups"]?.arrayValue {
                    return try orderPositions(order.enumerated().map { ($0, $1) }, groupCount: groups.count, zone: zone)
                }
            case "sparse":
                if let positions = value["positions"]?.arrayValue {
                    let rows: [(Int, JSONValue)] = try positions.map { row in
                        guard let position = row["position"]?.intValue, position >= 0, let group = row["group"] else {
                            throw ModelInputError.invalidObservation("Invalid disclosed sequence position in \(zone)")
                        }
                        return (position, group)
                    }
                    return try orderPositions(rows.sorted { $0.0 < $1.0 }, groupCount: groups.count, zone: zone)
                }
            default: break
            }
            throw ModelInputError.invalidObservation("Invalid disclosed sequence in \(zone)")
        }
        var orderSummary: [String: JSONValue] = [:]
        orderSummary["display_order"] = collection["display_order"]?["state"]
        orderSummary["sequence"] = collection["sequence"]?["state"]
        orderSummary["sequence_kind"] = sequence?["kind"]
        try singleton(zone + ".order", fields: orderSummary)
        for (index, group) in groups.enumerated() {
            guard var fields = group.objectValue else {
                throw ModelInputError.invalidObservation("Expected a card group in \(zone)[\(index)]")
            }
            fields["zone"] = .string(zone)
            fields["display_positions"] = displayPositions.map { .array($0[index, default: []]) }
            fields["sequence_positions"] = sequencePositions.map { .array($0[index, default: []]) }
            try append(zone, index, kind: "card_group", fields)
        }
    }

    private func orderPositions(
        _ order: [(Int, JSONValue)], groupCount: Int, zone: String
    ) throws -> [Int: [JSONValue]] {
        var groups: [Int: [JSONValue]] = [:]
        var visited: Set<Int> = []
        for (position, value) in order {
            guard let group = value.intValue, (0 ..< groupCount).contains(group), visited.insert(position).inserted else {
                throw ModelInputError.invalidObservation("Unexpected position or group reference in \(zone) order")
            }
            groups[group, default: []].append(.number(Double(position)))
        }
        return groups
    }

    mutating func cardUses(_ collection: String, _ source: JSONValue?) throws {
        guard let values = publicValue(source)?.arrayValue else { return }
        knownCollections.insert(collection)
        for (index, use) in values.enumerated() {
            switch use["kind"]?.stringValue {
            case "inline":
                guard let card = use["card"]?.objectValue else {
                    throw ModelInputError.invalidObservation("Inline card has no record in \(collection)")
                }
                try append(collection, index, kind: "card", card)
            case "reference":
                guard let key = use["key"]?.stringValue else {
                    throw ModelInputError.invalidObservation("Missing card reference in \(collection)")
                }
                // Membership gets its own scene row. Executable lookup keeps the original binding.
                try append(collection, index, kind: "card", [:])
                cardMemberships[EntityAddress(collection: collection, index: index)] = key
            default:
                throw ModelInputError.invalidObservation("Invalid card use in \(collection)")
            }
        }
    }

    mutating func cardAliases(_ source: JSONValue?) throws {
        let groups = Dictionary(uniqueKeysWithValues: rows.filter { $0.record.kind == "card_group" }.map { ($0.address, $0) })
        for (index, value) in (source?.arrayValue ?? []).enumerated() {
            guard value["key"]?.stringValue != nil, let zone = value["zone"]?.stringValue,
                  let group = value["group"]?.intValue,
                  let entity = groups[EntityAddress(collection: zone, index: group)],
                  var fields = value.objectValue else {
                throw ModelInputError.invalidObservation("Card reference has no declared public group")
            }
            fields["description"] = entity.record.fields["description"]
            fields["views"] = entity.record.fields["views"]
            try append("card_refs", index, kind: "card", fields)
        }
    }

    mutating func registerNestedCards() throws {
        var nested: [[String: JSONValue]] = []
        func collect(_ value: JSONValue) {
            switch value {
            case .array(let values):
                values.forEach(collect)
            case .object(let fields):
                if fields["kind"] == .string("inline"), let card = fields["card"]?.objectValue {
                    nested.append(card)
                }
                for key in fields.keys.sorted() {
                    if let item = fields[key] { collect(item) }
                }
            default: break
            }
        }
        for row in rows { collect(.object(row.record.fields)) }
        // The parent collection already owns these card records for transition comparisons.
        for (index, card) in nested.enumerated() {
            try append("scene.inline_cards", index, kind: "card", card)
        }
    }

    func resolvedRows(shopSlots: JSONValue?) throws -> [SceneEntity] {
        let resolver = SceneReferenceResolver(rows: rows, bindings: bindings)
        let shelfPositions = try resolver.shelfPositions(shopSlots)
        return try rows.map { row in
            var fields: [String: JSONValue]
            if let key = cardMemberships[row.address] {
                let card = try resolver.target(.string(key), as: .card)
                fields = try resolver.fields(card.record.fields)
                fields["card_reference"] = resolver.location(of: card)
            } else {
                fields = try resolver.fields(row.record.fields)
            }
            if let shelfPosition = shelfPositions[row.address] { fields["shelf_position"] = shelfPosition }
            return SceneEntity(address: row.address, record: EntityRecord(kind: row.record.kind, fields: fields),
                               owner: row.owner, nativeReference: row.nativeReference)
        }
    }

    mutating func map(_ source: JSONValue?) throws {
        guard let map = publicValue(source)?.objectValue else { return }
        try singleton("map", fields: map, excluding: ["layout", "visited"])
        guard let layout = try resolvedPublicValue(map["layout"])?.objectValue,
              let nodes = layout["nodes"]?.arrayValue else {
            throw ModelInputError.invalidObservation("Expected a public map layout")
        }
        knownCollections.insert("map.nodes")
        let visits = publicValue(map["visited"])?.arrayValue
        for (index, value) in nodes.enumerated() {
            guard var node = value.objectValue, let position = node["position"] else {
                throw ModelInputError.invalidObservation("Expected a positioned map node")
            }
            node["visited"] = visits.map { known(.bool($0.contains(position))) } ?? map["visited"]
            try append("map.nodes", index, kind: "map_node", node)
        }
    }

    mutating func potions(in player: [String: JSONValue]) throws {
        guard let potions = publicValue(player["potions"])?.arrayValue else { return }
        var occupied: Set<Int> = []
        let capacity = publicValue(player["max_potion_count"])?.intValue
        var verifiedSlots = capacity.map { $0 >= 0 } ?? false
        for (index, potion) in potions.enumerated() {
            guard let record = potion.objectValue else {
                throw ModelInputError.invalidObservation("Expected a potion record")
            }
            if let position = publicValue(potion["position"])?.intValue,
               let capacity, (0..<max(0, capacity)).contains(position), occupied.insert(position).inserted {
                try append("inventory.potion_slots", position, kind: "potion_slot", record)
            } else {
                verifiedSlots = false
                try append("inventory.potions", index, kind: "potion", record)
            }
        }
        if let capacity, verifiedSlots {
            knownCollections.insert("inventory.potion_slots")
            for index in 0..<capacity where !occupied.contains(index) {
                try append("inventory.potion_slots", index, kind: "potion_slot", [
                    "position": known(.number(Double(index))), "definition": known(.null),
                ])
            }
        }
    }
}

private let metadataFields: Set<String> = [
    "key", "audit_text", "run_id", "revision", "card_key", "ref", "original_ref",
    "source_ref", "target_ref", "producer_id", "catalog_id", "publication_id",
]

private struct SceneReferenceResolver {
    enum Target {
        case object, card, creature, enemy, shopEntry

        func accepts(_ entity: SceneEntity) -> Bool {
            switch self {
            case .object: true
            case .card: entity.record.kind == "card"
            case .creature: entity.record.kind == "enemy" || entity.record.kind == "pet"
            case .enemy: entity.record.kind == "enemy"
            case .shopEntry: entity.address.collection == "scene.entries"
            }
        }
    }

    private let entities: [EntityAddress: SceneEntity]
    private let bindings: [String: EntityAddress]

    init(rows: [SceneEntity], bindings: [String: EntityAddress]) {
        entities = Dictionary(uniqueKeysWithValues: rows.map { ($0.address, $0) })
        self.bindings = bindings
    }

    func target(_ value: JSONValue?, as kind: Target) throws -> SceneEntity {
        guard let key = value?.stringValue, !key.isEmpty else {
            throw ModelInputError.invalidObservation("Expected a scene object reference")
        }
        guard let address = bindings[key], let entity = entities[address], kind.accepts(entity) else {
            throw ModelInputError.unresolvedReference(key)
        }
        return entity
    }

    func shelfPositions(_ slots: JSONValue?) throws -> [EntityAddress: JSONValue] {
        var positions: [EntityAddress: JSONValue] = [:]
        for (shelf, availability) in slots?.objectValue ?? [:] {
            for slot in publicValue(availability)?.arrayValue ?? [] {
                guard let entry = slot["entry"] else { continue }
                let address = try target(entry, as: .shopEntry).address
                guard let ordinal = slot["ordinal"]?.intValue, ordinal >= 0, positions[address] == nil else {
                    throw ModelInputError.invalidObservation("Invalid or duplicate shop shelf position")
                }
                positions[address] = .object(["shelf": .string(shelf), "ordinal": .number(Double(ordinal))])
            }
        }
        return positions
    }

    func location(of entity: SceneEntity) -> JSONValue {
        var location = locationFields(entity.address)
        location["entity_type"] = .string(entity.record.kind)
        if let slot = entity.record.fields["slot"] { location["slot"] = slot }
        if entity.record.kind == "card" {
            location["display_position"] = entity.record.fields["display_position"]
                ?? entity.record.fields["description"]?["position"]
            location["sequence_position"] = entity.record.fields["sequence_position"]
        }
        let definition = entity.record.fields["definition"]
            ?? entity.record.fields["description"]?["definition"]
            ?? entity.record.fields["card"]?["card"]?["description"]?["definition"]
        if let definition, let state = definition["state"]?.stringValue {
            var fields: [String: JSONValue] = ["state": .string(state)]
            if state == "known", let value = definition["value"], value.stringValue != nil || value == .null {
                fields["value"] = value
            }
            location["definition"] = .object(fields)
        } else if definition?.stringValue != nil {
            location["definition"] = definition
        }
        return .object(location)
    }

    func fields(_ record: [String: JSONValue]) throws -> [String: JSONValue] {
        let kind = record["kind"]?.stringValue
        var result: [String: JSONValue] = [:]
        for (name, child) in record where !metadataFields.contains(name) {
            switch name {
            case "card_argument":
                guard var argument = child.objectValue else {
                    throw ModelInputError.invalidObservation("Expected a public card argument")
                }
                let candidates = argument.removeValue(forKey: "candidates")
                var projected = try fields(argument)
                if let candidates {
                    projected["candidates"] = try cardReferences(candidates)
                }
                result[name] = .object(projected)
            case "sly_gold_candidates":
                result[name] = try cardReferences(child)
            case "card" where child.stringValue != nil:
                result[name] = try location(of: target(child, as: .card))
            case "entry" where child.stringValue != nil:
                result[name] = try location(of: target(child, as: .shopEntry))
            case "enemy" where kind == "intent":
                result[name] = try location(of: target(child, as: .enemy))
            default:
                result[name] = try value(child)
            }
        }
        switch kind {
        case "reference" where record["id"] != nil:
            throw ModelInputError.invalidObservation("Scene input still contains an unresolved shared reference")
        case "reference":
            result["location"] = try location(of: target(record["key"], as: .card))
        case "creature":
            result["location"] = try location(of: target(record["key"], as: .creature))
        case "object":
            result["location"] = try location(of: target(record["key"], as: .object))
        case "inline" where record["card"] != nil:
            result["location"] = try location(of: target(record["card"]?["key"], as: .card))
        case "player" where record.count == 1:
            if let player = entities[EntityAddress(collection: "player", index: 0)] {
                result["location"] = location(of: player)
            }
        default: break
        }
        return result
    }

    private func cardReferences(_ field: JSONValue) throws -> JSONValue {
        if let state = field["state"]?.stringValue {
            guard state == "known", let cards = field["value"] else {
                return .object(["state": .string(state)])
            }
            return known(try cardReferences(cards))
        }
        if field == .null { return field }
        guard let cards = field.arrayValue else {
            throw ModelInputError.invalidObservation("Expected a list of public card references")
        }
        return try .array(cards.map { try location(of: target($0, as: .card)) })
    }

    private func value(_ item: JSONValue) throws -> JSONValue {
        switch item {
        case .object(let record): return try .object(fields(record))
        case .array(let values): return try .array(values.map(value))
        default: return item
        }
    }
}
