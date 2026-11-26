import AutoSpireCore
import Foundation

public struct ObservationProjectionError: Error, LocalizedError, Equatable, Sendable {
    public let detail: String

    init(_ detail: String) {
        self.detail = detail
    }

    public var errorDescription: String? { "Invalid CLI observation: \(detail)" }
}

public enum ObservationProjector {
    public static func project(
        _ publication: Publication, binding: BoundActions, canonicalCardParameters: [String: JSONValue] = [:],
        mapQuery: JSONValue? = nil
    ) throws -> JSONValue {
        try project(publication, binding: binding, canonicalCardParameters: canonicalCardParameters,
                    mapQuery: mapQuery, semanticCardGroups: false)
    }

    static func project(
        _ publication: Publication, binding: BoundActions, canonicalCardParameters: [String: JSONValue],
        mapQuery: JSONValue? = nil, semanticCardGroups: Bool
    ) throws -> JSONValue {
        guard binding.revision == publication.revision, let type = binding.scene["type"]?.stringValue else {
            throw ObservationProjectionError("requires an action binding for this decision")
        }
        let frame = publication.frame
        let wire = publication.extensions
        let input = try ObservationInput(publication, canonicalCardParameters: canonicalCardParameters)
        var cards = try ObservationCards(input, semanticCardGroups: semanticCardGroups)
        let powers = try input.powersByOwner()
        let battle = try input.battle(powers: powers)
        let map = try input.map()
        if type == "map" && map["state"]?.stringValue != "known" {
            throw ObservationProjectionError("map decision has no known map")
        }

        var player = try input.playerFields(powers: powers)
        player["deck"] = cards.deck
        player["combat"] = try input.combat(cards: cards, powers: powers)

        let shelves = type == "shop" ? try input.shopShelves() : nil
        var scene = try input.sceneFields(type: type, binding: binding, cards: &cards, shelves: shelves)
        scene["type"] = .string(type)
        scene["room_type"] = try ObservationFields.string(frame["context"]?["room_type"])
        scene["boss"] = try ObservationFields.string(frame["context"]?["boss"]?["id"])
        scene["map"] = map
        scene["battle"] = battle
        let topBarBoss = try input.topBarBoss()
        if input.phase == "map_select" || input.phase == "combat_play" {
            scene["top_bar_bosses"] = topBarBoss?["icons"].map(ObservationFields.known) ?? ObservationFields.absent
        }
        if wire["health_bar_cues_source"] != nil {
            let canPeek = type == "card_select" && wire["combat_pile_inspection"] == .string("available")
            guard wire["health_bar_cues_source"] == .string("native_health_bar_v1"),
                  input.phase == "combat_play" || canPeek, input.activeCombat
            else {
                throw ObservationProjectionError("invalid native health bar warning source")
            }
        }
        let bossDetails = try input.bossDetails(map: map, query: mapQuery)
        return .object([
            "player": .object(player),
            "scene": .object(scene),
            "card_refs": .array(cards.resolvedReferences),
            "inspections": try input.inspections(type: type, topBarBoss: topBarBoss, shopDisplay: shelves?.display, bosses: bossDetails),
        ])
    }
}

struct ObservationInput {
    let publication: Publication
    let frame: JSONValue
    let wire: JSONValue
    let rawPlayer: JSONValue
    let context: JSONValue
    let canonicalCardParameters: [String: JSONValue]

    var phase: String { publication.phase }
    var activeCombat: Bool { wire["enemies"]?.arrayValue != nil }

    init(_ publication: Publication, canonicalCardParameters: [String: JSONValue]) throws {
        self.publication = publication
        frame = publication.frame
        wire = publication.extensions
        guard let player = frame["player"], player.objectValue != nil,
              let context = frame["context"], context.objectValue != nil else {
            throw ObservationProjectionError("missing player or context")
        }
        rawPlayer = player
        self.context = context
        self.canonicalCardParameters = canonicalCardParameters
    }
}

enum ObservationFields {
    static let absent: JSONValue = .object(["state": .string("not_provided")])
    static let unknown: JSONValue = .object(["state": .string("unknown")])
    static let inapplicable: JSONValue = .object(["state": .string("not_applicable")])

    static func known(_ value: JSONValue) -> JSONValue {
        .object(["state": .string("known"), "value": value])
    }

    static func inline(_ value: JSONValue) -> JSONValue {
        .object(["kind": .string("inline"), "value": value])
    }

    static func string(_ value: JSONValue?) throws -> JSONValue {
        guard let value else { return absent }
        if value == .null { return unknown }
        guard let text = value.stringValue, !text.isEmpty else {
            throw ObservationProjectionError("expected a nonempty string")
        }
        return known(.string(text))
    }

    static func requiredString(_ value: JSONValue?, _ field: String) throws -> String {
        guard let text = value?.stringValue, !text.isEmpty else {
            throw ObservationProjectionError("missing or invalid \(field)")
        }
        return text
    }

    static func int(_ value: JSONValue?, missing: JSONValue = unknown) throws -> JSONValue {
        guard let value else { return absent }
        if value == .null { return missing }
        guard let integer = value.intValue, Int32(exactly: integer) != nil else {
            throw ObservationProjectionError("expected an Int32")
        }
        return known(.number(Double(integer)))
    }

    static func bool(_ value: JSONValue?) throws -> JSONValue {
        guard let value else { return absent }
        if value == .null { return unknown }
        guard let bool = value.boolValue else { throw ObservationProjectionError("expected a boolean") }
        return known(.bool(bool))
    }

    static func nonNull(_ value: JSONValue?) -> JSONValue? {
        guard let value, value != .null else { return nil }
        return value
    }

    static func entries(_ value: JSONValue?, _ transform: (JSONValue) throws -> JSONValue) throws -> JSONValue {
        guard let rows = value?.arrayValue else { return absent }
        return try known(.array(rows.map(transform)))
    }

    static func references(_ rows: [JSONValue], field: String = "ref") throws -> [String: JSONValue] {
        var index: [String: JSONValue] = [:]
        for row in rows {
            let key = try requiredString(row[field], field)
            guard index.updateValue(row, forKey: key) == nil else {
                throw ObservationProjectionError("duplicate \(field)")
            }
        }
        return index
    }

    static func indexed(_ rows: [JSONValue]) throws -> [Int: JSONValue] {
        var index: [Int: JSONValue] = [:]
        for row in rows {
            guard let key = row["index"]?.intValue, key >= 0, index.updateValue(row, forKey: key) == nil else {
                throw ObservationProjectionError("missing or duplicate index")
            }
        }
        return index
    }

    static func utf16Order(_ lhs: String, _ rhs: String) -> Bool {
        lhs.utf16.lexicographicallyPrecedes(rhs.utf16)
    }

    static let missingParameters: JSONValue = .object(["instance_base": absent, "instance": absent])

    static func parameters(
        _ value: JSONValue?, owner: String?, completeBase: Bool = false
    ) throws -> JSONValue {
        if nonNull(value) != nil && value?.arrayValue == nil {
            throw ObservationProjectionError("invalid public parameter rows")
        }
        let rows = value?.arrayValue
        if let owner, rows?.contains(where: { $0["source_ref"]?.stringValue != owner }) == true {
            throw ObservationProjectionError("public parameter references a different owner")
        }
        let base = try parameterSet(rows, scope: "instance_base")
        return .object([
            "instance_base": completeBase && rows != nil && base == absent ? known(.array([])) : base,
            "instance": try parameterSet(rows, scope: "instance"),
        ])
    }

    static func parameterSet(
        _ rows: [JSONValue]?, scope: String, target: JSONValue? = nil, kind: String? = nil
    ) throws -> JSONValue {
        var indexed = [String: JSONValue]()
        for row in rows ?? [] where row["scope"] == .string(scope)
            && nonNull(row["target_ref"]) == target
            && (kind == nil || row["preview_kind"]?.stringValue == kind) {
            let item = try parameter(row, scope: scope)
            let key = try canonicalJSON(.array(
                ["producer", "native_name", "native_type", "binding_kind"].compactMap { item[$0] }
            ))
            guard indexed.updateValue(item, forKey: key) == nil else {
                throw ObservationProjectionError("duplicate public parameter")
            }
        }
        return indexed.isEmpty ? absent : known(.array(indexed.keys.sorted(by: utf16Order).compactMap { indexed[$0] }))
    }

    static func parameter(_ row: JSONValue, scope: String) throws -> JSONValue {
        let producer = try requiredString(row["namespace"], "parameter namespace")
        let name = try requiredString(row["field_key"], "parameter field")
        let nativeType = try requiredString(row["native_type"], "parameter type")
        let state: JSONValue?
        switch row["availability"]?.stringValue {
        case "known": state = nil
        case "unknown": state = unknown
        case "not_provided": state = absent
        case "not_applicable": state = inapplicable
        default: throw ObservationProjectionError("invalid public parameter availability")
        }
        let kind: String
        let value: JSONValue
        switch row["metadata"]?["value_kind"]?.stringValue {
        case "text":
            guard let text = row["metadata"]?["text_value"]?.stringValue else {
                throw ObservationProjectionError("invalid public audit text")
            }
            kind = "audit_text"
            value = known(.string(text))
        case "boolean":
            kind = "boolean"
            if let state {
                value = state
            } else {
                guard let text = row["value"]?.stringValue, text == "0" || text == "1" else {
                    throw ObservationProjectionError("invalid public boolean parameter")
                }
                value = known(.bool(text == "1"))
            }
        default:
            kind = "number"
            if let state {
                value = state
            } else {
                let decimal = try exactDecimal(row["value"]?.stringValue)
                if nativeType == "System.Int32" {
                    guard let integer = Int32(decimal) else {
                        throw ObservationProjectionError("invalid Int32 parameter")
                    }
                    value = known(.object(["kind": .string("integer"), "value": .number(Double(integer))]))
                } else {
                    value = known(.object(["kind": .string("decimal"), "value": .string(decimal)]))
                }
            }
        }
        return .object([
            "producer": .string(producer), "native_name": .string(name), "native_type": .string(nativeType),
            "binding_kind": .string("none"), "scope": .string(scope), "value_kind": .string(kind), "value": value,
        ])
    }

    static func exactDecimal(_ text: String?) throws -> String {
        guard let text, text.wholeMatch(of: /^-?[0-9]+(?:\.[0-9]+)?$/) != nil else {
            throw ObservationProjectionError("invalid exact numeric parameter")
        }
        let negative = text.hasPrefix("-")
        let parts = (negative ? text.dropFirst() : text[...]).split(separator: ".")
        let integer = parts[0].drop(while: { $0 == "0" })
        var fraction = parts.count == 2 ? parts[1] : ""
        while fraction.last == "0" { fraction.removeLast() }
        let coefficient = (String(integer) + fraction).drop(while: { $0 == "0" })
        let limit = "79228162514264337593543950335"
        guard fraction.count <= 28, coefficient.count <= limit.count,
              coefficient.count != limit.count || coefficient <= limit
        else {
            throw ObservationProjectionError("numeric parameter is outside CLR Decimal")
        }
        return (negative && !coefficient.isEmpty ? "-" : "") + (integer.isEmpty ? "0" : String(integer))
            + (fraction.isEmpty ? "" : "." + fraction)
    }
}
