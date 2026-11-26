import AutoSpireCore
import Foundation

private typealias Fields = ObservationFields

struct ObservationCards {
    static let pileZones = ["draw", "discard", "exhaust"]
    private static let zones = Set(["deck", "hand", "play", "offer"] + pileZones)
    private static let rarityOrder = [
        "None", "Basic", "Common", "Uncommon", "Rare", "Ancient", "Event", "Token", "Status", "Curse", "Quest",
    ]
    private static let publicKeywords: Set<String> = ["Exhaust", "Ethereal", "Innate", "Unplayable", "Retain", "Sly", "Eternal"]

    let rawRows: [String: JSONValue]
    private let inlineCards: [String: JSONValue]
    private let collectionMembers: [String: JSONValue]
    private let upgradePreviews: [String: JSONValue]
    private let displayedCandidates: [Int: JSONValue]
    private let canonicalCardParameters: [String: JSONValue]
    private var seenReferences = Set<String>()
    private(set) var resolvedReferences = [JSONValue]()
    let deck: JSONValue
    let combat: [String: JSONValue]?

    init(_ input: ObservationInput, semanticCardGroups: Bool) throws {
        guard let rows = input.wire["cards"]?.arrayValue else {
            throw ObservationProjectionError("missing card publication")
        }
        rawRows = try Fields.references(rows)
        let canonical = input.canonicalCardParameters
        canonicalCardParameters = canonical
        let activeCombat = input.activeCombat
        let inspection: JSONValue
        switch input.wire["combat_pile_inspection"] {
        case nil: inspection = Fields.absent
        case .string("unknown") where activeCombat: inspection = Fields.unknown
        case let .string(value) where activeCombat && (value == "available" || value == "blocked"):
            inspection = Fields.known(.string(value))
        default: throw ObservationProjectionError("invalid combat pile inspection availability")
        }
        let canInspect = inspection["value"] == .string("available")
        var byZone = [String: [JSONValue]]()
        for row in rows {
            guard let zone = row["zone"]?.stringValue, Self.zones.contains(zone) else {
                throw ObservationProjectionError("unknown card zone")
            }
            if Self.pileZones.contains(zone) {
                guard activeCombat else { throw ObservationProjectionError("combat cards outside a published combat") }
                if !canInspect { continue }
            }
            if zone == "draw" && (Fields.nonNull(row["index"]) != nil || Fields.nonNull(row["can_play"]) != nil) {
                throw ObservationProjectionError("draw pile exposes private placement or playability")
            }
            byZone[zone, default: []].append(row)
        }
        let deckRows = byZone["deck"] ?? []
        if let reported = Fields.nonNull(input.rawPlayer["deck_size"]), reported.intValue != deckRows.count {
            throw ObservationProjectionError("published deck size disagrees with its instances")
        }
        let deckCollection = try Self.collection(
            zone: "deck", rows: deckRows, display: input.rawPlayer["deck"]?.arrayValue, phase: input.phase,
            canonicalCardParameters: canonical, semanticCardGroups: semanticCardGroups
        )
        deck = Fields.known(Fields.inline(deckCollection.collection))
        upgradePreviews = deckCollection.previews
        var members = deckCollection.members
        let displayedHand = try Fields.indexed(input.frame["hand"]?.arrayValue ?? [])
        let enemies = try Fields.indexed(input.wire["enemies"]?.arrayValue ?? [])
        let pets = Set((input.wire["pets"]?.arrayValue ?? []).filter { $0["alive"] == .bool(true) }.compactMap { $0["ref"]?.stringValue })
        var inline = [String: JSONValue]()
        let hand = try (byZone["hand"] ?? []).map { row in
            let display = row["index"]?.intValue.flatMap { displayedHand[$0] }
            try Self.checkDisplay(display, row: row)
            let card = try Self.inlineCard(
                row, display: display, showReplay: input.phase == "combat_play", enemies: enemies, pets: pets,
                canonical: row["kind"]?.stringValue.flatMap { canonical[$0] }
            )
            let key = try Fields.requiredString(row["ref"], "hand card reference")
            inline[key] = card
            return card
        }
        let play = try (byZone["play"] ?? []).map { row in
            let card = try Self.inlineCard(row, display: nil, canonical: row["kind"]?.stringValue.flatMap { canonical[$0] })
            inline[try Fields.requiredString(row["ref"], "played card reference")] = card
            return card
        }
        inlineCards = inline
        displayedCandidates = ["card_select", "card_reward"].contains(input.phase)
            ? try Fields.indexed(input.frame["cards"]?.arrayValue ?? []) : [:]
        if activeCombat {
            var combat: [String: JSONValue] = [
                "hand": Fields.known(.array(hand)), "play": Fields.known(.array(play)), "pile_inspection": inspection,
            ]
            var counts = [String: JSONValue]()
            for zone in Self.pileZones {
                let pile = byZone[zone] ?? []
                let count = try Fields.int(zone == "exhaust" ? nil : input.frame["\(zone)_pile_count"])
                if let published = count["value"]?.intValue,
                   published < 0 || (canInspect && published != pile.count) {
                    throw ObservationProjectionError("invalid or inconsistent combat pile count")
                }
                counts[zone] = canInspect ? Fields.known(.number(Double(pile.count))) : count
                if canInspect {
                    let grouped = try Self.collection(
                        zone: zone, rows: pile, display: nil, phase: input.phase,
                        canonicalCardParameters: canonical, semanticCardGroups: semanticCardGroups
                    )
                    combat[zone] = Fields.known(grouped.collection)
                    members.merge(grouped.members, uniquingKeysWith: { first, _ in first })
                } else {
                    combat[zone] = inspection["value"] == .string("blocked") ? Fields.unknown : Fields.absent
                }
            }
            combat["pile_counts"] = .object(counts)
            self.combat = combat
        } else {
            guard hand.isEmpty && play.isEmpty else {
                throw ObservationProjectionError("combat cards outside a published combat")
            }
            combat = nil
        }
        collectionMembers = members
    }

    mutating func use(_ ref: String, display: JSONValue? = nil) throws -> JSONValue {
        if let member = collectionMembers[ref] {
            if seenReferences.insert(ref).inserted { resolvedReferences.append(member) }
            return .object(["kind": .string("reference"), "key": .string(ref)])
        }
        if inlineCards[ref] != nil {
            return .object(["kind": .string("reference"), "key": .string(ref)])
        }
        guard let row = rawRows[ref], row["zone"] == .string("offer") else {
            throw ObservationProjectionError("unpublished card candidate")
        }
        let card = try Self.inlineCard(row, display: display, canonical: row["kind"]?.stringValue.flatMap { canonicalCardParameters[$0] })
        return .object(["kind": .string("inline"), "card": card])
    }

    mutating func promptCard(_ row: JSONValue) throws -> JSONValue {
        let ref = try Fields.requiredString(row["ref"], "prompt card reference")
        let display = row["index"]?.intValue.flatMap { displayedCandidates[$0] }
        if let displayIdentity = Fields.nonNull(display?["id"]), displayIdentity != rawRows[ref]?["kind"] {
            throw ObservationProjectionError("selection display identity does not match its row")
        }
        return try use(ref, display: display)
    }

    mutating func deckArguments(_ keys: [JSONValue], showPreviews: Bool) throws -> JSONValue {
        var previews = [JSONValue]()
        for key in keys {
            let ref = try Fields.requiredString(key, "deck argument reference")
            guard collectionMembers[ref]?["zone"] == .string("deck") else {
                throw ObservationProjectionError("card argument candidate is outside the permanent deck")
            }
            _ = try use(ref)
            if showPreviews, let preview = upgradePreviews[ref] {
                previews.append(preview)
            }
        }
        if !showPreviews { return Fields.inapplicable }
        return previews.isEmpty ? Fields.absent : Fields.known(.array(previews))
    }

    private static func checkDisplay(_ display: JSONValue?, row: JSONValue) throws {
        if let displayed = Fields.nonNull(display?["id"]), displayed != row["kind"] {
            throw ObservationProjectionError("card display identity does not match its row")
        }
    }

    private struct Group {
        let description: JSONValue
        let views: JSONValue
        var count: Int
    }

    private static func collection(
        zone: String, rows: [JSONValue], display: [JSONValue]?, phase: String, canonicalCardParameters: [String: JSONValue],
        semanticCardGroups: Bool
    ) throws
        -> (collection: JSONValue, members: [String: JSONValue], previews: [String: JSONValue]) {
        var groups = [String: Group]()
        var memberKeys = [(ref: String, group: String)]()
        var previews = [String: JSONValue]()
        for (index, row) in rows.enumerated() {
            let shown = display.flatMap { index < $0.count ? $0[index] : nil }
            try checkDisplay(shown, row: row)
            let ref = try Fields.requiredString(row["ref"], "collection member")
            let canonical = row["kind"]?.stringValue.flatMap { canonicalCardParameters[$0] }
            let facts = try Self.facts(
                row, display: shown, replayCount: pileZones.contains(zone) ? row["replay_count"] : nil, canonical: canonical
            )
            let views = try Self.views(row, description: facts, display: shown)
            let groupFacts = semanticCardGroups ? ModelObservationProjection.structured(facts) ?? facts : facts
            let groupViews = semanticCardGroups ? ModelObservationProjection.structured(views) ?? views : views
            let groupKey = try cardGroupKey(description: groupFacts, views: groupViews)
            groups[groupKey, default: Group(description: groupFacts, views: groupViews, count: 0)].count += 1
            memberKeys.append((ref: ref, group: groupKey))
            if phase == "rest_site", zone == "deck", let exact = views["value"]?.arrayValue?.first(where: {
                $0["variant"] == .string("upgrade") && $0["certainty"] == .string("exact_preview")
            }), let card = exact["card"] {
                previews[ref] = .object(["card": .string(ref), "description": card])
            }
        }
        let order = groups.keys.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) }
        let indices = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($0.element, $0.offset) })
        let orderedGroups = order.compactMap { groups[$0] }
        let realDisplay = zone == "deck" ? display?.count == rows.count : zone == "discard" || zone == "exhaust"
        let sequence = zone == "deck" ? Fields.inapplicable : zone == "draw" ? Fields.unknown : Fields.absent
        var members = [String: JSONValue]()
        var displayOrder = [JSONValue]()
        for (position, member) in memberKeys.enumerated() {
            guard let index = indices[member.group] else {
                throw ObservationProjectionError("missing card group")
            }
            let group = JSONValue.number(Double(index))
            displayOrder.append(group)
            members[member.ref] = .object([
                "key": .string(member.ref), "zone": .string(zone), "group": group,
                "display_position": realDisplay ? Fields.known(.number(Double(position))) : Fields.absent,
                "sequence_position": sequence,
            ])
        }
        let displayValue = zone == "draw" ? drawPanelOrder(orderedGroups)
            : realDisplay ? Fields.known(.array(displayOrder)) : Fields.absent
        let values: [JSONValue] = orderedGroups.map { group in
            .object(["description": group.description, "views": group.views, "count": .number(Double(group.count))])
        }
        return (.object(["groups": .array(values), "display_order": displayValue, "sequence": sequence]), members, previews)
    }

    private static func drawPanelOrder(_ groups: [Group]) -> JSONValue {
        var sortable = [(rarity: Int, definition: String, index: Int, count: Int)]()
        for (i, group) in groups.enumerated() {
            guard let rarity = group.description["rarity"]?["value"]?.stringValue,
                  let rank = rarityOrder.firstIndex(of: rarity),
                  let definition = group.description["definition"]?["value"]?.stringValue,
                  definition.hasPrefix("CARD.") else { return Fields.absent }
            sortable.append((rank, definition, i, group.count))
        }
        sortable.sort {
            if $0.rarity != $1.rarity { return $0.rarity < $1.rarity }
            return Fields.utf16Order($0.definition, $1.definition)
        }
        for (first, later) in zip(sortable, sortable.dropFirst()) {
            if first.rarity == later.rarity && first.definition == later.definition { return Fields.absent }
        }
        return Fields.known(.array(sortable.flatMap { repeatElement(.number(Double($0.index)), count: $0.count) }))
    }

    private static func inlineCard(
        _ row: JSONValue, display: JSONValue?, showReplay: Bool = false, enemies: [Int: JSONValue] = [:],
        pets: Set<String> = [], canonical: JSONValue? = nil
    ) throws -> JSONValue {
        let ref = try Fields.requiredString(row["ref"], "card reference")
        let zone = try Fields.requiredString(row["zone"], "card zone")
        let fact = try facts(row, display: display, replayCount: showReplay ? row["replay_count"] : nil, canonical: canonical)
        var description = fact.objectValue ?? [:]
        description["can_play"] = zone == "hand" ? try Fields.bool(row["can_play"]) : Fields.inapplicable
        description["position"] = zone == "hand" ? try Fields.int(row["index"]) : Fields.inapplicable
        description["target_highlights"] = try highlights(row, pets: pets)
        description["previews"] = try previews(row, display: display, enemies: enemies, pets: pets)
        description["views"] = try views(row, description: fact, display: display)
        return .object(["key": .string(ref), "zone": .string(zone), "description": .object(description)])
    }

    static func facts(_ row: JSONValue, display: JSONValue?, replayCount: JSONValue?, canonical: JSONValue? = nil) throws -> JSONValue {
        let owner = row["ref"]?.stringValue
        let zone = row["zone"]?.stringValue
        let live = try Fields.parameters(row["stats"], owner: owner, completeBase: true)
        var parameters = live.objectValue ?? [:]
        if let replayCount {
            let amount = try Fields.int(replayCount, missing: Fields.inapplicable)
            if let value = amount["value"]?.intValue, value <= 0 {
                throw ObservationProjectionError("invalid public Replay count")
            }
            let value = amount["value"].map { Fields.known(.object(["kind": .string("integer"), "value": $0])) } ?? amount
            let replay: JSONValue = .object([
                "producer": .string("sts2.card_replay"), "native_name": .string("GetEnchantedReplayCount"),
                "native_type": .string("System.Int32"), "binding_kind": .string("none"),
                "scope": .string("instance"), "value_kind": .string("number"), "value": value,
            ])
            let instance = parameters["instance"]?["value"]?.arrayValue ?? []
            parameters["instance"] = Fields.known(.array((instance + [replay]).sorted(by: parameterOrder)))
        }
        let costKind = row["cost_kind"], starKind = row["star_cost_kind"]
        let cost: JSONValue = .object([
            "kind": try Fields.string(costKind),
            "amount": costKind == .string("x") && zone != "hand" ? Fields.unknown
                : try Fields.int(row["cost"], missing: costKind == .string("unplayable") ? Fields.inapplicable : Fields.unknown),
        ])
        let star: JSONValue = starKind == .string("not_applicable")
            ? .object(["kind": Fields.inapplicable, "amount": Fields.inapplicable])
            : .object([
                "kind": try Fields.string(starKind),
                "amount": starKind == .string("x") && zone != "hand" ? Fields.unknown : try Fields.int(row["star_cost"]),
            ])
        var value: [String: JSONValue] = [
            "definition": try Fields.string(row["kind"]), "card_type": try Fields.string(row["card_type"]),
            "rarity": try Fields.string(row["rarity"]), "target_type": try Fields.string(row["target_type"]),
            "cost": cost, "star_cost": star, "upgrade": try Fields.int(row["upgrade"]),
            "exhaust_on_next_play": try Fields.bool(row["exhaust_on_next_play"]),
            "retain_this_turn": try Fields.bool(row["retain_this_turn"]), "sly_this_turn": try Fields.bool(row["sly_this_turn"]),
            "keywords": try keywords(row["keywords"]),
            "enchantment": try effect(row["enchantment"], display: display?["enchantment"], enchantment: true),
            "affliction": try effect(row["affliction"], display: display?["affliction"], enchantment: false),
            "parameters": .object(parameters), "face": Fields.face(display?["name"], display?["description"]),
        ]
        let canonicalRows = row["stats"]?.arrayValue?.filter { $0["scope"] == .string("canonical") }
        if let canonicalRows, !canonicalRows.isEmpty {
            var seen = Set<String>()
            var retain = false
            let expected = canonical?["value"]?.arrayValue ?? []
            for parameter in canonicalRows {
                let name = try Fields.requiredString(parameter["field_key"], "canonical card field")
                guard seen.insert(name).inserted, parameter["source_ref"] == row["ref"],
                      Fields.nonNull(parameter["target_ref"]) == nil, parameter["namespace"] == .string("sts2.dynamic_vars")
                else {
                    throw ObservationProjectionError("invalid canonical card parameter binding")
                }
                let actual = try Fields.parameter(parameter, scope: "canonical")
                if let declared = expected.first(where: { $0["native_name"] == .string(name) }) {
                    if actual["value"]?["state"] == .string("known") && declared["value"]?["state"] == .string("known") {
                        guard actual["native_type"] == declared["native_type"], actual["value"] == declared["value"] else {
                            throw ObservationProjectionError("canonical card parameter disagrees with the bound definition \(name)")
                        }
                    } else if actual["native_type"] != declared["native_type"] || actual["value"]?["state"] != declared["value"]?["state"] {
                        retain = true
                    }
                } else {
                    retain = true
                }
            }
            if retain { value["canonical_parameters"] = try Fields.parameterSet(canonicalRows, scope: "canonical") }
        }
        return .object(value)
    }

    private static func parameterOrder(_ lhs: JSONValue, _ rhs: JSONValue) -> Bool {
        for field in ["producer", "native_name", "native_type", "binding_kind"] {
            let left = lhs[field]?.stringValue ?? ""
            let right = rhs[field]?.stringValue ?? ""
            if left != right { return Fields.utf16Order(left, right) }
        }
        return false
    }

    private static func keywords(_ value: JSONValue?) throws -> JSONValue {
        guard let rows = value?.arrayValue else { return Fields.absent }
        let words = try rows.map { try Fields.requiredString($0, "card keyword") }
        return Fields.known(.array(words.sorted(by: Fields.utf16Order).map(JSONValue.string)))
    }

    private static func effect(_ row: JSONValue?, display: JSONValue?, enchantment: Bool) throws -> JSONValue {
        guard let row else { return Fields.absent }
        if row == .null { return Fields.known(.null) }
        var value: [String: JSONValue] = [
            "definition": try Fields.string(row["kind"]), "amount": try Fields.int(row["amount"], missing: Fields.inapplicable),
            "title": Fields.publicText(display),
        ]
        if enchantment {
            let displayed: JSONValue
            switch row["stats_availability"] {
            case .string("unknown"):
                if row["stats"]?.arrayValue?.isEmpty == false {
                    throw ObservationProjectionError("unknown enchantment description includes parameters")
                }
                displayed = Fields.unknown
            case .string("known"):
                guard let stats = row["stats"]?.arrayValue,
                      stats.allSatisfy({ $0["scope"] == .string("instance") && $0["source_ref"] == row["ref"] }) else {
                    throw ObservationProjectionError("enchantment parameters disagree with their public description")
                }
                displayed = stats.isEmpty ? Fields.known(.array([])) : try Fields.parameterSet(stats, scope: "instance")
            case nil: displayed = Fields.absent
            default: throw ObservationProjectionError("invalid enchantment description availability")
            }
            value["status"] = try Fields.string(row["status"])
            value["description_key"] = try Fields.string(row["description_key"])
            value["description_parameters"] = displayed
        }
        return Fields.known(.object(value))
    }

    private static func highlights(_ row: JSONValue, pets: Set<String>) throws -> JSONValue {
        guard row["zone"] == .string("hand") else { return Fields.inapplicable }
        guard let raw = row["target_highlights"] else { return Fields.absent }
        guard let values = raw.arrayValue else { throw ObservationProjectionError("invalid card target highlights") }
        var seen = Set<String>()
        return try Fields.known(.array(values.map { value in
            let ref = try Fields.requiredString(value, "target highlight reference")
            guard seen.insert(ref).inserted else { throw ObservationProjectionError("invalid card target highlights") }
            if ref == "player" { return .object(["kind": .string("player")]) }
            guard pets.contains(ref) else {
                throw ObservationProjectionError("card highlight references a nonpublic creature")
            }
            return .object(["kind": .string("creature"), "key": .string(ref)])
        }))
    }

    private static func previews(_ row: JSONValue, display: JSONValue?, enemies: [Int: JSONValue], pets: Set<String>)
        throws -> JSONValue {
        guard row["zone"] == .string("hand") else { return Fields.inapplicable }
        var summaries = [String: JSONValue]()
        var order = [String]()
        let summariesWire = Fields.nonNull(row["damage_by_target"]) ?? display?["damage_by_target"]
        if let summariesWire, summariesWire != .null, summariesWire.arrayValue == nil {
            throw ObservationProjectionError("invalid public attack summaries")
        }
        for summary in summariesWire?.arrayValue ?? [] {
            guard let index = summary["target_index"]?.intValue, let target = enemies[index]?["ref"]?.stringValue,
                  Fields.nonNull(summary["target_ref"]).map({ $0 == .string(target) }) ?? true,
                  summaries[target] == nil else {
                throw ObservationProjectionError("attack summary target does not match a public enemy")
            }
            summaries[target] = try Fields.known(.object([
                "per_hit": Fields.int(summary["damage"]),
                "hits": Fields.int(Fields.nonNull(summary["repeat"]) ?? summary["hits"]),
                "total_damage": Fields.int(summary["total_damage"]),
            ]))
            order.append(target)
        }
        let creatures = Set(enemies.values.compactMap { $0["ref"]?.stringValue }).union(pets)
        let stats = row["stats"]?.arrayValue
        var previews = [JSONValue]()
        var seen = Set<String>()
        for stat in stats ?? [] {
            guard let scope = stat["scope"]?.stringValue,
                  scope == "untargeted_preview" || scope == "targeted_preview" else { continue }
            let target = Fields.nonNull(stat["target_ref"])
            guard let kind = stat["preview_kind"]?.stringValue, kind == "normal" || kind == "multi_creature_targeting" else {
                throw ObservationProjectionError("invalid public preview kind")
            }
            let signature = try canonicalJSON(.array([.string(scope), target ?? .null, .string(kind)]))
            if !seen.insert(signature).inserted { continue }
            var preview: [String: JSONValue] = [
                "kind": .string(kind), "scope": .string(scope), "face": Fields.absent,
            ]
            if scope == "untargeted_preview" {
                guard target == nil else { throw ObservationProjectionError("untargeted preview has a target") }
            } else {
                guard let ref = target?.stringValue, ref == "player" || creatures.contains(ref) else { continue }
                preview["target"] = ref == "player" ? .object(["kind": .string("player")])
                    : .object(["kind": .string("creature"), "key": .string(ref)])
                let summary = kind == "multi_creature_targeting" ? summaries.removeValue(forKey: ref) : nil
                preview["attack_summary"] = summary ?? Fields.absent
            }
            preview["parameters"] = try Fields.parameterSet(stats, scope: scope, target: target, kind: kind)
            previews.append(.object(preview))
        }
        for target in order {
            guard let summary = summaries[target] else { continue }
            previews.append(.object([
                "kind": .string("multi_creature_targeting"), "scope": .string("targeted_preview"),
                "target": .object(["kind": .string("creature"), "key": .string(target)]),
                "face": Fields.absent, "parameters": Fields.absent, "attack_summary": summary,
            ]))
        }
        return previews.isEmpty ? Fields.absent : Fields.known(.array(previews))
    }

    private static func views(_ row: JSONValue, description: JSONValue, display: JSONValue?) throws -> JSONValue {
        guard let upgraded = Fields.nonNull(row["after_upgrade"]) ?? Fields.nonNull(display?["after_upgrade"]) else {
            return display?["after_upgrade"] == .null ? Fields.known(.array([])) : Fields.absent
        }
        func checkedKeywords(_ raw: JSONValue?) throws -> Set<String> {
            guard let raw, let list = raw.arrayValue else {
                if raw == nil { return [] }
                throw ObservationProjectionError("invalid upgrade preview keywords")
            }
            let strings = Set(list.compactMap(\.stringValue))
            guard strings.count == list.count, strings.isSubset(of: publicKeywords) else {
                throw ObservationProjectionError("invalid upgrade preview keywords")
            }
            return strings
        }
        let added = try checkedKeywords(Fields.nonNull(upgraded["added_keywords"]))
        let removed = try checkedKeywords(Fields.nonNull(upgraded["removed_keywords"]))
        let prior = description["keywords"]?["value"]?.arrayValue.map { Set($0.compactMap(\.stringValue)) }
        let delta = prior.map { $0.subtracting(removed).union(added) }
        let full = try upgraded["keywords"].map(checkedKeywords)
        if let full, let delta, upgraded["added_keywords"] != nil || upgraded["removed_keywords"] != nil,
           full != delta {
            throw ObservationProjectionError("upgrade keyword list and changes disagree")
        }
        let keywords = (full ?? delta).map { Fields.known(.array($0.sorted(by: Fields.utf16Order).map(JSONValue.string))) }

        let fields = Fields.nonNull(upgraded["stats"]) ?? .object([:])
        let overrides = Fields.nonNull(upgraded["exact_stats"]) ?? .object([:])
        let exact = upgraded["stats_encoding"] == .string("decimal_number_with_overrides_v1")
        guard fields.objectValue != nil, let overrideRows = overrides.objectValue,
              exact || (upgraded["stats_encoding"] == nil && upgraded["exact_stats"] == nil) else {
            throw ObservationProjectionError("invalid upgrade preview encoding")
        }
        for (key, value) in overrideRows {
            let decimal = try Fields.exactDecimal(value.stringValue)
            guard let number = fields[key]?.numberValue, Double(decimal) == number else {
                throw ObservationProjectionError("upgrade exact parameter disagrees with its compatibility number")
            }
        }
        var variables = [JSONValue]()
        for stat in row["stats"]?.arrayValue ?? []
        where stat["scope"] == .string("instance_base") && stat["metadata"]?["value_kind"] == nil {
            guard let name = stat["field_key"]?.stringValue, let field = fields[name.lowercased()] else { continue }
            guard let number = field.numberValue, number.isFinite, var variable = stat.objectValue else {
                throw ObservationProjectionError("invalid upgrade preview parameter")
            }
            if !exact {
                variable["availability"] = .string("unknown")
                variable["value"] = .null
            } else if let override = overrides[name.lowercased()] {
                variable["availability"] = .string("known")
                variable["value"] = override
            } else {
                let safeInteger = field.intValue != nil && abs(number) <= 9_007_199_254_740_991
                let scaledFraction = abs(number) <= 1_000_000_000 && (number * 16).rounded(.towardZero) == number * 16
                guard safeInteger || scaledFraction else {
                    throw ObservationProjectionError("missing exact upgrade parameter override")
                }
                variable["availability"] = .string("known")
                variable["value"] = .string(try canonicalJSON(field))
            }
            variables.append(.object(variable))
        }
        var result = description.objectValue ?? [:]
        let cost = upgraded["cost_kind"], star = upgraded["star_cost_kind"]
        result["cost"] = .object([
            "kind": try Fields.string(cost),
            "amount": try Fields.int(upgraded["cost"], missing: cost == .string("unplayable") ? Fields.inapplicable : Fields.unknown),
        ])
        result["star_cost"] = star == .string("not_applicable") ? .object(["kind": Fields.inapplicable, "amount": Fields.inapplicable])
            : .object(["kind": try Fields.string(star), "amount": try Fields.int(upgraded["star_cost"])])
        result["upgrade"] = description["upgrade"]?["value"]?.intValue.map { Fields.known(.number(Double($0 + 1))) } ?? Fields.absent
        result["keywords"] = keywords ?? Fields.absent
        result["parameters"] = try Fields.parameters(.array(variables), owner: row["ref"]?.stringValue)
        result["enchantment"] = Fields.absent
        result["affliction"] = Fields.absent
        result["face"] = Fields.face(display?["name"], upgraded["description"])
        return Fields.known(.array([.object([
            "variant": .string("upgrade"),
            "certainty": .string(Fields.nonNull(row["after_upgrade"]) == nil ? "canonical_preview" : "exact_preview"),
            "card": .object(result), "tips": Fields.absent,
        ])]))
    }

    static func detachedFacts(_ card: JSONValue, enchantment: JSONValue? = nil) throws -> JSONValue {
        let enumerations: [String: Set<String>] = [
            "card_type": ["Attack", "Curse", "None", "Power", "Quest", "Skill", "Status"],
            "rarity": Set(rarityOrder),
            "target_type": ["AllAllies", "AllEnemies", "AnyAlly", "AnyEnemy", "AnyPlayer", "None", "Osty", "RandomEnemy", "Self", "TargetedNoCreature"],
            "cost_kind": ["fixed", "x", "unplayable"],
            "star_cost_kind": ["fixed", "x", "not_applicable"],
        ]
        guard let kind = card["kind"]?.stringValue, kind.hasPrefix("CARD."), kind.count > 5,
              enumerations.allSatisfy({ field, values in card[field]?.stringValue.map(values.contains) == true }),
              let keywords = card["keywords"]?.arrayValue,
              keywords.allSatisfy({ $0.stringValue.map(publicKeywords.contains) == true }),
              Set(keywords.compactMap(\.stringValue)).count == keywords.count,
              ["name", "description"].allSatisfy({ card[$0] == .null || card[$0]?.stringValue != nil })
        else { throw ObservationProjectionError("invalid public card result") }
        guard let upgrade = card["upgrade"]?.intValue, upgrade >= 0, Int32(exactly: upgrade) != nil,
              let replay = card["replay_count"]?.intValue, replay >= 0, Int32(exactly: replay) != nil else {
            throw ObservationProjectionError("invalid public card result amount")
        }
        for prefix in ["", "star_"] {
            let kind = card["\(prefix)cost_kind"], cost = card["\(prefix)cost"]
            if kind == .string("fixed") {
                guard let amount = cost?.intValue, amount >= 0, Int32(exactly: amount) != nil else {
                    throw ObservationProjectionError("invalid public card result cost")
                }
            } else if cost != .null {
                throw ObservationProjectionError("invalid public card result cost")
            }
        }
        let fields = ["kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost", "star_cost_kind", "star_cost", "keywords"]
        var row = Dictionary(uniqueKeysWithValues: fields.compactMap { field in card[field].map { (field, $0) } })
        row["enchantment"] = enchantment
        var display = [String: JSONValue]()
        display["name"] = card["name"]
        display["description"] = card["description"]
        display["enchantment"] = enchantment?["name"]
        return try facts(.object(row), display: .object(display), replayCount: replay == 0 ? .null : .number(Double(replay)))
    }
}
