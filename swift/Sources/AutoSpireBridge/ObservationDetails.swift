import AutoSpireCore
import Foundation

private typealias Fields = ObservationFields

extension ObservationFields {
    private static let emphasis = [
        "gold": "highlight", "blue": "highlight", "purple": "highlight",
        "green": "positive", "red": "negative", "gray": "disabled", "grey": "disabled",
    ]
    private static let markup = try! NSRegularExpression(pattern: #"\[(/?)([a-z][a-z0-9_-]*)(?:=[^\]]*)?\]"#, options: [.caseInsensitive])

    static func publicText(_ value: JSONValue?) -> JSONValue {
        guard let text = value?.stringValue,
              text.range(of: #"\{[^}]+\}"#, options: .regularExpression) == nil
        else { return absent }

        var runs = [JSONValue]()
        var tags = [String]()
        func append(_ text: Substring) {
            guard !text.isEmpty else { return }
            let style = tags.reversed().compactMap { emphasis[$0] }.first ?? "plain"
            if let last = runs.last, last["kind"] == .string("text"), last["emphasis"] == .string(style),
               let previous = last["text"]?.stringValue {
                runs.removeLast()
                runs.append(.object(["kind": .string("text"), "text": .string(previous + text), "emphasis": .string(style)]))
            } else {
                runs.append(.object(["kind": .string("text"), "text": .string(String(text)), "emphasis": .string(style)]))
            }
        }

        var cursor = text.startIndex
        for match in markup.matches(in: text, range: NSRange(text.startIndex..<text.endIndex, in: text)) {
            guard let range = Range(match.range, in: text), range.lowerBound >= cursor,
                  let nameRange = Range(match.range(at: 2), in: text)
            else { continue }
            append(text[cursor..<range.lowerBound])
            let closing = match.range(at: 1).length != 0
            let name = text[nameRange]
            let tag = name.lowercased()
            let end = text.range(of: "[/\(name)]", range: range.upperBound..<text.endIndex)
            cursor = range.upperBound
            if closing, let index = tags.lastIndex(of: tag) {
                tags.remove(at: index)
            } else if !closing, let end {
                if tag == "img" || tag == "icon" {
                    let icon = text[range.upperBound..<end.lowerBound]
                    if !icon.isEmpty {
                        runs.append(.object(["kind": .string("icon"), "icon": .string(String(icon)), "label": absent]))
                    }
                    cursor = end.upperBound
                } else {
                    tags.append(tag)
                }
            } else {
                append(text[range])
            }
        }
        append(text[cursor...])
        return known(.array(runs))
    }

    static func face(_ title: JSONValue?, _ description: JSONValue? = nil, notes: JSONValue = absent) -> JSONValue {
        let title = publicText(title)
        let description = publicText(description)
        if title == absent && description == absent && notes == absent { return absent }
        return known(inline(.object(["title": title, "description": description, "notes": notes])))
    }
}

extension ObservationInput {
    func playerFields(powers: [String: [JSONValue]]) throws -> [String: JSONValue] {
        var player = try playerHealth()
        player["character"] = try Fields.string(wire["character"])
        for field in ["ascension", "act", "floor"] {
            player[field] = try Fields.int(context[field])
        }
        player["act_definition"] = try Fields.string(context["act_id"])
        player["total_floor"] = try topBarFloor()
        for field in ["block", "gold", "max_potion_count"] {
            player[field] = try Fields.int(rawPlayer[field])
        }
        player["relics"] = try Fields.entries(wire["relics"], relicFields)
        player["potions"] = try Fields.entries(wire["potions"], potionFields)
        player["powers"] = powerOwners(powers, "player")
        return player
    }

    func combat(cards: ObservationCards, powers: [String: [JSONValue]]) throws -> JSONValue {
        let queue = try visibleCombatQueue()
        guard var fields = cards.combat else { return Fields.inapplicable }
        fields["visible_queue"] = queue
        fields["player_turn"] = try Fields.int(wire["player_turn"])
        fields["energy"] = try Fields.int(frame["energy"])
        fields["max_energy"] = try Fields.int(frame["max_energy"])
        fields["stars"] = try Fields.int(wire["stars"], missing: Fields.inapplicable)
        fields["orb_slots"] = try Fields.int(wire["orb_slots"])
        fields["pets"] = try Fields.entries(wire["pets"]) { row in
            let key = try Fields.requiredString(row["ref"], "pet reference")
            var pet = try creatureHealth(row, display: nil)
            pet["key"] = .string(key)
            pet["definition"] = try Fields.string(row["kind"])
            pet["block"] = try Fields.int(row["block"])
            pet["alive"] = try Fields.bool(row["alive"])
            pet["powers"] = powerOwners(powers, key)
            return .object(pet)
        }
        fields["orbs"] = try Fields.entries(wire["orbs"]) { row in
            .object([
                "definition": try Fields.string(row["kind"]), "position": try Fields.int(row["position"]),
                "passive": try Fields.int(row["passive"]), "evoke": try Fields.int(row["evoke"]),
                "numeric_labels": try Fields.string(row["numeric_labels"]),
            ])
        }
        return Fields.known(.object(fields))
    }

    func battle(powers: [String: [JSONValue]]) throws -> JSONValue {
        let retained = try retainedEnemyBodies()
        guard let enemies = wire["enemies"]?.arrayValue else {
            if phase == "combat_play" { throw ObservationProjectionError("combat has no enemy publication") }
            return Fields.inapplicable
        }
        let displayed = try Fields.indexed(frame["enemies"]?.arrayValue ?? [])
        let rows: [JSONValue] = try enemies.map { row in
            let key = try Fields.requiredString(row["ref"], "enemy reference")
            let display = row["index"]?.intValue.flatMap { displayed[$0] }
            var facts = try creatureHealth(row, display: display)
            let intents = Fields.nonNull(row["intents"]) ?? display?["intents"]
            facts["key"] = .string(key)
            facts["definition"] = try Fields.string(row["kind"])
            facts["block"] = try Fields.int(Fields.nonNull(row["block"]) ?? display?["block"])
            facts["position"] = try Fields.int(row["index"])
            facts["slot"] = row["slot"] == .null ? Fields.known(.null) : try Fields.string(row["slot"])
            facts["powers"] = powerOwners(powers, key)
            facts["intents"] = try Fields.entries(intents, intentFields)
            facts["intends_attack"] = try Fields.bool(Fields.nonNull(row["intends_attack"]) ?? display?["intends_attack"])
            if row["held_card_faces"] != nil {
                facts["held_card_faces"] = try heldEnemyCardFaces(row)
            }
            return .object(facts)
        }
        return Fields.known(.object([
            "round": try Fields.int(frame["round"]),
            "phase": phase == "combat_play" ? Fields.known(.string("player")) : Fields.absent,
            "retained_enemy_bodies": retained, "enemies": Fields.known(.array(rows)),
        ]))
    }

    private func visibleCombatQueue() throws -> JSONValue {
        if frame["visible_queue"] != nil {
            throw ObservationProjectionError("visible queue belongs to the authoritative combat publication")
        }
        guard let queue = wire["visible_queue"] else { return Fields.absent }
        guard phase == "combat_play", activeCombat, queue == .array([]) else {
            throw ObservationProjectionError("invalid native visible combat queue")
        }
        return publication.isRecovered ? Fields.absent : Fields.known(.array([]))
    }

    private func retainedEnemyBodies() throws -> JSONValue {
        if frame["retained_enemy_bodies"] != nil {
            throw ObservationProjectionError("retained enemy bodies belong to the authoritative combat publication")
        }
        guard let retained = wire["retained_enemy_bodies"] else { return Fields.absent }
        guard phase == "combat_play", !publication.isRecovered, wire["visible_queue"] == .array([]),
              retained.objectValue?.count == 2, retained["source"] == .string("native_visible_body_v1"),
              let enemies = wire["enemies"]?.arrayValue, let bodies = retained["bodies"]?.arrayValue else {
            throw ObservationProjectionError("invalid native retained enemy body scope")
        }
        var seen = Set(enemies.compactMap { $0["ref"]?.stringValue })
        return try Fields.known(.array(bodies.map { row in
            let ref = try Fields.requiredString(row["ref"], "retained enemy reference")
            guard row.objectValue?.count == 3, seen.insert(ref).inserted,
                  let kind = row["kind"]?.stringValue, kind.wholeMatch(of: /MONSTER\.[A-Z][A-Z0-9_]*/) != nil,
                  let slot = row["slot"], slot == .null || (slot.stringValue?.isEmpty == false)
            else {
                throw ObservationProjectionError("invalid native retained enemy body")
            }
            return .object(["key": .string(ref), "definition": Fields.known(.string(kind)), "slot": Fields.known(slot)])
        }))
    }

    private func heldEnemyCardFaces(_ enemy: JSONValue) throws -> JSONValue {
        guard phase == "combat_play", !publication.isRecovered, wire["visible_queue"] == .array([]),
              enemy["kind"] == .string("MONSTER.THIEVING_HOPPER"),
              let publication = enemy["held_card_faces"], publication.objectValue?.count == 2,
              publication["source"] == .string("native_local_swipe_v1"),
              let cards = publication["cards"]?.arrayValue else {
            throw ObservationProjectionError("invalid native Hopper held card scope")
        }
        let swipes = wire["effects"]?.arrayValue?.filter {
            $0["kind"] == .string("POWER.SWIPE_POWER") && $0["owner"] == enemy["ref"]
        }.count ?? 0
        guard cards.count <= swipes else {
            throw ObservationProjectionError("native Hopper held cards lack their current Swipe instance")
        }
        let fields: Set<String> = ["kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost",
                                   "star_cost_kind", "star_cost", "keywords", "replay_count", "name", "description"]
        return try Fields.known(.array(cards.map { card in
            guard let keys = card.objectValue?.keys, Set(keys) == fields,
                  ["name", "description"].allSatisfy({
                      card[$0] == .null || Fields.publicText(card[$0]) != Fields.absent
                  }) else {
                throw ObservationProjectionError("invalid native Hopper held card face")
            }
            return try ObservationCards.detachedFacts(card)
        }))
    }

    private func playerHealth() throws -> [String: JSONValue] {
        let hp = try Fields.int(rawPlayer["hp"])
        let maxHp = try Fields.int(rawPlayer["max_hp"])
        guard let bar = wire["player_health"] else {
            return ["hp": hp, "max_hp": maxHp, "hp_display": Fields.absent, "lethal_cues": Fields.absent]
        }
        guard bar.objectValue?.count == 2, bar["hp_visibility"] != nil, bar["lethal_cues"] != nil else {
            throw ObservationProjectionError("invalid native player health bar")
        }
        let cues = try lethalCues(bar, hp: rawPlayer["hp"], maxHp: rawPlayer["max_hp"])
        return ["hp": hp, "max_hp": maxHp, "hp_display": cues == Fields.absent ? Fields.absent
            : Fields.known(.string("normal")), "lethal_cues": cues]
    }

    private func creatureHealth(_ row: JSONValue, display: JSONValue?) throws -> [String: JSONValue] {
        let cues = try lethalCues(row, hp: row["hp"], maxHp: row["max_hp"])
        let hp = Fields.nonNull(row["hp"]) ?? display?["hp"]
        let maxHp = Fields.nonNull(row["max_hp"]) ?? display?["max_hp"]
        let rawVisibility = Fields.nonNull(row["hp_visibility"]) ?? display?["hp_visibility"]
        if let rawVisibility, rawVisibility.stringValue == nil {
            throw ObservationProjectionError("unknown creature health visibility")
        }
        switch rawVisibility?.stringValue {
        case nil:
            return ["hp": Fields.absent, "max_hp": Fields.absent, "hp_display": Fields.absent, "lethal_cues": Fields.absent]
        case "dead", "hidden", "infinite_without_numbers":
            guard Fields.nonNull(hp) == nil, Fields.nonNull(maxHp) == nil else {
                throw ObservationProjectionError("numbers supplied on a hidden creature health bar")
            }
            if rawVisibility == .string("dead") {
                return ["hp": Fields.inapplicable, "max_hp": Fields.inapplicable,
                        "hp_display": Fields.inapplicable, "lethal_cues": Fields.inapplicable]
            }
            return ["hp": Fields.unknown, "max_hp": Fields.unknown,
                    "hp_display": Fields.known(rawVisibility ?? .string("hidden")), "lethal_cues": Fields.absent]
        case "numbers", "normal", "infinite_with_numbers":
            let infinite = rawVisibility == .string("infinite_with_numbers")
            return ["hp": try Fields.int(hp), "max_hp": try Fields.int(maxHp),
                    "hp_display": Fields.known(.string(infinite ? "infinite_with_numbers" : "normal")), "lethal_cues": cues]
        default:
            throw ObservationProjectionError("unknown creature health visibility")
        }
    }

    private func lethalCues(_ row: JSONValue, hp: JSONValue?, maxHp: JSONValue?) throws -> JSONValue {
        guard let provided = row["lethal_cues"] else { return Fields.absent }
        guard wire["health_bar_cues_source"] == .string("native_health_bar_v1"),
              row["hp_visibility"] == .string("numbers"), row["alive"] != .bool(false),
              let amount = hp?.intValue, amount > 0, maxHp?.intValue != nil,
              let cues = provided.arrayValue, cues.count <= 1,
              cues.allSatisfy({ $0 == .string("poison") || $0 == .string("doom") }) else {
            throw ObservationProjectionError("invalid native health bar warning")
        }
        return publication.isRecovered ? Fields.absent : Fields.known(provided)
    }

    private func intentFields(_ row: JSONValue) throws -> JSONValue {
        let kind = row["type"] == .string("DebuffStrong") ? .string("Debuff") : row["type"]
        let attacks = kind == .string("Attack") || kind == .string("DeathBlow")
        let damage = attacks ? try Fields.int(row["damage"]) : Fields.inapplicable
        let hits: JSONValue
        if attacks {
            hits = row["hits"] == nil && damage["state"] == .string("known")
                ? Fields.known(.number(1)) : try Fields.int(row["hits"])
        } else {
            hits = Fields.inapplicable
        }
        let hasStatusCount = row["card_count"] != nil || row["status_card_count"] != nil || kind == .string("StatusCard")
        return .object([
            "kind": try Fields.string(kind), "damage": damage, "hits": hits,
            "total_damage": attacks ? try Fields.int(row["total_damage"]) : Fields.inapplicable,
            "status_card_count": hasStatusCount ? try Fields.int(Fields.nonNull(row["card_count"]) ?? row["status_card_count"])
                : Fields.inapplicable,
        ])
    }

    func powersByOwner() throws -> [String: [JSONValue]] {
        var owners = [String: [JSONValue]]()
        for row in wire["effects"]?.arrayValue ?? [] {
            let owner = try Fields.requiredString(row["owner"], "power owner")
            let parameters = try powerParameters(row)
            let power: JSONValue = .object([
                "definition": try Fields.string(row["kind"]),
                "stack_type": try Fields.string(row["stack_type"]), "power_type": try Fields.string(row["power_type"]),
                "amount": row["stack_type"] == .string("Counter") ? try Fields.int(row["amount"]) : Fields.inapplicable,
                "parameters": parameters,
            ])
            owners[owner, default: []].append(power)
        }
        return owners
    }

    private func powerOwners(_ powers: [String: [JSONValue]], _ owner: String) -> JSONValue {
        wire["effects"]?.arrayValue == nil ? Fields.absent : Fields.known(.array(powers[owner] ?? []))
    }

    private func powerParameters(_ row: JSONValue) throws -> JSONValue {
        guard publication.powerValuesSource != nil else { return Fields.missingParameters }
        let ref = try Fields.requiredString(row["ref"], "native power reference")
        guard let stats = row["stats"]?.arrayValue else {
            throw ObservationProjectionError("missing native power parameters")
        }
        for stat in stats {
            guard stat["source_ref"] == .string(ref), Fields.nonNull(stat["target_ref"]) == nil else {
                throw ObservationProjectionError("invalid native power tooltip parameter")
            }
            if stat["namespace"] == .string("sts2.power_tooltip") {
                guard stat["field_key"] == .string("Amount"), stat["native_type"] == .string("System.Int32"),
                      stat["scope"] == .string("instance"), stat["availability"] == .string("known"),
                      stat["metadata"]?["value_kind"] == nil else {
                    throw ObservationProjectionError("invalid native power tooltip Amount")
                }
            } else {
                guard stat["namespace"] == .string("sts2.dynamic_vars"), stat["scope"] == .string("instance_base"),
                      row["kind"] != .string("POWER.THIEVERY_POWER") || stat["field_key"] != .string("Gold") else {
                    throw ObservationProjectionError("invalid native power tooltip parameter")
                }
            }
        }
        return try Fields.parameters(.array(stats), owner: ref, completeBase: true)
    }

    private func inventoryParameters(_ row: JSONValue) throws -> JSONValue {
        guard publication.inventoryValuesSource != nil else { return Fields.missingParameters }
        let ref = try Fields.requiredString(row["ref"], "inventory reference")
        guard let stats = row["stats"]?.arrayValue, stats.allSatisfy({
            $0["source_ref"] == .string(ref) && $0["scope"] == .string("instance_base")
                && $0["namespace"] == .string("sts2.dynamic_vars") && Fields.nonNull($0["target_ref"]) == nil
        }) else {
            throw ObservationProjectionError("invalid native held inventory parameters")
        }
        return .object([
            "instance_base": stats.isEmpty ? Fields.known(.array([])) : try Fields.parameterSet(stats, scope: "instance_base"),
            "instance": Fields.absent,
        ])
    }

    private func relicFields(_ row: JSONValue) throws -> JSONValue {
        let wax = row["wax"], melted = row["melted"]
        guard (wax == nil && melted == nil) || (wax?.boolValue != nil && melted?.boolValue != nil) else {
            throw ObservationProjectionError("invalid native relic appearance")
        }
        return .object([
            "definition": try Fields.string(row["kind"]), "status": try Fields.string(row["status"]),
            "counter": try Fields.int(row["counter"], missing: Fields.inapplicable), "stack_count": Fields.absent,
            "wax": try Fields.bool(wax), "melted": try Fields.bool(melted), "parameters": try inventoryParameters(row),
        ])
    }

    private func potionFields(_ row: JSONValue) throws -> JSONValue {
        .object([
            "key": .string(try Fields.requiredString(row["ref"], "potion reference")),
            "definition": try Fields.string(row["kind"]), "target_type": try Fields.string(row["target_type"]),
            "usage": try Fields.string(row["usage"]), "position": try Fields.int(row["slot"]),
            "parameters": try inventoryParameters(row),
        ])
    }
}
