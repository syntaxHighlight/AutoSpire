import AutoSpireCore
@testable import AutoSpireModel
import Testing

@Test func settledSingletonsProduceTypedTargetsAndOmitUnchangedHistory() throws {
    let before = try scene(
        hp: .number(42), energy: .number(3), piles: ["discard": .number(0)]
    )
    let after = try scene(
        hp: .number(38), energy: .number(1), piles: ["discard": .number(1)]
    )
    let player = EntityAddress(collection: "player", index: 0)
    let combat = EntityAddress(collection: "combat", index: 0)
    let coverage = CombatLabelCoverage(fields: [player: ["hp", "max_potion_count"], combat: ["energy", "pile_counts"]])
    let transition = TransitionRecords(before: before, after: after, combatCoverage: coverage)
    #expect(transition.labels[player] == after.entity(at: player).map { .entity($0.record) })
    #expect(transition.labels[combat] == after.entity(at: combat).map { .entity($0.record) })
    #expect(transition.changes.count == 2)
    #expect(transition.historyRecords.map(\.kind) == ["difference.replace", "difference.replace"])
    #expect(TransitionRecords(before: before, after: before).historyRecords.isEmpty)
    #expect(TransitionRecords(before: before, after: before, combatCoverage: coverage).labels[player]
        == .entity(before.entity(at: player)!.record))
}

@Test func verifiedPotionSlotsSeparateEmptyUnknownAndRandomAcquisition() throws {
    let original = try scene(potions: [potion(key: "old-reference", position: 1, definition: "POTION.FIRE")])
    let empty = try scene(potions: [])
    let slot = EntityAddress(collection: "inventory.potion_slots", index: 1)
    let cleared = TransitionRecords(before: original, after: empty)
    guard case .entity(let emptySlot)? = cleared.labels[slot] else {
        Issue.record("The established slot should target a known empty slot")
        return
    }
    #expect(emptySlot.fields["definition"] == known(.null))

    let found = try scene(potions: [potion(key: "new-reference", position: 1, definition: "POTION.FIRE")])
    let random = TransitionRecords(before: empty, after: found)
    #expect(random.labels[slot] == nil)
    #expect(random.changes.count == 1)
    let purchased = TransitionRecords(before: empty, after: found, knownPotionAcquisition: "POTION.FIRE")
    #expect(purchased.labels[slot] == found.entity(at: slot).map { .entity($0.record) })

    let twoFound = try scene(potions: [
        potion(key: "first-new-reference", position: 0, definition: "POTION.FIRE"),
        potion(key: "second-new-reference", position: 1, definition: "POTION.FIRE"),
    ])
    let ambiguous = TransitionRecords(before: empty, after: twoFound, knownPotionAcquisition: "POTION.FIRE")
    #expect(ambiguous.labels[EntityAddress(collection: "inventory.potion_slots", index: 0)] == nil)
    #expect(ambiguous.labels[slot] == nil)

    let missing: JSONValue = .object(["state": .string("not_provided")])
    let hidden = try scene(potionObservation: missing)
    let hiddenDifference = TransitionRecords(before: original, after: hidden)
    #expect(hiddenDifference.labels[slot] == nil)
    #expect(hiddenDifference.changes.contains {
        if case .replaceCollection(collection: "inventory.potion_slots", before: .known, after: .unavailable) = $0 {
            return true
        }
        return false
    })
}

@Test func deckGroupsUseTheirFullPublicDescriptionApartFromCount() throws {
    let strike = group(definition: "CARD.STRIKE", upgrade: 0, count: 2)
    let strikeUpgraded = group(definition: "CARD.STRIKE", upgrade: 1, count: 1)
    let defend = group(definition: "CARD.DEFEND", upgrade: 0, count: 1)
    let before = try scene(deck: [strike, strikeUpgraded])
    let after = try scene(deck: [defend, group(definition: "CARD.STRIKE", upgrade: 0, count: 3)])
    let result = TransitionRecords(before: before, after: after)

    let first = EntityAddress(collection: "deck", index: 0)
    let second = EntityAddress(collection: "deck", index: 1)
    let afterStrike = after.entity(at: second)!.record
    #expect(result.labels[first] == .entity(afterStrike))
    #expect(result.labels[second] == .symbol(.delete))
    #expect(result.changes == [
        .replace(address: first, before: before.entity(at: first)!.record, after: afterStrike),
        .remove(address: second, before: before.entity(at: second)!.record),
        .add(address: first, after: after.entity(at: first)!.record),
    ])
}

@Test func opaqueAliasesNeverProveHandPlayOrEnemyContinuity() throws {
    let before = try scene(
        hand: [card(key: "same-hand", zone: "hand", upgrade: 0)],
        play: [card(key: "same-play", zone: "play", upgrade: 0)],
        enemies: [enemy(key: "same-enemy", hp: 10, power: 1)]
    )
    let after = try scene(
        hand: [card(key: "same-hand", zone: "hand", upgrade: 1)],
        play: [card(key: "same-play", zone: "play", upgrade: 1)],
        enemies: [enemy(key: "same-enemy", hp: 4, power: 2)]
    )
    let transition = TransitionRecords(before: before, after: after)
    #expect(transition.changes.compactMap { edit -> String? in
        if case .replaceCollection(let collection, .known, .known) = edit { return collection }
        return nil
    } == ["enemies", "hand", "play"])
    #expect(transition.labels[EntityAddress(collection: "enemies", index: 0)] == nil)
    let fact = transition.historyRecords.first { $0.fields["collection"] == .string("enemies") }
    #expect(fact?.fields["after"]?["value"]?[0]?["fields"]?["powers"]?["value"]?[0]?["fields"]?["amount"]
        == known(.number(2)))
    #expect(fact?.fields["after"]?["value"]?[0]?["fields"]?["key"] == nil)
}

@Test func provenContinuityPairsOrderedEntitiesAndMasksReorderedCollections() throws {
    let firstEnemy = enemy(key: "first", hp: 10)
    let secondEnemy = enemy(key: "second", hp: 20)
    let token = TransitionContinuity(hand: true, play: true, enemies: true)
    let before = try scene(
        hand: [card(key: "first-card", zone: "hand", upgrade: 0)],
        play: [card(key: "played", zone: "play", upgrade: 0)],
        enemies: [firstEnemy, secondEnemy]
    )
    let after = try scene(
        play: [card(key: "played", zone: "play", upgrade: 1)],
        enemies: [enemy(key: "second", hp: 12)]
    )
    let first = EntityAddress(collection: "enemies", index: 0)
    let second = EntityAddress(collection: "enemies", index: 1)
    let coverage = CombatLabelCoverage(fields: [second: ["hp", "block"]], removedEnemies: [first])
    let result = TransitionRecords(before: before, after: after, continuity: token, combatCoverage: coverage)
    #expect(result.labels[first] == .symbol(.delete))
    #expect(result.labels[second] == after.entity(at: first).map { .entity($0.record) })
    #expect(result.changes.contains(.remove(
        address: EntityAddress(collection: "hand", index: 0),
        before: before.entity(at: EntityAddress(collection: "hand", index: 0))!.record
    )))
    #expect(result.changes.contains {
        if case .replace(address: EntityAddress(collection: "play", index: 0), before: _, after: _) = $0 { return true }
        return false
    })

    let shuffled = try scene(enemies: [secondEnemy, firstEnemy])
    let reordered = TransitionRecords(
        before: before, after: shuffled, continuity: token, combatCoverage: coverage
    )
    #expect(reordered.labels[first] == nil)
    #expect(reordered.labels[second] == nil)
    #expect(reordered.changes.contains {
        if case .replaceCollection(collection: "enemies", before: .known, after: .known) = $0 { return true }
        return false
    })
}

@Test func unsupportedPoststateDoesNotChangeACoveredEntityTarget() throws {
    let before = try scene(enemies: [enemy(key: "foe", hp: 10, intentDamage: 6)])
    let knownDamage = try scene(enemies: [enemy(key: "foe", hp: 8, intentDamage: 6)])
    let changedIntent = try scene(enemies: [enemy(key: "foe", hp: 8, intentDamage: 14)])
    let onlyIntentChanged = try scene(enemies: [enemy(key: "foe", hp: 10, intentDamage: 14)])
    let proof = TransitionContinuity(enemies: true)
    let address = EntityAddress(collection: "enemies", index: 0)
    let unchanged = try #require(before.entity(at: address))
    let coverage = CombatLabelCoverage(fields: [address: ["hp", "block"]])
    let result = TransitionRecords(before: before, after: knownDamage, continuity: proof, combatCoverage: coverage)
    let other = TransitionRecords(before: before, after: changedIntent, continuity: proof, combatCoverage: coverage)
    let sameHP = TransitionRecords(before: before, after: onlyIntentChanged, continuity: proof, combatCoverage: coverage)

    var expected = unchanged.record.fields
    expected["hp"] = known(.number(8))
    #expect(result.labels[address] == .entity(EntityRecord(kind: "enemy", fields: expected)))
    #expect(other.labels[address] == result.labels[address])
    #expect(other.historyRecords != result.historyRecords)
    #expect(sameHP.labels[address] == .entity(unchanged.record))
    #expect(!sameHP.historyRecords.isEmpty)
}

@Test func selectedRelicProvidesOneSceneTargetWithGroundedIdle() throws {
    let definition = "RELIC.PUBLISHED"
    let knownRelic: JSONValue = .object([
        "definition": known(.string(definition)), "counter": known(.number(7)),
    ])
    let otherOutcome: JSONValue = .object([
        "definition": known(.string(definition)), "counter": known(.number(4)),
    ])
    let before = try shop(relics: known(.array([])))
    let acquired = try shop(relics: known(.array([knownRelic])))
    let acquiredWithOtherCounter = try shop(relics: known(.array([otherOutcome])))
    let address = EntityAddress(collection: "scene", index: 0)
    let target = DifferenceLabel.entity(EntityRecord(kind: "relic", fields: [
        "definition": known(.string(definition)),
    ]))
    let result = TransitionRecords(before: before, after: acquired, knownRelicAcquisition: definition)
    #expect(result.labels[address] == target)
    #expect(result.labels[EntityAddress(collection: "inventory.relics", index: 0)] == nil)
    #expect(TransitionRecords(
        before: before, after: acquiredWithOtherCounter, knownRelicAcquisition: definition
    ).labels[address] == target)
    #expect(TransitionRecords(before: before, after: before, knownRelicAcquisition: definition)
        .labels[address] == .symbol(.idle))
    #expect(TransitionRecords(before: before, after: acquired).labels[address] == nil)

    let duplicate = try shop(relics: known(.array([knownRelic, knownRelic])))
    #expect(TransitionRecords(before: before, after: duplicate, knownRelicAcquisition: definition)
        .labels[address] == nil)
    let unknown = try shop(relics: .object(["state": .string("unknown")]))
    #expect(TransitionRecords(before: before, after: unknown, knownRelicAcquisition: definition)
        .labels[address] == nil)
    #expect(TransitionRecords(before: acquired, after: acquired, knownRelicAcquisition: definition)
        .labels[address] == nil)
}

@Test func changedMapLayoutMasksPriorNodeAndPositionTargets() throws {
    let left: JSONValue = .object(["row": .number(0), "col": .number(1)])
    let right: JSONValue = .object(["row": .number(1), "col": .number(2)])
    let nodes: [JSONValue] = [.object(["position": left]), .object(["position": right])]
    func map(current: JSONValue, visited: [JSONValue], act: Int) -> JSONValue {
        known(.object([
            "layout": .object(["act": .number(Double(act)), "nodes": .array(nodes)]),
            "visited": known(.array(visited)), "current": known(current),
        ]))
    }
    let before = try scene(map: map(current: left, visited: [left], act: 1))
    let after = try scene(map: map(current: right, visited: [left, right], act: 1))
    let result = TransitionRecords(before: before, after: after)
    let node = EntityAddress(collection: "map.nodes", index: 1)
    let path = EntityAddress(collection: "map", index: 0)
    #expect(result.labels[node] == after.entity(at: node).map { .entity($0.record) })
    #expect(result.labels[path] == after.entity(at: path).map { .entity($0.record) })
    let newLayout = try scene(map: map(current: right, visited: [right], act: 2))
    let replacement = TransitionRecords(before: before, after: newLayout)
    #expect(replacement.labels[node] == nil)
    #expect(replacement.labels[path] == nil)
}

@Test func battleClosureUsesSceneEffectAndMasksRemovedRowTargets() throws {
    let before = try scene(enemies: [enemy(key: "last-monster", hp: 1)])
    let after = try SceneRecords(observation: .object([
        "player": .object(["hp": known(.number(40)), "combat": .object(["state": .string("not_applicable")])]),
        "scene": .object(["type": .string("rewards"), "battle": .object(["state": .string("not_applicable")])]),
    ]))
    let continuity = TransitionContinuity(enemies: true)
    let transition = TransitionRecords(
        before: before, after: after, continuity: continuity,
        combatCoverage: CombatLabelCoverage(closesCombat: true))
    let sceneAddress = EntityAddress(collection: "scene", index: 0)
    #expect(transition.labels[sceneAddress] == .symbol(.closeCombat))
    #expect(transition.labels[EntityAddress(collection: "enemies", index: 0)] == nil)
    #expect(TransitionRecords(before: before, after: after, continuity: continuity).labels[sceneAddress] == nil)
}

@Test func sceneBattleIdleRequiresAPubliclyContinuousEnemy() throws {
    let before = try scene(enemies: [enemy(key: "survivor", hp: 10)])
    let after = try scene(enemies: [enemy(key: "survivor", hp: 2)])
    let unrelated = try scene(enemies: [enemy(key: "later", hp: 2)])
    let address = EntityAddress(collection: "scene", index: 0)
    let proof = TransitionContinuity(enemies: true)
    let coverage = CombatLabelCoverage(closesCombat: false)
    #expect(TransitionRecords(before: before, after: after, continuity: proof, combatCoverage: coverage)
        .labels[address] == .symbol(.idle))
    #expect(TransitionRecords(before: before, after: after, continuity: proof).labels[address] == nil)
    #expect(TransitionRecords(before: before, after: after, combatCoverage: coverage).labels[address] == nil)
    #expect(TransitionRecords(before: before, after: unrelated, continuity: proof, combatCoverage: coverage)
        .labels[address] == nil)
}

@Test func survivingContinuityDoesNotSuperviseRandomCombatTargets() throws {
    // Block Potion can trigger Juggernaut's random enemy damage. Stable references
    // in both outcomes still provide real factual history.
    let original = try scene(
        enemies: [enemy(key: "left", hp: 12), enemy(key: "right", hp: 15)],
        potions: [potion(key: "block-potion", position: 1, definition: "POTION.BLOCK_POTION")],
        block: 0, juggernaut: true)
    let hitLeft = try scene(
        enemies: [enemy(key: "left", hp: 7), enemy(key: "right", hp: 15)],
        block: 12, juggernaut: true)
    let hitRight = try scene(
        enemies: [enemy(key: "left", hp: 12), enemy(key: "right", hp: 10)],
        block: 12, juggernaut: true)
    let proof = TransitionContinuity(enemies: true)
    let first = TransitionRecords(before: original, after: hitLeft, continuity: proof)
    let second = TransitionRecords(before: original, after: hitRight, continuity: proof)
    for collection in ["player", "battle", "combat", "enemies", "scene"] {
        #expect(first.labels.keys.allSatisfy { $0.collection != collection })
        #expect(second.labels.keys.allSatisfy { $0.collection != collection })
    }
    #expect(first.historyRecords != second.historyRecords)
    #expect(first.historyRecords.contains { $0.fields["collection"] == .string("enemies") })
    #expect(second.historyRecords.contains { $0.fields["collection"] == .string("enemies") })
    #expect(first.labels[EntityAddress(collection: "inventory.potion_slots", index: 1)] != nil)
}

private func shop(relics: JSONValue) throws -> SceneRecords {
    try SceneRecords(observation: .object([
        "player": .object(["relics": relics]),
        "scene": .object(["type": .string("shop")]),
    ]))
}

private func scene(
    hp: JSONValue = .number(42),
    energy: JSONValue = .number(3),
    piles: [String: JSONValue] = [:],
    hand: [JSONValue] = [],
    play: [JSONValue] = [],
    enemies: [JSONValue] = [],
    deck: [JSONValue] = [],
    potions: [JSONValue] = [],
    potionObservation: JSONValue? = nil,
    map: JSONValue? = nil,
    block: Int? = nil,
    juggernaut: Bool = false
) throws -> SceneRecords {
    var phase: [String: JSONValue] = [
        "type": .string("combat"),
        "battle": known(.object(["round": known(.number(1)), "enemies": known(.array(enemies))])),
    ]
    phase["map"] = map
    var player: [String: JSONValue] = [
        "hp": known(hp), "max_potion_count": known(.number(2)),
        "potions": potionObservation ?? known(.array(potions)),
        "deck": known(.object(["groups": .array(deck)])),
        "combat": known(.object([
            "energy": known(energy), "pile_counts": .object(piles.mapValues(known)),
            "hand": known(.array(hand)), "play": known(.array(play)),
        ])),
    ]
    if let block { player["block"] = known(.number(Double(block))) }
    if juggernaut {
        player["powers"] = known(.array([.object([
            "definition": known(.string("POWER.JUGGERNAUT")),
            "amount": known(.number(5)),
        ])]))
    }
    return try SceneRecords(observation: .object([
        "player": .object(player),
        "scene": .object(phase),
    ]))
}

private func potion(key: String, position: Int, definition: String) -> JSONValue {
    .object([
        "key": .string(key), "position": known(.number(Double(position))),
        "definition": known(.string(definition)),
    ])
}

private func group(definition: String, upgrade: Int, count: Int) -> JSONValue {
    .object([
        "description": .object(["definition": known(.string(definition)), "upgrade": known(.number(Double(upgrade)))]),
        "count": .number(Double(count)),
    ])
}

private func card(key: String, zone: String, upgrade: Int) -> JSONValue {
    .object([
        "key": .string(key), "zone": .string(zone),
        "description": .object(["definition": known(.string("CARD.STRIKE")), "upgrade": known(.number(Double(upgrade)))]),
    ])
}

private func enemy(key: String, hp: Int, power: Int? = nil, intentDamage: Int? = nil) -> JSONValue {
    var fields: [String: JSONValue] = [
        "key": .string(key), "definition": known(.string("MONSTER.TEST")),
        "hp": known(.number(Double(hp))), "block": known(.number(0)),
    ]
    if let power {
        fields["powers"] = known(.array([.object([
            "definition": known(.string("POWER.TEST")), "amount": known(.number(Double(power))),
        ])]))
    }
    if let intentDamage {
        fields["intents"] = known(.array([.object([
            "kind": known(.string("Attack")), "damage": known(.number(Double(intentDamage))),
        ])]))
    }
    return .object(fields)
}
