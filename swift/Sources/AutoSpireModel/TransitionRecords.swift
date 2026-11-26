import AutoSpireCore

/// A true bit attests that published identities were continuous over the
/// entire settled step, including any folded automatic commands.
public struct TransitionContinuity: Equatable, Sendable {
    public let hand: Bool
    public let play: Bool
    public let enemies: Bool

    public init(hand: Bool = false, play: Bool = false, enemies: Bool = false) {
        self.hand = hand
        self.play = play
        self.enemies = enemies
    }

    fileprivate func covers(_ collection: String) -> Bool {
        switch collection {
        case "hand": hand
        case "play": play
        case "enemies": enemies
        default: false
        }
    }
}

/// Coverage established by a deterministic rule over the published origin
/// and submitted action. Continuity alone proves identity, not the outcome.
public struct CombatLabelCoverage: Equatable, Sendable {
    public let fields: [EntityAddress: Set<String>]
    public let removedEnemies: Set<EntityAddress>
    public let closesCombat: Bool?

    public init(
        fields: [EntityAddress: Set<String>] = [:],
        removedEnemies: Set<EntityAddress> = [],
        closesCombat: Bool? = nil
    ) {
        self.fields = fields
        self.removedEnemies = removedEnemies
        self.closesCombat = closesCombat
    }
}

public enum DifferenceSymbol: String, Equatable, Sendable {
    case delete = "DELETE"
    case idle = "IDLE"
    case closeCombat = "close_combat"
}

public enum DifferenceLabel: Equatable, Sendable {
    case entity(EntityRecord)
    case symbol(DifferenceSymbol)
}

public enum ObservedCollection: Equatable, Sendable {
    /// The collection was not publicly materialized in this observation.
    case unavailable
    case known([EntityRecord])
}

public enum TransitionEdit: Equatable, Sendable {
    case replace(address: EntityAddress, before: EntityRecord, after: EntityRecord)
    case remove(address: EntityAddress, before: EntityRecord)
    case add(address: EntityAddress, after: EntityRecord)
    case replaceCollection(collection: String, before: ObservedCollection, after: ObservedCollection)

    fileprivate var historyRecord: EntityRecord {
        switch self {
        case .replace(let address, let before, let after):
            return EntityRecord(kind: "difference.replace", fields: [
                "collection": .string(address.collection), "before": historyValue(before), "after": historyValue(after),
            ])
        case .remove(let address, let before):
            return EntityRecord(kind: "difference.remove", fields: [
                "collection": .string(address.collection), "before": historyValue(before),
                "symbol": .string(DifferenceSymbol.delete.rawValue),
            ])
        case .add(let address, let after):
            return EntityRecord(kind: "difference.add", fields: [
                "collection": .string(address.collection), "after": historyValue(after),
            ])
        case .replaceCollection(let collection, let before, let after):
            return EntityRecord(kind: "difference.replace_collection", fields: [
                "collection": .string(collection), "before": historyValue(before), "after": historyValue(after),
            ])
        }
    }
}

/// Factual history and loss-only labels for one trusted settled step.
/// A missing label is a mask; the original entity is the target for unchanged
/// covered fields. The caller allocates prediction positions from the origin.
public struct TransitionRecords: Sendable {
    public let changes: [TransitionEdit]
    public let labels: [EntityAddress: DifferenceLabel]

    public var historyRecords: [EntityRecord] {
        changes.map(\.historyRecord)
    }

    /// Acquisition definitions come from the submitted action's published item.
    public init(
        before: SceneRecords,
        after: SceneRecords,
        continuity: TransitionContinuity = TransitionContinuity(),
        knownPotionAcquisition: String? = nil,
        knownRelicAcquisition: String? = nil,
        combatCoverage: CombatLabelCoverage = CombatLabelCoverage()
    ) {
        self.init(
            before: PolicyTransitionFrame(before), after: PolicyTransitionFrame(after),
            continuity: continuity, knownPotionAcquisition: knownPotionAcquisition,
            knownRelicAcquisition: knownRelicAcquisition, combatCoverage: combatCoverage)
    }

    init(
        before: PolicyTransitionFrame, after: PolicyTransitionFrame, continuity: TransitionContinuity,
        knownPotionAcquisition: String? = nil, knownRelicAcquisition: String? = nil,
        combatCoverage: CombatLabelCoverage = CombatLabelCoverage(),
        includeChanges: Bool = true, includeLabels: Bool = true
    ) {
        var builder = TransitionBuilder(
            origin: before, destination: after,
            continuity: continuity, knownPotionAcquisition: knownPotionAcquisition,
            knownRelicAcquisition: knownRelicAcquisition, combatCoverage: combatCoverage,
            includeChanges: includeChanges, includeLabels: includeLabels
        )
        builder.compare()
        changes = builder.changes
        labels = builder.labels
    }
}

/// The ordered public collections of a frame, shared by consecutive transitions.
struct PolicyTransitionFrame: Sendable {
    let scene: SceneRecords
    fileprivate let collections: [String: Collection]

    fileprivate struct Collection: Sendable {
        let rows: [SceneEntity]
        let records: [EntityRecord]
        let index: RowIndex?
    }

    init(_ scene: SceneRecords) {
        self.scene = scene
        let groups = grouped(scene)
        var collections: [String: Collection] = [:]
        collections.reserveCapacity(scene.knownCollections.count)
        for name in scene.knownCollections where !isCreaturePowerCollection(name) {
            let rows = groups[name, default: []]
            collections[name] = Collection(
                rows: rows,
                records: observedRecords(rows, in: groups, knownCollections: scene.knownCollections),
                index: alignmentKey(for: name).flatMap { indexRows(rows, key: $0) })
        }
        self.collections = collections
    }
}

private struct TransitionBuilder {
    let origin: PolicyTransitionFrame
    let destination: PolicyTransitionFrame
    let continuity: TransitionContinuity
    let knownPotionAcquisition: String?
    let knownRelicAcquisition: String?
    let combatCoverage: CombatLabelCoverage
    let includeChanges: Bool
    let includeLabels: Bool

    var before: SceneRecords { origin.scene }
    var after: SceneRecords { destination.scene }

    var changes: [TransitionEdit] = []
    var labels: [EntityAddress: DifferenceLabel] = [:]

    mutating func compare() {
        let prior = origin.collections
        let later = destination.collections
        for collection in before.knownCollections.union(after.knownCollections).sorted() {
            let old = prior[collection]
            let new = later[collection]
            if let old, let new, let priorIndices = old.index, let laterIndices = new.index,
               canAlign(collection),
               !continuity.covers(collection) || preservesOrder(old: priorIndices, new: laterIndices) {
                compareAligned(
                    collection, old: old.rows, new: new.rows,
                    oldRecords: old.records, newRecords: new.records,
                    priorIndices: priorIndices, laterIndices: laterIndices
                )
            } else if includeChanges, old?.records != new?.records {
                changes.append(.replaceCollection(
                    collection: collection, before: old.map { .known($0.records) } ?? .unavailable,
                    after: new.map { .known($0.records) } ?? .unavailable
                ))
            }
        }
        guard includeLabels, let origin = prior["scene"]?.rows.first else { return }
        if combatCoverage.closesCombat == true,
           before.knownCollections.contains("battle"),
           !after.knownCollections.contains("battle"),
           later["scene"]?.rows.first?.record.fields["battle"]?["state"] == .string("not_applicable") {
            labels[origin.address] = .symbol(.closeCombat)
        } else if combatCoverage.closesCombat == false, battleStayedOpen(prior: prior, later: later) {
            labels[origin.address] = .symbol(.idle)
        } else {
            labels[origin.address] = relicAcquisitionLabel(prior: prior, later: later)
        }
    }

    private func battleStayedOpen(
        prior: [String: PolicyTransitionFrame.Collection], later: [String: PolicyTransitionFrame.Collection]
    ) -> Bool {
        guard continuity.enemies,
              before.knownCollections.contains("battle"), after.knownCollections.contains("battle"),
              before.knownCollections.contains("enemies"), after.knownCollections.contains("enemies")
        else { return false }
        let visibleBefore = Set((prior["enemies"]?.rows ?? []).compactMap(\.nativeReference))
        return (later["enemies"]?.rows ?? []).contains {
            $0.nativeReference.map(visibleBefore.contains) == true
        }
    }

    private func relicAcquisitionLabel(
        prior: [String: PolicyTransitionFrame.Collection], later: [String: PolicyTransitionFrame.Collection]
    ) -> DifferenceLabel? {
        let inventory = "inventory.relics"
        guard let knownRelicAcquisition, ["shop", "rewards", "treasure"].contains(before.sceneType),
              before.knownCollections.contains(inventory), after.knownCollections.contains(inventory)
        else { return nil }
        let origin = prior[inventory]?.rows ?? []
        let destination = later[inventory]?.rows ?? []
        let priorDefinitions = origin.compactMap { relicDefinition($0)?.stringValue }
        let laterDefinitions = destination.compactMap { relicDefinition($0)?.stringValue }
        guard priorDefinitions.count == origin.count, laterDefinitions.count == destination.count,
              !priorDefinitions.contains(knownRelicAcquisition) else { return nil }

        let matching = destination.filter { relicDefinition($0)?.stringValue == knownRelicAcquisition }
        if matching.isEmpty, before.sceneType == after.sceneType {
            return .symbol(.idle)
        }
        guard matching.count == 1, let relic = matching.first, let definition = relic.record.fields["definition"] else {
            return nil
        }
        return .entity(EntityRecord(kind: relic.record.kind, fields: ["definition": definition]))
    }

    private func canAlign(_ collection: String) -> Bool {
        switch collection {
        case "map", "map.nodes":
            before.mapLayout != nil && before.mapLayout == after.mapLayout
        case "hand", "play", "enemies":
            continuity.covers(collection)
        default:
            true
        }
    }

    private mutating func compareAligned(
        _ collection: String,
        old: [SceneEntity], new: [SceneEntity],
        oldRecords: [EntityRecord], newRecords: [EntityRecord],
        priorIndices: RowIndex, laterIndices: RowIndex
    ) {
        let acquiredPotion = includeLabels && collection == "inventory.potion_slots"
            ? unambiguousPotionAcquisition(old: old, new: new, priorIndices: priorIndices, laterIndices: laterIndices)
            : nil
        for (oldIndex, identity) in priorIndices.keys.enumerated() {
            let entity = old[oldIndex]
            if let newIndex = laterIndices.positions[identity] {
                if includeChanges, oldRecords[oldIndex] != newRecords[newIndex] {
                    changes.append(.replace(
                        address: entity.address, before: oldRecords[oldIndex], after: newRecords[newIndex]
                    ))
                }
                if includeLabels {
                    labels[entity.address] = matchedLabel(
                        collection: collection, prior: entity, later: new[newIndex],
                        acquiredPotion: entity.address == acquiredPotion
                    )
                }
            } else {
                if includeChanges {
                    changes.append(.remove(address: entity.address, before: oldRecords[oldIndex]))
                }
                if includeLabels, canSuperviseRemoval(collection: collection, prior: entity) {
                    labels[entity.address] = .symbol(.delete)
                }
            }
        }
        guard includeChanges else { return }
        for (newIndex, identity) in laterIndices.keys.enumerated() where priorIndices.positions[identity] == nil {
            changes.append(.add(address: new[newIndex].address, after: newRecords[newIndex]))
        }
    }

    private func unambiguousPotionAcquisition(
        old: [SceneEntity], new: [SceneEntity], priorIndices: RowIndex, laterIndices: RowIndex
    ) -> EntityAddress? {
        guard let knownPotionAcquisition else { return nil }
        var found = false
        var match: EntityAddress?
        for (newIndex, key) in laterIndices.keys.enumerated() {
            let next = publicValue(new[newIndex].record.fields["definition"])
            guard next?.stringValue == knownPotionAcquisition else { continue }
            let prior = priorIndices.positions[key].map { old[$0] }
            let previous = publicValue(prior?.record.fields["definition"])
            guard previous != next else { continue }
            guard !found else { return nil }
            found = true
            if previous != nil { match = prior?.address }
        }
        return match
    }

    private func canSuperviseRemoval(collection: String, prior: SceneEntity) -> Bool {
        switch collection {
        case "deck":
            return true
        case "enemies":
            guard combatCoverage.removedEnemies.contains(prior.address) else { return false }
            // A body may remain publicly present outside of the live-enemy table.
            let hasFallenBody = after.entities.contains {
                $0.address.collection == "fallen" && $0.nativeReference == prior.nativeReference
            }
            return !hasFallenBody
        default:
            return false
        }
    }

    private func matchedLabel(
        collection: String, prior: SceneEntity, later: SceneEntity, acquiredPotion: Bool
    ) -> DifferenceLabel? {
        var scope: Set<String>
        switch collection {
        case "player":
            scope = ["hp", "max_hp", "block", "gold", "max_potion_count", "act", "floor", "total_floor"]
        case "combat":
            scope = ["player_turn", "energy", "max_energy", "stars", "orb_slots", "pile_counts"]
        case "battle":
            scope = ["round"]
        case "deck":
            scope = ["count"]
        case "enemies":
            scope = ["hp", "max_hp", "block"]
        case "map":
            scope = ["current"]
        case "map.nodes":
            scope = ["visited"]
        case "inventory.potion_slots":
            guard let old = publicValue(prior.record.fields["definition"]),
                  let new = publicValue(later.record.fields["definition"]),
                  old == new || new == .null || acquiredPotion
            else { return nil }
            scope = ["definition"]
        default:
            return nil
        }
        if collection == "combat" || collection == "battle" || collection == "enemies" ||
            collection == "player" && !(publiclyOutsideCombat(before) && publiclyOutsideCombat(after)) {
            scope.formIntersection(combatCoverage.fields[prior.address, default: []])
        }
        return coveredLabel(prior: prior.record, later: later.record, scope: scope).map(DifferenceLabel.entity)
    }
}

private func alignmentKey(for collection: String) -> ((SceneEntity) -> JSONValue?)? {
    switch collection {
    case "scene", "player", "combat", "battle", "inventory.potion_slots", "map":
        return { .number(Double($0.address.index)) }
    case "deck", "draw", "discard", "exhaust":
        return groupedCardIdentity
    case "map.nodes":
        return { entity in
            let position = entity.record.fields["position"]
            guard position?["row"]?.intValue != nil, position?["col"]?.intValue != nil else { return nil }
            return position
        }
    case "hand", "play", "enemies":
        return { $0.nativeReference.map(JSONValue.string) }
    default:
        return nil
    }
}

private func publiclyOutsideCombat(_ scene: SceneRecords) -> Bool {
    let player = scene.entity(at: EntityAddress(collection: "player", index: 0))
    let context = scene.entity(at: EntityAddress(collection: "scene", index: 0))
    return scene.sceneType != "combat" &&
        player?.record.fields["combat"]?["state"] == .string("not_applicable") &&
        context?.record.fields["battle"]?["state"] == .string("not_applicable")
}

private func grouped(_ scene: SceneRecords) -> [String: [SceneEntity]] {
    Dictionary(grouping: scene.entities, by: \.address.collection)
        .mapValues { $0.sorted { $0.address.index < $1.address.index } }
}

private func isCreaturePowerCollection(_ collection: String) -> Bool {
    (collection.hasPrefix("enemies.") || collection.hasPrefix("pets.")) && collection.hasSuffix(".powers")
}

private func historyValue(_ record: EntityRecord) -> JSONValue {
    .object(["entity_kind": .string(record.kind), "fields": .object(record.fields)])
}

private func historyValue(_ collection: ObservedCollection) -> JSONValue {
    switch collection {
    case .unavailable:
        .object(["state": .string("unavailable")])
    case .known(let records):
        known(.array(records.map(historyValue)))
    }
}

private func observedRecords(
    _ rows: [SceneEntity], in grouped: [String: [SceneEntity]], knownCollections: Set<String>
) -> [EntityRecord] {
    rows.map { row in
        let collection = row.address.collection
        guard collection == "enemies" || collection == "pets" else { return row.record }
        let powers = "\(collection).\(row.address.index).powers"
        guard knownCollections.contains(powers) else { return row.record }
        var fields = row.record.fields
        fields["powers"] = known(.array(grouped[powers, default: []].map { historyValue($0.record) }))
        return EntityRecord(kind: row.record.kind, fields: fields)
    }
}

fileprivate struct RowIndex: Sendable {
    var keys: [JSONValue] = []
    var positions: [JSONValue: Int] = [:]
}

private func indexRows(_ rows: [SceneEntity], key: (SceneEntity) -> JSONValue?) -> RowIndex? {
    var index = RowIndex()
    index.keys.reserveCapacity(rows.count)
    index.positions.reserveCapacity(rows.count)
    for (position, row) in rows.enumerated() {
        guard let identity = key(row), index.positions.updateValue(position, forKey: identity) == nil else {
            return nil
        }
        index.keys.append(identity)
    }
    return index
}

private func preservesOrder(old: RowIndex, new: RowIndex) -> Bool {
    var previous = -1
    for key in new.keys {
        guard let position = old.positions[key] else { continue }
        guard position > previous else { return false }
        previous = position
    }
    return true
}

private func groupedCardIdentity(_ row: SceneEntity) -> JSONValue? {
    guard let count = publicValue(row.record.fields["count"])?.intValue, count > 0,
          let description = row.record.fields["description"],
          publicValue(description["definition"])?.stringValue != nil else { return nil }
    let membershipFields: Set<String> = ["count", "display_positions", "sequence_positions"]
    return .object(row.record.fields.filter { !membershipFields.contains($0.key) })
}

private func relicDefinition(_ row: SceneEntity) -> JSONValue? {
    publicValue(row.record.fields["definition"])
}

private func coveredLabel(prior: EntityRecord, later: EntityRecord, scope: Set<String>) -> EntityRecord? {
    // The origin supplies all context outside the label scope. Whether an
    // unsupported field changed cannot affect the target vector.
    var fields = prior.fields
    var hasTarget = false
    for name in scope {
        guard let previous = prior.fields[name] else { continue }
        let next = later.fields[name]
        if name == "pile_counts" {
            guard var counts = previous.objectValue else { continue }
            for zone in ["draw", "discard", "exhaust"] {
                guard publicValue(previous[zone])?.intValue != nil else { continue }
                if let value = next?[zone], publicValue(value)?.intValue != nil {
                    counts[zone] = value
                    hasTarget = true
                } else {
                    counts.removeValue(forKey: zone)
                }
            }
            fields[name] = counts.isEmpty ? nil : .object(counts)
        } else if publicValue(previous) != nil {
            if let next, publicValue(next) != nil {
                fields[name] = next
                hasTarget = true
            } else {
                fields.removeValue(forKey: name)
            }
        }
    }
    return hasTarget ? EntityRecord(kind: prior.kind, fields: fields) : nil
}
