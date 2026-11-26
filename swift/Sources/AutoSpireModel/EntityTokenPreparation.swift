import AutoSpireBridge
import AutoSpireCore
import Foundation

struct FieldAddress: Hashable, Codable, Sendable {
    let kind: String
    let path: [String]

    static func ordered(_ lhs: Self, _ rhs: Self) -> Bool {
        lhs.kind == rhs.kind ? lhs.path.lexicographicallyPrecedes(rhs.path) : lhs.kind < rhs.kind
    }
}

struct ScalarFeature {
    let field: FieldAddress
    let category: String?
    let number: Double?
    let role: String?
    let definitionID: String?

    init(field: FieldAddress, category: String?, number: Double?, role: String?, definitionID: String? = nil) {
        self.field = field
        self.category = category
        self.number = number
        self.role = role
        self.definitionID = definitionID
    }
}

private enum FieldAvailability: String, CaseIterable {
    case unknown
    case notProvided = "not_provided"
    case notApplicable = "not_applicable"

    var category: String { "state:" + rawValue }
}

private func exactNumber(_ object: [String: JSONValue]) -> (kind: String, value: Double)? {
    guard object.count == 2, let kind = object["kind"]?.stringValue, let value = object["value"] else {
        return nil
    }
    switch kind {
    case "integer":
        guard let integer = value.intValue else { return nil }
        return (kind, Double(integer))
    case "decimal":
        guard let text = value.stringValue, let decimal = Double(text), decimal.isFinite else { return nil }
        return (kind, decimal)
    default:
        return nil
    }
}

private enum DefinitionField: Sendable {
    case none, mixed, definition

    init(_ name: String) {
        if EntityVocabularyDeclaration.definitionFields.contains(name) {
            self = .definition
        } else if EntityVocabularyDeclaration.mixedDefinitionFields.contains(name) {
            self = .mixed
        } else {
            self = .none
        }
    }
}

private protocol ScalarFeatureCollector {
    associatedtype Path

    func child(of path: Path, key: String, arrayIndex: Int?) -> Path
    func definitionField(at path: Path) -> DefinitionField
    mutating func record(at path: Path, category: String?, number: Double?, definitionID: String?)
}

extension ScalarFeatureCollector {
    fileprivate mutating func append(
        at path: Path, category: String? = nil, number: Double? = nil, definitionID: String? = nil
    ) {
        record(at: path, category: category, number: number, definitionID: definitionID)
    }
}

private func collectScalarFeatures<Collector: ScalarFeatureCollector>(
    _ value: JSONValue, at path: Collector.Path, isRoot: Bool = false, into collector: inout Collector
) {
    switch value {
    case .null:
        collector.append(at: path, category: "null")
    case .bool(let flag):
        collector.append(at: path, category: flag ? "true" : "false")
    case .number(let number):
        collector.append(at: path, number: Foundation.asinh(number))
    case .string(let text):
        switch collector.definitionField(at: path) {
        case .none:
            collector.append(at: path, category: "text:" + text)
        case .mixed:
            collector.append(at: path, category: "text:" + text, definitionID: text)
        case .definition:
            collector.append(at: path, definitionID: text)
        }
    case .array(let list):
        collector.append(at: path, category: "array", number: Double(list.count))
        for (index, item) in list.enumerated() {
            let child = collector.child(of: path, key: String(index), arrayIndex: index)
            collectScalarFeatures(item, at: child, into: &collector)
        }
    case .object(let object):
        if !isRoot, let state = object["state"]?.stringValue {
            if object.count == 1, let availability = FieldAvailability(rawValue: state) {
                collector.append(at: path, category: availability.category)
                return
            }
            if state == "known", object.count == 2, let payload = object["value"] {
                switch payload {
                case .null, .bool, .number, .string:
                    // Known scalars and unavailable states share the declared field path.
                    collectScalarFeatures(payload, at: path, into: &collector)
                    return
                case .object(let payload):
                    if let exact = exactNumber(payload) {
                        collector.append(at: path, category: "number:" + exact.kind, number: Foundation.asinh(exact.value))
                        return
                    }
                case .array:
                    break
                }
            }
        }
        collector.append(at: path, category: "record")
        for key in object.keys.sorted() {
            if let item = object[key] {
                let child = collector.child(of: path, key: key, arrayIndex: nil)
                collectScalarFeatures(item, at: child, into: &collector)
            }
        }
    }
}

private struct AddressedFeatureCollector: ScalarFeatureCollector {
    var kind = ""
    var role: String?
    var features: [ScalarFeature] = []

    func child(of path: [String], key: String, arrayIndex: Int?) -> [String] {
        path + [key]
    }

    func definitionField(at path: [String]) -> DefinitionField {
        path.last { $0 != "value" && Int($0) == nil }.map(DefinitionField.init) ?? .none
    }

    mutating func record(at path: [String], category: String?, number: Double?, definitionID: String?) {
        let field = FieldAddress(kind: kind, path: path)
        features.append(ScalarFeature(field: field, category: category, number: number, role: role,
                                      definitionID: definitionID))
    }
}

func features(in token: ModelToken) -> [ScalarFeature] {
    var collector = AddressedFeatureCollector()
    for component in token.components {
        collector.kind = component.record.kind
        collector.role = component.role
        collectScalarFeatures(.object(component.record.fields), at: [], isRoot: true, into: &collector)
    }
    return collector.features
}

/// Fixed schema and engine identities, with row zero reserved for unknown inputs.
public struct EntityVocabulary: Codable, Equatable, Sendable {
    public let definitionCatalogID: String?
    fileprivate let fields: [FieldAddress: Int]
    fileprivate let categories: [String: Int]
    let definitions: [String: Int]
    public let mechanismTagNames: [String]
    fileprivate let tagIDsByDefinition: [String: [Int32]]

    public init(catalog: DefinitionCatalog) {
        self.init(verifiedCatalog: catalog.catalog, catalogID: catalog.id)
    }

    public init(archiveReader: LiveArchiveReader) {
        self.init(verifiedCatalog: archiveReader.catalog, catalogID: archiveReader.catalogID)
    }

    private init(verifiedCatalog catalog: JSONValue, catalogID: String) {
        let values = (catalog["categories"]?.arrayValue ?? []).flatMap {
            ($0["values"]?.arrayValue ?? []).compactMap(\.stringValue)
        }
        let rows = catalog["definitions"]?.arrayValue ?? []
        var definitions: Set<String> = []
        var tagsByDefinition: [String: [String]] = [:]
        for definition in rows {
            guard let id = definition["id"]?.stringValue else { continue }
            definitions.insert(id)
            let tags = definition["accepted_tags"]
            if tags?["state"] == .string("known"), let positiveTags = tags?["value"]?.arrayValue {
                tagsByDefinition[id] = positiveTags.compactMap(\.stringValue)
            }
        }
        self.init(
            definitionCatalogID: catalogID, definitionIDs: definitions, catalogCategories: Set(values),
            acceptedTags: Set((catalog["accepted_tag_vocabulary"]?.arrayValue ?? []).compactMap(\.stringValue)),
            tagsByDefinition: tagsByDefinition)
    }

    init(
        definitionCatalogID: String, definitionIDs: Set<String>, catalogCategories: Set<String>,
        acceptedTags: Set<String> = [], tagsByDefinition: [String: [String]] = [:]
    ) {
        let fields = EntityVocabularyDeclaration.fieldNames.union(["[]"]).map { FieldAddress(kind: "", path: [$0]) }
        let kinds = EntityVocabularyDeclaration.recordKinds.map { FieldAddress(kind: $0, path: []) }
        let values = EntityVocabularyDeclaration.closedValues.union(catalogCategories).map { "text:" + $0 }
        self.init(
            definitionCatalogID: definitionCatalogID, addresses: Set(fields + kinds), words: Set(values),
            definitionIDs: definitionIDs, acceptedTags: acceptedTags, tagsByDefinition: tagsByDefinition)
    }

    /// Fitted inputs are useful for isolated encoder tests and the diagnostic training step.
    public init(tokens: [ModelToken]) {
        let observed = tokens.flatMap { features(in: $0) }
        self.init(
            definitionCatalogID: nil,
            addresses: Set(observed.map(\.field)),
            words: Set(observed.compactMap(\.category) + observed.compactMap { $0.role.map { "role:" + $0 } }),
            definitionIDs: Set(observed.compactMap { $0.category == nil ? $0.definitionID : nil }))
    }

    private init(
        definitionCatalogID: String?, addresses: Set<FieldAddress>, words declaredWords: Set<String>,
        definitionIDs: Set<String>, acceptedTags: Set<String> = [], tagsByDefinition: [String: [String]] = [:]
    ) {
        var addresses = addresses
        var words = Set(FieldAvailability.allCases.map(\.category) + [
            "null", "true", "false", "array", "record", "number:integer", "number:decimal",
        ])
        words.formUnion(declaredWords)
        for token in reservedModelTokens() {
            for feature in features(in: token) {
                if definitionCatalogID == nil { addresses.insert(feature.field) }
                if let category = feature.category { words.insert(category) }
                if let role = feature.role { words.insert("role:" + role) }
            }
        }
        self.definitionCatalogID = definitionCatalogID
        fields = Dictionary(uniqueKeysWithValues: addresses.sorted(by: FieldAddress.ordered).enumerated().map {
            ($1, $0 + 1)
        })
        categories = Dictionary(uniqueKeysWithValues: words.sorted().enumerated().map { ($1, $0 + 1) })
        definitions = Dictionary(uniqueKeysWithValues: definitionIDs.sorted().enumerated().map { ($1, $0 + 1) })
        mechanismTagNames = acceptedTags.sorted()
        let tagIDs = Dictionary(uniqueKeysWithValues: mechanismTagNames.enumerated().map { ($1, Int32($0 + 1)) })
        tagIDsByDefinition = tagsByDefinition.filter { definitionIDs.contains($0.key) }.mapValues { tags in
            Set(tags.compactMap { tagIDs[$0] }).sorted()
        }
    }

    private enum CodingKeys: String, CodingKey {
        case definitionCatalogID, fields, categories, definitions, mechanismTagNames, tagIDsByDefinition
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let addresses = try values.decode([FieldAddress].self, forKey: .fields)
        let words = try values.decode([String].self, forKey: .categories)
        let ids = try values.decode([String].self, forKey: .definitions)
        let tags = try values.decode([String].self, forKey: .mechanismTagNames)
        let associations = try values.decode([String: [Int32]].self, forKey: .tagIDsByDefinition)
        let definitionIDs = Set(ids)
        guard Set(addresses).count == addresses.count, Set(words).count == words.count,
              definitionIDs.count == ids.count, Set(tags).count == tags.count,
              associations.allSatisfy({ id, rows in
                  definitionIDs.contains(id) && rows == Array(Set(rows)).sorted()
                      && rows.allSatisfy { $0 > 0 && Int($0) <= tags.count }
              }) else {
            throw DecodingError.dataCorrupted(.init(
                codingPath: decoder.codingPath, debugDescription: "Invalid vocabulary entries or mechanism tag indices"))
        }
        fields = Dictionary(uniqueKeysWithValues: addresses.enumerated().map { ($1, $0 + 1) })
        categories = Dictionary(uniqueKeysWithValues: words.enumerated().map { ($1, $0 + 1) })
        definitions = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0 + 1) })
        definitionCatalogID = try values.decodeIfPresent(String.self, forKey: .definitionCatalogID)
        mechanismTagNames = tags
        tagIDsByDefinition = associations
    }

    public func encode(to encoder: any Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        // The array position plus one is the embedding ID. ID zero remains reserved.
        try values.encode(fields.sorted { $0.value < $1.value }.map(\.key), forKey: .fields)
        try values.encode(categories.sorted { $0.value < $1.value }.map(\.key), forKey: .categories)
        try values.encode(definitions.sorted { $0.value < $1.value }.map(\.key), forKey: .definitions)
        try values.encodeIfPresent(definitionCatalogID, forKey: .definitionCatalogID)
        try values.encode(mechanismTagNames, forKey: .mechanismTagNames)
        try values.encode(tagIDsByDefinition, forKey: .tagIDsByDefinition)
    }
}

private func reservedModelTokens() -> [ModelToken] {
    let operations: [ActionOperation] = [
        .use, .buy, .choose, .travel, .divine, .discard, .leave,
        .endTurn, .openChest, .takeReward, .skipReward,
    ]
    let controls: [ActionToken] = [
        .implicitTarget, .listEnd, .cancel, .divinationTool(.small), .divinationTool(.big),
        .leaveScope(.room), .leaveScope(.rewards), .mapPosition(row: 0, col: 0), .crystalCell(x: 0, y: 0),
    ]
    let roles: [ActionRole] = [.source, .target, .reward, .shopEntry, .choiceItem, .selectedCard, .argumentCard]
    let actions = operations.map(ActionToken.operation) + controls
    return actions.map { ModelToken(EntityRecord(kind: "action_token", fields: $0.json.objectValue ?? [:])) }
        + roles.map { ModelToken(EntityRecord(kind: "action_token", fields: [
            "kind": .string("object"), "role": .string($0.rawValue),
        ])) }
        + [DifferenceSymbol.delete, .idle, .closeCombat].map { differenceSymbolToken($0) }
        + (roles.map(\.rawValue) + ["map_position", "crystal_cell", "before", "after", "owner"]).map {
            ModelToken(components: [TokenComponent(EntityRecord(kind: "role", fields: [:]), role: $0)])
        }
}

struct PackedFeature {
    let field: Int
    let recordKind: Int?
    let enclosingField: Int?
    let elementPosition: Double?
    let category: Int?
    let definition: Int?
    let number: Double?
    let role: Int?
}

/// Field IDs, masks, and ownership derived from a fixed vocabulary.
/// Learned values are gathered only when the current encoder evaluates this batch.
public struct PreparedEntityTokens: Equatable, Sendable {
    let vocabularyID: String
    let records: PreparedRecordColumns
    let fieldOwners: [Int32]
    let fieldCounts: [Float]
    let tagRows: [Int32]
    let tagComponents: [Int32]
    let tagCounts: [Float]
    let taggedTokenPositions: [Int32]

    var count: Int { fieldCounts.count }
    var recordCount: Int { records.recordCount }

    var estimatedPackedBytes: Int {
        let integerCount = fieldOwners.count + tagRows.count + tagComponents.count + taggedTokenPositions.count
        return records.estimatedPackedBytes + integerCount * MemoryLayout<Int32>.stride
            + (fieldCounts.count + tagCounts.count) * MemoryLayout<Float>.stride
    }
}

struct PreparedEntityGroups: Sendable {
    let tokens: PreparedEntityTokens
    let groupCounts: [Int]
}

/// The decoded vocabulary may contain exact paths; declared fields are also available by name.
private struct PackedFieldLayout: Sendable {
    struct Name: Sendable {
        var id = 0
        var index: Int?
        var definition: DefinitionField = .none
    }

    struct ExactNode: Sendable {
        var id: Int?
        var children: [String: Int] = [:]
    }

    let names: [String: Name]
    let kindRoots: [String: Int]
    let nodes: [ExactNode]
    let arrayField: Int

    init(_ vocabulary: EntityVocabulary) {
        var names: [String: Name] = [:]
        var kindRoots: [String: Int] = [:]
        var nodes: [ExactNode] = []
        for (address, id) in vocabulary.fields {
            if address.kind.isEmpty, address.path.count == 1 {
                names[address.path[0], default: Name()].id = id
            }
            var node: Int
            if let root = kindRoots[address.kind] {
                node = root
            } else {
                node = nodes.count
                kindRoots[address.kind] = node
                nodes.append(ExactNode())
            }
            for key in address.path {
                if let child = nodes[node].children[key] {
                    node = child
                } else {
                    let child = nodes.count
                    nodes[node].children[key] = child
                    nodes.append(ExactNode())
                    node = child
                }
            }
            nodes[node].id = id
        }
        for name in EntityVocabularyDeclaration.mixedDefinitionFields {
            names[name, default: Name()].definition = .mixed
        }
        for name in EntityVocabularyDeclaration.definitionFields {
            names[name, default: Name()].definition = .definition
        }
        for key in Array(names.keys) { names[key]?.index = Int(key) }
        self.names = names
        self.kindRoots = kindRoots
        self.nodes = nodes
        arrayField = names["[]"]?.id ?? 0
    }
}

private struct PackedFeatureCollector: ScalarFeatureCollector {
    struct Path {
        let exact: Int?
        let field: Int
        let lastName: PackedFieldLayout.Name?
        let enclosing: Int?
        let position: Double?
        let isRoot: Bool
    }

    let vocabulary: EntityVocabulary
    let layout: PackedFieldLayout
    var rows: [PackedFeature] = []
    private var kind = 0
    private var role: Int?

    init(vocabulary: EntityVocabulary, layout: PackedFieldLayout) {
        self.vocabulary = vocabulary
        self.layout = layout
    }

    mutating func add(_ token: ModelToken) {
        for component in token.components {
            let exact = layout.kindRoots[component.record.kind]
            kind = exact.flatMap { layout.nodes[$0].id } ?? 0
            role = component.role.map { vocabulary.categories["role:" + $0] ?? 0 }
            let path = Path(exact: exact, field: kind, lastName: nil, enclosing: nil, position: nil, isRoot: true)
            collectScalarFeatures(.object(component.record.fields), at: path, isRoot: true, into: &self)
        }
    }

    func child(of path: Path, key: String, arrayIndex: Int?) -> Path {
        let name = arrayIndex == nil ? layout.names[key] : nil
        let index = name == nil ? arrayIndex ?? Int(key) : name?.index
        let exact = path.exact.flatMap { layout.nodes[$0].children[key] }
        let field = exact.flatMap { layout.nodes[$0].id } ?? (index == nil ? name?.id ?? 0 : layout.arrayField)
        // Value wrappers and numeric path components inherit the last semantic field name.
        let lastName = index == nil && key != "value" ? name ?? PackedFieldLayout.Name() : path.lastName
        return Path(exact: exact, field: field, lastName: lastName, enclosing: path.lastName?.id,
                    position: index.map { Foundation.asinh(Double($0)) } ?? path.position, isRoot: false)
    }

    func definitionField(at path: Path) -> DefinitionField {
        path.lastName?.definition ?? .none
    }

    mutating func record(at path: Path, category: String?, number: Double?, definitionID: String?) {
        let definition = definitionID.flatMap { vocabulary.definitions[$0] ?? (category == nil ? 0 : nil) }
        rows.append(PackedFeature(
            field: path.field, recordKind: path.isRoot ? nil : kind, enclosingField: path.enclosing,
            elementPosition: path.position, category: definition == nil ? category.map { vocabulary.categories[$0] ?? 0 } : nil,
            definition: definition, number: number, role: role))
    }
}

/// The vocabulary and scalar readers shared by every model input view.
struct EntityTokenPreparation: Sendable {
    let vocabulary: EntityVocabulary
    let vocabularyID: String
    let fields: RecordPreparation<PackedFeature>
    private let layout: PackedFieldLayout

    init(vocabulary: EntityVocabulary) throws {
        self.vocabulary = vocabulary
        layout = PackedFieldLayout(vocabulary)
        let serialization = JSONEncoder()
        serialization.outputFormatting = .sortedKeys
        vocabularyID = sha256Hex(try serialization.encode(vocabulary))
        fields = try RecordPreparation(fields: [
            .categorical("field", cardinality: vocabulary.fields.count + 1) { $0.field },
            .categorical("record_kind", cardinality: vocabulary.fields.count + 1) { $0.recordKind },
            .categorical("enclosing_field", cardinality: vocabulary.fields.count + 1) { $0.enclosingField },
            .numeric("element_position") { $0.elementPosition },
            .categorical("category", cardinality: vocabulary.categories.count + 1) { $0.category },
            .categorical("definition", cardinality: vocabulary.definitions.count + 1) { $0.definition },
            .categorical("role", cardinality: vocabulary.categories.count + 1) { $0.role },
            .numeric("value") { $0.number },
        ])
    }

    func prepare(_ tokens: [ModelToken]) throws -> PreparedEntityTokens {
        var collector = PackedFeatureCollector(vocabulary: vocabulary, layout: layout)
        var owners: [Int32] = []
        var fieldCounts: [Float] = []
        fieldCounts.reserveCapacity(tokens.count)
        var tagRows: [Int32] = []
        var tagComponents: [Int32] = []
        var tagCounts: [Float] = []
        var taggedTokenPositions: [Int32] = []
        for (index, token) in tokens.enumerated() {
            let start = collector.rows.count
            collector.add(token)
            let count = collector.rows.count - start
            owners += Array(repeating: Int32(index), count: count)
            fieldCounts.append(Float(max(count, 1)))
            for component in token.components {
                guard let definition = component.record.primaryDefinitionID,
                      let tags = vocabulary.tagIDsByDefinition[definition], !tags.isEmpty else { continue }
                tagRows += tags
                tagComponents += Array(repeating: Int32(taggedTokenPositions.count), count: tags.count)
                tagCounts.append(Float(tags.count))
                taggedTokenPositions.append(Int32(index))
            }
        }
        return try PreparedEntityTokens(
            vocabularyID: vocabularyID, records: fields.prepare(collector.rows), fieldOwners: owners, fieldCounts: fieldCounts,
            tagRows: tagRows, tagComponents: tagComponents, tagCounts: tagCounts,
            taggedTokenPositions: taggedTokenPositions)
    }

    /// Rebase ownership on the host. The resulting column buffers can be reused
    /// when the same batch participates in another forward or adjoint.
    func prepareCombinedBatches(_ batches: [PreparedEntityTokens]) -> PreparedEntityGroups? {
        guard let first = batches.first else { return nil }
        if batches.count == 1 { return PreparedEntityGroups(tokens: first, groupCounts: [first.count]) }
        precondition(batches.allSatisfy { $0.vocabularyID == vocabularyID },
                     "Prepared entities use a different vocabulary")
        var tokenOffset: Int32 = 0
        var componentOffset: Int32 = 0
        var fieldOwners: [Int32] = []
        var tagComponents: [Int32] = []
        var taggedTokenPositions: [Int32] = []
        for batch in batches {
            fieldOwners += batch.fieldOwners.map { $0 + tokenOffset }
            tagComponents += batch.tagComponents.map { $0 + componentOffset }
            taggedTokenPositions += batch.taggedTokenPositions.map { $0 + tokenOffset }
            tokenOffset += Int32(batch.count)
            componentOffset += Int32(batch.taggedTokenPositions.count)
        }
        let prepared = PreparedEntityTokens(
            vocabularyID: vocabularyID, records: .concatenating(batches.map(\.records)),
            fieldOwners: fieldOwners, fieldCounts: batches.flatMap(\.fieldCounts),
            tagRows: batches.flatMap(\.tagRows), tagComponents: tagComponents, tagCounts: batches.flatMap(\.tagCounts),
            taggedTokenPositions: taggedTokenPositions)
        return PreparedEntityGroups(tokens: prepared, groupCounts: batches.map(\.count))
    }

}
