import AutoSpireCore
import Foundation

public enum CatalogError: Error, Equatable, CustomStringConvertible {
    case invalid(String)

    public var description: String {
        switch self {
        case let .invalid(message): "Invalid CLI definition catalog: " + message
        }
    }
}

public struct RuntimeIdentity: Equatable, Sendable {
    public let engineSHA256: String
    public let gameSHA256: String
    public let progressProfile: JSONValue?
    public let value: JSONValue

    public init(_ value: JSONValue) throws {
        guard let engine = value["headless"]?["sha256"]?.stringValue, isContentID(engine),
              let game = value["game"]?["sha256"]?.stringValue, isContentID(game) else {
            throw CatalogError.invalid("missing runtime assembly hashes")
        }
        let profile = value["progress_profile"]
        if let profile {
            switch profile["source"]?.stringValue {
            case "isolated_default" where profile.hasWireFields("source"):
                break
            case "native_progress_copy" where profile.hasWireFields("source", "sha256"):
                guard let hash = profile["sha256"]?.stringValue, isContentID(hash) else {
                    throw CatalogError.invalid("invalid starting progress profile")
                }
            default:
                throw CatalogError.invalid("invalid starting progress profile")
            }
        }
        engineSHA256 = engine
        gameSHA256 = game
        progressProfile = profile
        self.value = value
    }
}

public struct StaticCatalogDefinition: Equatable, Sendable {
    public let kind: String
    public let native: JSONValue
    public let canonicalParameters: JSONValue
}

/// The native load identity, per-definition canonical facts and original response digest.
public struct StaticCatalog: Sendable {
    public static let gameBuild = "24724944"
    public let runtimeIdentity: RuntimeIdentity
    public let definitions: [String: StaticCatalogDefinition]
    public let sourceID: String
    public let canonicalCardParametersID: String
    public let canonicalCardParameters: [String: JSONValue]

    public init(response: JSONValue, sourceID: String, verifiedGameSHA256: Set<String>) throws {
        guard !verifiedGameSHA256.isEmpty, verifiedGameSHA256.allSatisfy(isContentID) else {
            throw CatalogError.invalid("static response requires a verified game SHA")
        }
        guard response["type"] == .string("static_catalog"),
              response["schema"] == .string("autospire-native-static-catalog-v1"),
              response["game_build"] == .string(Self.gameBuild),
              let runtime = response["runtime_identity"], let profiles = response["profiles"]?.arrayValue else {
            throw CatalogError.invalid("static catalog has a different game build or identity")
        }
        let identity = try RuntimeIdentity(runtime)
        guard verifiedGameSHA256.contains(identity.gameSHA256) else {
            throw CatalogError.invalid("static catalog has a different game build or identity")
        }
        var definitions: [String: StaticCatalogDefinition] = [:]
        var cards: [String: JSONValue] = [:]
        for row in profiles {
            let profile = try StaticProfileWire(row)
            let prefix = profile.kind + "."
            guard !profile.kind.isEmpty, profile.modelID.hasPrefix(prefix),
                  profile.modelID.count > prefix.count, definitions[profile.modelID] == nil else {
                throw CatalogError.invalid("invalid or repeated canonical definition")
            }
            let parameters = try profile.parameters()
            definitions[profile.modelID] = .init(kind: profile.kind, native: profile.native, canonicalParameters: parameters)
            if profile.kind == "CARD" { cards[profile.modelID] = parameters }
        }
        guard !cards.isEmpty else { throw CatalogError.invalid("canonical card catalog is empty") }
        let ordered = cards.keys.sorted(by: catalogOrder).compactMap { id -> JSONValue? in
            cards[id].map { .array([.string(id), $0]) }
        }
        canonicalCardParametersID = try contentID(kind: "canonical_card_parameters", value: .object([
            "game_build": .string(Self.gameBuild), "game_sha256": .string(identity.gameSHA256),
            "definitions": .array(ordered)
        ]))
        self.sourceID = sourceID
        runtimeIdentity = identity
        self.definitions = definitions
        canonicalCardParameters = cards
    }
}

private struct StaticProfileWire {
    let modelID: String
    let kind: String
    let native: JSONValue
    let state: String
    let variables: [JSONValue]?

    init(_ value: JSONValue) throws {
        guard let modelID = value["model_id"]?.stringValue, let kind = value["kind"]?.stringValue,
              let native = value["native"], let canonical = value["canonical_variables"],
              let state = canonical["state"]?.stringValue else {
            throw CatalogError.invalid("malformed static profile")
        }
        self.modelID = modelID
        self.kind = kind
        self.native = native
        self.state = state
        variables = canonical["value"]?.arrayValue
    }

    func parameters() throws -> JSONValue {
        let applicable = ["CARD", "ENCHANTMENT", "EVENT", "POTION", "POWER", "RELIC"].contains(kind)
        guard applicable else {
            guard state == "not_applicable" else {
                throw CatalogError.invalid("unexpected canonical definition parameters")
            }
            return ObservationFields.inapplicable
        }
        if state == "unknown" { return ObservationFields.unknown }
        guard state == "known", let variables else {
            throw CatalogError.invalid("invalid canonical parameter availability")
        }
        var fields = [String: JSONValue]()
        for variable in variables {
            guard let name = variable["name"]?.nonemptyWireString,
                  let nativeType = variable["native_type"]?.nonemptyWireString, fields[name] == nil,
                  let base = variable["base_value"], let availability = base["state"]?.stringValue,
                  ["known", "unknown"].contains(availability) else {
                throw CatalogError.invalid("invalid canonical parameter declaration")
            }
            var raw: [String: JSONValue] = [
                "namespace": .string("sts2.dynamic_vars"), "field_key": .string(name),
                "native_type": .string(nativeType), "availability": .string(availability)
            ]
            if availability == "known" {
                // The native producer sends exact decimal text to avoid rounding through binary64.
                guard let value = base["value"]?.stringValue else {
                    throw CatalogError.invalid("canonical parameter lacks exact value")
                }
                raw["value"] = .string(value)
            }
            fields[name] = try ObservationFields.parameter(.object(raw), scope: "canonical")
        }
        return ObservationFields.known(.array(fields.keys.sorted(by: catalogOrder).compactMap { fields[$0] }))
    }
}

private func catalogOrder(_ lhs: String, _ rhs: String) -> Bool {
    lhs.utf16.lexicographicallyPrecedes(rhs.utf16)
}

public struct CatalogSources: Sendable {
    public let categories: Data
    public let inventory: Data
    public let parameterSources: Data
    public let mechanismTags: Data

    public init(categories: Data, inventory: Data, parameterSources: Data, mechanismTags: Data) {
        self.categories = categories
        self.inventory = inventory
        self.parameterSources = parameterSources
        self.mechanismTags = mechanismTags
    }

    public init(repository: URL) throws {
        try self.init(
            categories: Data(contentsOf: repository.appendingPathComponent("data/catalog-24724944.json")),
            inventory: Data(contentsOf: repository.appendingPathComponent("data/static/definition-inventory.json")),
            parameterSources: Data(contentsOf: repository.appendingPathComponent("data/static/native-parameter-sources.json")),
            mechanismTags: Data(contentsOf: repository.appendingPathComponent("data/static/reviewed-mechanism-tags-24724944.json"))
        )
    }
}

/// A build-bound static catalog read once and shared across verified lanes.
public struct DefinitionCatalog: Sendable {
    private static let reviewedManifest = "8c2d678471e043b0fb4a412ccda00623fcc71b8dea62d1010541835be217a60f"
    private static let originalGame = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4"
    private static let patchedGame = "6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711"

    public let catalog: JSONValue
    public let id: String
    public let native: StaticCatalog
    public var runtimeIdentity: RuntimeIdentity { native.runtimeIdentity }
    public var canonicalCardParameters: [String: JSONValue] { native.canonicalCardParameters }

    public init(nativeResponse: JSONValue, sourceID: String, sources: CatalogSources, gameSHA256: String? = nil) throws {
        let verified = try CatalogMetadata(sources)
        var allowed: Set<String> = [verified.parameters.gameSHA256]
        if verified.parameters.id == Self.reviewedManifest && verified.parameters.gameSHA256 == Self.patchedGame {
            allowed.insert(Self.originalGame)
        }
        if let gameSHA256 {
            guard allowed.contains(gameSHA256) else {
                throw CatalogError.invalid("game SHA does not match the parameter manifest")
            }
            allowed = [gameSHA256]
        }
        let native = try StaticCatalog(response: nativeResponse, sourceID: sourceID, verifiedGameSHA256: allowed)
        try validateIdentitySet(verified.ids, keys: native.definitions.keys, subject: "native static catalog")
        let definitions: [JSONValue] = try verified.ids.sorted(by: catalogOrder).map { id in
            guard let profile = native.definitions[id], let inventory = verified.inventory[id],
                  profile.kind == inventory.kind else { throw CatalogError.invalid("definition kind mismatch for " + id) }
            let parameters = profile.canonicalParameters
            try inventory.verify(parameters, nativeTypes: verified.parameters.types, id: id)
            let label = verified.labels.byModel[id]
            let tags = label.map { ObservationFields.known(jsonStrings($0.tags.sorted(by: catalogOrder))) }
                ?? ObservationFields.unknown
            let references = inventory.references.isEmpty ? ObservationFields.unknown
                : ObservationFields.known(jsonStrings(inventory.references))
            var evidence = label?.evidence ?? []
            if !inventory.references.isEmpty { evidence.insert(verified.parameters.inventoryHash) }
            let fields = try verified.nativeFields(profile)
            var states = [parameters, tags, references] + Array(fields?.values ?? [:].values)
            if let values = parameters["value"]?.arrayValue {
                states.append(contentsOf: values.compactMap { $0["value"] })
            }
            let resolved = states.allSatisfy { ["known", "not_applicable"].contains($0["state"]?.stringValue ?? "") }
            let partial = states.contains { $0["state"]?.stringValue == "known" }
            var definition: [String: JSONValue] = [
                "id": .string(id), "native_kind": .string(profile.kind),
                "resolution": .string(resolved ? "resolved" : partial ? "partial" : "unresolved"),
                "canonical_parameters": parameters, "accepted_tags": tags, "references": references,
                "evidence": jsonStrings(evidence.sorted(by: catalogOrder)),
                "kind": .string(fields == nil ? "other" : profile.kind.lowercased())
            ]
            if let fields { definition["native"] = .object(fields) }
            return .object(definition)
        }
        let categories = verified.categories.keys.sorted(by: catalogOrder).map { field -> JSONValue in
            .object(["field": .string(field),
                     "values": jsonStrings((verified.categories[field] ?? []).sorted(by: catalogOrder))])
        }
        var value: [String: JSONValue] = [
            "game_build": .string(StaticCatalog.gameBuild), "definitions": .array(definitions),
            "categories": .array(categories), "parameter_sources_id": .string(verified.parameters.id),
            "accepted_tag_vocabulary": jsonStrings(verified.labels.vocabulary)
        ]
        let id = try contentID(kind: "definition_catalog", value: .object(value))
        value["id"] = .string(id)
        catalog = .object(value)
        self.id = id
        self.native = native
    }
}

private func jsonStrings(_ strings: [String]) -> JSONValue { .array(strings.map(JSONValue.string)) }

private func uniqueStrings(_ value: JSONValue?, subject: String) throws -> Set<String> {
    guard let rows = value?.arrayValue else { throw CatalogError.invalid("invalid " + subject) }
    let strings = rows.compactMap(\.nonemptyWireString)
    guard strings.count == rows.count else { throw CatalogError.invalid("invalid " + subject) }
    let result = Set(strings)
    guard result.count == strings.count else { throw CatalogError.invalid("duplicate " + subject) }
    return result
}

private func catalogIndex(_ value: JSONValue?, key: String, subject: String) throws -> [String: JSONValue] {
    guard let rows = value?.arrayValue else { throw CatalogError.invalid("invalid " + subject) }
    var indexed = [String: JSONValue]()
    indexed.reserveCapacity(rows.count)
    for item in rows {
        guard let id = item[key]?.nonemptyWireString, indexed.updateValue(item, forKey: id) == nil else {
            throw CatalogError.invalid("missing or duplicate " + subject + " identity")
        }
    }
    return indexed
}

private func validateIdentitySet(
    _ expected: Set<String>, keys: some Collection<String>, subject: String
) throws {
    let actual = Set(keys)
    if let missing = expected.subtracting(actual).sorted(by: catalogOrder).first {
        throw CatalogError.invalid(subject + " missing " + missing)
    }
    if let unexpected = actual.subtracting(expected).sorted(by: catalogOrder).first {
        throw CatalogError.invalid(subject + " has unexpected " + unexpected)
    }
}

private struct ParameterSources {
    let id: String
    let types: Set<String>
    let gameSHA256: String
    let inventoryHash: String
    let decompiledHash: String

    init(_ data: Data) throws {
        let raw = try JSONDecoder().decode(JSONValue.self, from: data)
        guard raw["schema"]?.stringValue == "autospire-native-parameter-sources-v1",
              raw["game_build"]?.stringValue == StaticCatalog.gameBuild,
              raw["unresolved"]?.arrayValue?.isEmpty == true else {
            throw CatalogError.invalid("parameter source manifest build or coverage")
        }
        let emitters = try uniqueStrings(raw["emitter_paths"], subject: "parameter emitter paths")
        let types = try uniqueStrings(raw["native_dynamic_types"], subject: "native dynamic types")
        let sources = try catalogIndex(raw["sources"], key: "path", subject: "parameter source")
        let wholeGame = "vendor/sts2-cli/lib/sts2.dll"
        let inventory = raw["type_inventory"]
        guard raw["coverage_kind"]?.nonemptyWireString != nil, !emitters.isEmpty,
              let wholeInventory = inventory?["canonical_source"]?.nonemptyWireString,
              let decompiled = inventory?["native_source"]?.nonemptyWireString,
              inventory?["rule"]?.nonemptyWireString != nil,
              let gameHash = sources[wholeGame]?["sha256"]?.stringValue,
              let inventoryHash = sources[wholeInventory]?["sha256"]?.stringValue,
              let decompiledHash = sources[decompiled]?["sha256"]?.stringValue else {
            throw CatalogError.invalid("missing parameter type inventory sources")
        }
        guard emitters.allSatisfy({ sources[$0] != nil }) else {
            throw CatalogError.invalid("parameter emitter is missing its source")
        }
        for (path, item) in sources {
            let symbols = try uniqueStrings(item["symbols"], subject: "source symbols")
            guard let hash = item["sha256"]?.stringValue, isContentID(hash),
                  !symbols.isEmpty || path == wholeGame || path == wholeInventory else {
                throw CatalogError.invalid("invalid parameter source digest or symbols")
            }
        }
        let producers = try catalogIndex(raw["producers"], key: "id", subject: "parameter producer")
        let scopes: Set<String> = ["canonical", "instance_base", "instance", "untargeted_preview", "targeted_preview"]
        for (id, rule) in producers {
            let scope = try uniqueStrings(rule["scopes"], subject: "parameter scope")
            let keyRule = rule["key_rule"]?.stringValue
            let typeRule = rule["type_rule"]?.stringValue
            guard !scope.isEmpty, scope.isSubset(of: scopes), rule["binding_rule"]?.stringValue == "producer_type_name",
                  (keyRule == "dynamic_var_name" && typeRule == "dynamic_var") ||
                  (keyRule == "current_visible_locstring_key" && typeRule == "localization_value") else {
                throw CatalogError.invalid("unsupported parameter producer rule " + id)
            }
        }
        let canonical = producers["sts2.dynamic_vars"]
        guard canonical?["scopes"]?.arrayValue?.contains(.string("canonical")) == true,
              canonical?["type_rule"]?.stringValue == "dynamic_var", !types.isEmpty, !sources.isEmpty else {
            throw CatalogError.invalid("missing canonical DynamicVar source rule")
        }
        let generic = try catalogIndex(raw["generic_dynamic_types"], key: "definition", subject: "generic dynamic type")
        guard generic.values.allSatisfy({ $0["argument_base"]?.nonemptyWireString != nil }) else {
            throw CatalogError.invalid("invalid generic dynamic type rule")
        }
        let names = try catalogIndex(raw["name_sources"], key: "rule", subject: "parameter name source")
        for entry in names.values {
            let symbols = try uniqueStrings(entry["symbols"], subject: "parameter name source symbols")
            guard entry["description"]?.nonemptyWireString != nil, !symbols.isEmpty else {
                throw CatalogError.invalid("invalid parameter name source")
            }
        }
        let cases = try catalogIndex(raw["boundary_cases"], key: "case", subject: "parameter boundary case")
        guard cases.values.allSatisfy({
            $0["status"]?.nonemptyWireString != nil && $0["reason"]?.nonemptyWireString != nil
        }) else { throw CatalogError.invalid("invalid parameter boundary case") }
        guard ["number", "boolean", "audit_text", "calculated_base"].allSatisfy({
            raw["value_rules"]?[$0]?.nonemptyWireString != nil
        }) else { throw CatalogError.invalid("missing parameter value rules") }
        id = sha256Hex(data)
        self.types = types
        gameSHA256 = gameHash
        self.inventoryHash = inventoryHash
        self.decompiledHash = decompiledHash
    }
}

private struct InventoryDefinition {
    let kind: String
    let canonicalState: String
    let canonicalFields: [String: JSONValue]
    let references: [String]

    init(_ value: JSONValue, ids: Set<String>, id: String) throws {
        let states = ["known", "unknown", "not_applicable"]
        guard let kind = value["kind"]?.nonemptyWireString, let fields = value["fields"]?.arrayValue,
              let state = fields.first(where: { $0["key"]?.stringValue == "native/canonical_variables" })?["status"]?.intValue,
              states.indices.contains(state) else { throw CatalogError.invalid("unknown inventory availability for " + id) }
        let canonical = fields.filter { $0["key"]?.stringValue?.hasPrefix("native/variable/") == true }
        canonicalFields = try catalogIndex(.array(canonical), key: "key", subject: "inventory canonical field")
        let references = try uniqueStrings(value["direct_references"], subject: "direct reference for " + id)
        if let unknown = references.subtracting(ids).sorted(by: catalogOrder).first {
            throw CatalogError.invalid("unregistered direct reference " + unknown)
        }
        self.kind = kind
        canonicalState = states[state]
        self.references = references.sorted(by: catalogOrder)
    }

    func verify(_ parameters: JSONValue, nativeTypes: Set<String>, id: String) throws {
        let state = parameters["state"]?.stringValue
        guard (canonicalState == "not_applicable") == (state == "not_applicable") else {
            throw CatalogError.invalid("canonical inventory applicability mismatch for " + id)
        }
        guard state == "known", let rows = parameters["value"]?.arrayValue else { return }
        guard canonicalState != "known" || canonicalFields.count == rows.count else {
            throw CatalogError.invalid("canonical field set mismatch for " + id)
        }
        for parameter in rows {
            guard let name = parameter["native_name"]?.stringValue, let type = parameter["native_type"]?.stringValue,
                  nativeTypes.contains(type) else { throw CatalogError.invalid("unreviewed native parameter type for " + id) }
            let prior = canonicalFields["native/variable/" + name]
            if canonicalState == "known" {
                guard prior?["native_type"]?.stringValue == type, prior?["scope"]?.stringValue == "canonical" else {
                    throw CatalogError.invalid("canonical parameter identity mismatch for " + id + "/" + name)
                }
            }
            if prior?["status"]?.intValue == 0, parameter["value"]?["state"]?.stringValue == "known" {
                let value = parameter["value"]?["value"]?["value"]
                let actual = value?.stringValue ?? value?.intValue.map(String.init)
                guard try ObservationFields.exactDecimal(prior?["value"]?.stringValue) == actual else {
                    throw CatalogError.invalid("canonical parameter value mismatch for " + id + "/" + name)
                }
            }
        }
    }
}

private struct ReviewedLabels {
    struct Accepted {
        var tags: Set<String> = []
        var evidence: Set<String> = []
    }

    let vocabulary: [String]
    let byModel: [String: Accepted]

    init(_ raw: JSONValue, ids: Set<String>, categoryHash: String, parameterSources: ParameterSources) throws {
        let provenance = raw["provenance"]
        guard raw["schema"]?.stringValue == "autospire-reviewed-mechanism-tags-v1",
              raw["game_build"]?.stringValue == StaticCatalog.gameBuild,
              provenance?["catalog_sha256"]?.stringValue == categoryHash,
              provenance?["native_source_sha256"]?.stringValue == parameterSources.decompiledHash,
              let bundle = provenance?["source_bundle_sha256"]?.stringValue, isContentID(bundle),
              let labels = raw["vocabulary"]?["labels"] else {
            throw CatalogError.invalid("mechanism label provenance or build mismatch")
        }
        let codes = try catalogIndex(labels, key: "code", subject: "mechanism vocabulary")
        guard try sha256Hex(Data(canonicalJSON(labels).utf8)) == provenance?["vocabulary_sha256"]?.stringValue else {
            throw CatalogError.invalid("mechanism vocabulary digest mismatch")
        }
        let vocabulary = codes.values.sorted { ($0["id"]?.intValue ?? -1) < ($1["id"]?.intValue ?? -1) }
        guard !vocabulary.isEmpty, vocabulary.enumerated().allSatisfy({ $0.offset == $0.element["id"]?.intValue }) else {
            throw CatalogError.invalid("invalid mechanism vocabulary positions")
        }
        let reviewed = try uniqueStrings(raw["reviewed_model_ids"], subject: "reviewed model")
        if let unknown = reviewed.subtracting(ids).sorted(by: catalogOrder).first {
            throw CatalogError.invalid("reviewed label model is outside the catalog: " + unknown)
        }
        guard let evidenceSources = raw["evidence_sources"]?.objectValue,
              let accepted = raw["accepted_labels"]?.arrayValue else { throw CatalogError.invalid("invalid mechanism evidence") }
        var byModel = [String: Accepted]()
        for entry in accepted {
            guard let model = entry["model_id"]?.stringValue, reviewed.contains(model),
                  let code = entry["code"]?.stringValue, codes[code] != nil,
                  let result = entry["result_id"]?.stringValue, isContentID(result) else {
                throw CatalogError.invalid("accepted label is outside the reviewed models or vocabulary")
            }
            guard byModel[model, default: Accepted()].tags.insert(code).inserted else {
                throw CatalogError.invalid("duplicate accepted label " + model + "/" + code)
            }
            let locators = try uniqueStrings(entry["evidence"], subject: "label evidence locator")
            guard !locators.isEmpty else { throw CatalogError.invalid("accepted label is missing evidence") }
            for locator in locators {
                let evidence = evidenceSources[locator]
                guard evidence?["origin"]?.nonemptyWireString != nil, evidence?["role"]?.nonemptyWireString != nil,
                      let hash = evidence?["sha256"]?.stringValue, isContentID(hash) else {
                    throw CatalogError.invalid("invalid label evidence " + locator)
                }
                byModel[model, default: Accepted()].evidence.insert(hash)
            }
        }
        self.vocabulary = vocabulary.compactMap { $0["code"]?.stringValue }
        self.byModel = byModel
    }
}

private struct CatalogMetadata {
    let ids: Set<String>
    let inventory: [String: InventoryDefinition]
    let categories: [String: Set<String>]
    let parameters: ParameterSources
    let labels: ReviewedLabels

    init(_ sources: CatalogSources) throws {
        let decoder = JSONDecoder()
        let categories = try decoder.decode(JSONValue.self, from: sources.categories)
        let inventory = try decoder.decode(JSONValue.self, from: sources.inventory)
        let tags = try decoder.decode(JSONValue.self, from: sources.mechanismTags)
        guard categories["schema"]?.stringValue == "autospire-catalog-v1", categories["type"]?.stringValue == "catalog",
              categories["game_build"]?.stringValue == StaticCatalog.gameBuild,
              let members = categories["categories"]?.objectValue else {
            throw CatalogError.invalid("category catalog build or schema")
        }
        guard inventory["schema"]?.stringValue == "wide-entity-design-source-inventory-v1",
              let digest = inventory["source_sha256"]?.stringValue, isContentID(digest),
              ["known", "unknown", "not_applicable"].enumerated().allSatisfy({
                  inventory["status_codes"]?[String($0.offset)]?.stringValue == $0.element
              }) else { throw CatalogError.invalid("definition inventory schema or availability codes") }
        let ids = try uniqueStrings(categories["model_ids"], subject: "registered model")
        guard !ids.isEmpty else { throw CatalogError.invalid("empty model registry") }
        let definitions = try catalogIndex(inventory["definitions"], key: "model_id", subject: "inventory definition")
        try validateIdentitySet(ids, keys: definitions.keys, subject: "definition inventory")
        let parameters = try ParameterSources(sources.parameterSources)
        guard parameters.inventoryHash == sha256Hex(sources.inventory) else {
            throw CatalogError.invalid("definition inventory digest does not match the manifest")
        }
        self.ids = ids
        self.inventory = try Dictionary(uniqueKeysWithValues: definitions.map { id, value in
            (id, try InventoryDefinition(value, ids: ids, id: id))
        })
        self.categories = try Dictionary(uniqueKeysWithValues: members.map { field, value in
            (field, try uniqueStrings(value, subject: "category member " + field))
        })
        self.parameters = parameters
        labels = try ReviewedLabels(tags, ids: ids, categoryHash: sha256Hex(sources.categories), parameterSources: parameters)
    }

    func nativeFields(_ profile: StaticCatalogDefinition) throws -> [String: JSONValue]? {
        let fields = profile.native
        guard fields.objectValue != nil else { throw CatalogError.invalid("invalid native fields for " + profile.kind) }
        func project(_ field: String, _ decode: (JSONValue) throws -> JSONValue) throws -> JSONValue {
            guard let raw = fields[field] else { return ObservationFields.absent }
            switch raw["state"]?.stringValue {
            case "unknown": return ObservationFields.unknown
            case "not_applicable": return ObservationFields.inapplicable
            case "known":
                if let value = raw["value"] { return ObservationFields.known(try decode(value)) }
                fallthrough
            default: throw CatalogError.invalid("invalid native field availability for " + field)
            }
        }
        func simple(_ field: String, _ allowed: Set<String>) throws -> JSONValue {
            try project(field) { value in
                guard let name = value.stringValue, allowed.contains(name) else {
                    throw CatalogError.invalid("unsupported " + field + " value")
                }
                return value
            }
        }
        func category(_ field: String) throws -> JSONValue {
            let key = profile.kind.lowercased() + ":" + field
            guard fields[field]?["state"]?.stringValue == "known" else {
                return try project(field) { $0 }
            }
            guard let allowed = categories[key] else { throw CatalogError.invalid("missing category " + key) }
            return try simple(field, allowed)
        }
        func collection(_ field: String, _ validate: (String) -> Bool) throws -> JSONValue {
            try project(field) { value in
                let values = try uniqueStrings(value, subject: field)
                guard values.allSatisfy(validate) else { throw CatalogError.invalid("unsupported " + field + " value") }
                return jsonStrings(values.sorted(by: catalogOrder))
            }
        }
        func poolIDs() throws -> JSONValue {
            try collection("pool_ids") { ids.contains($0) && $0.hasPrefix(profile.kind + "_POOL.") }
        }
        func cost(_ field: String) throws -> JSONValue {
            try project(field) { value in
                switch value["mode"]?.stringValue {
                case "fixed":
                    if let amount = value["amount"]?.wireIndex {
                        return .object(["kind": .string("fixed"), "amount": .number(Double(amount))])
                    }
                case "x", "none":
                    if value["amount"] == .null, let mode = value["mode"] { return .object(["kind": mode]) }
                default: break
                }
                throw CatalogError.invalid("invalid native static cost")
            }
        }
        switch profile.kind {
        case "CARD":
            let keywords = Set(["Exhaust", "Ethereal", "Innate", "Unplayable", "Retain", "Sly", "Eternal"])
            let tags = Set(["Strike", "Defend", "Minion", "OstyAttack", "Shiv"])
            return try [
                "card_type": category("card_type"), "rarity": category("rarity"), "target_type": category("target_type"),
                "energy_cost": cost("energy_cost"), "star_cost": cost("star_cost"),
                "keywords": collection("keywords", keywords.contains), "native_tags": collection("tags", tags.contains),
                "pool_ids": poolIDs()
            ]
        case "POTION":
            return try [
                "rarity": simple("rarity", ["None", "Common", "Uncommon", "Rare", "Event", "Token"]),
                "target_type": category("target_type"), "usage": category("usage"), "pool_ids": poolIDs()
            ]
        case "RELIC":
            return try ["rarity": simple("rarity", ["None", "Starter", "Common", "Uncommon", "Rare", "Shop", "Event", "Ancient"]),
                        "pool_ids": poolIDs()]
        case "POWER":
            return try ["stack_type": category("stack_type")]
        default:
            return nil
        }
    }
}
