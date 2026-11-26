import Foundation

public enum SharedAssetKind: String, Codable, Sendable {
    case deck
    case mapLayout = "map_layout"
    case publicFace = "public_face"

    fileprivate var fields: [String] {
        switch self {
        case .deck: ["groups", "display_order", "sequence"]
        case .mapLayout: ["act", "nodes"]
        case .publicFace: ["title", "description", "notes"]
        }
    }
}

public struct SharedAsset: Codable, Equatable, Sendable {
    public let id: String
    public let kind: SharedAssetKind
    public let value: JSONValue

    public init(id: String, kind: SharedAssetKind, value: JSONValue) {
        self.id = id
        self.kind = kind
        self.value = value
    }

    public init(json: JSONValue) throws {
        guard hasFields(json, ["id", "kind", "value"]),
              let id = json["id"]?.stringValue, isContentID(id),
              let kindName = json["kind"]?.stringValue,
              let kind = SharedAssetKind(rawValue: kindName), let value = json["value"] else {
            throw SharedAssetError.invalid("expected a typed immutable content record")
        }
        self.init(id: id, kind: kind, value: value)
    }

    public var json: JSONValue {
        .object(["id": .string(id), "kind": .string(kind.rawValue), "value": value])
    }

    public init(from decoder: any Decoder) throws {
        try self.init(json: JSONValue(from: decoder))
    }

    public func encode(to encoder: any Encoder) throws {
        try json.encode(to: encoder)
    }
}

public enum SharedAssetError: Error, Equatable, LocalizedError {
    case invalid(String)
    case invalidReceiptReference

    public var errorDescription: String? {
        switch self {
        case .invalid(let detail): "Invalid shared asset: \(detail)"
        case .invalidReceiptReference: "Invalid CLI receipt before_observation reference"
        }
    }
}

private func hasFields(_ value: JSONValue, _ keys: [String]) -> Bool {
    guard let fields = value.objectValue else { return false }
    return fields.count == keys.count && keys.allSatisfy { fields[$0] != nil }
}

private func receiptObservesBefore(_ status: JSONValue?) -> Bool {
    status == .string("abandoned") || status == .string("interrupted")
}

private func matchesReceiptBefore(_ identity: JSONValue?, snapshot: JSONValue) -> Bool {
    guard snapshot["observation"]?.objectValue != nil,
          let identity, let runID = identity["run_id"]?.stringValue, !runID.isEmpty,
          let revision = identity["revision"]?.intValue, (0...9_007_199_254_740_991).contains(revision) else {
        return false
    }
    return identity["run_id"] == snapshot["decision"]?["run_id"]
        && revision == snapshot["decision"]?["revision"]?.intValue
}

/// The caller supplies whether the execution reused the before observation.
/// Swift JSON values have value semantics, so equality alone does not establish that provenance.
public func packCLIReceipt(_ receipt: JSONValue, before: JSONValue, observationIsReused: Bool = false) -> JSONValue {
    guard observationIsReused, receiptObservesBefore(receipt["status"]),
          matchesReceiptBefore(receipt["before"], snapshot: before),
          receipt["observed"] == before["observation"], var fields = receipt.objectValue,
          let identity = receipt["before"], let runID = identity["run_id"], let revision = identity["revision"] else {
        return receipt
    }
    fields["observed"] = .object(["kind": .string("before_observation"), "run_id": runID, "revision": revision])
    return .object(fields)
}

public func unpackCLIReceipt(_ receipt: JSONValue, before: JSONValue) throws -> JSONValue {
    guard let reference = receipt["observed"], reference["kind"] == .string("before_observation") else {
        return receipt
    }
    guard receiptObservesBefore(receipt["status"]),
          hasFields(reference, ["kind", "run_id", "revision"]),
          matchesReceiptBefore(receipt["before"], snapshot: before),
          reference["run_id"] == receipt["before"]?["run_id"],
          reference["revision"]?.intValue == receipt["before"]?["revision"]?.intValue,
          let observation = before["observation"], var fields = receipt.objectValue else {
        throw SharedAssetError.invalidReceiptReference
    }
    fields["observed"] = observation
    return .object(fields)
}

private let knownSharedFields: [String: SharedAssetKind] = ["deck": .deck, "face": .publicFace]
private let directSharedFields: [String: SharedAssetKind] = ["layout": .mapLayout, "content": .publicFace]

private enum SharedAvailability: String {
    case known
    case unknown
    case notApplicable = "not_applicable"
    case notProvided = "not_provided"

    init(checked value: JSONValue) throws {
        guard let raw = value["state"]?.stringValue, let state = Self(rawValue: raw),
              hasFields(value, state == .known ? ["state", "value"] : ["state"]) else {
            throw SharedAssetError.invalid("malformed shared field availability")
        }
        self = state
    }
}

private func checkAssetValue(_ value: JSONValue, kind: SharedAssetKind) throws {
    guard hasFields(value, kind.fields) else {
        throw SharedAssetError.invalid("unexpected fields for \(kind.rawValue)")
    }
    switch kind {
    case .deck:
        guard value["groups"]?.arrayValue != nil else {
            throw SharedAssetError.invalid("invalid deck groups")
        }
    case .mapLayout:
        guard let act = value["act"]?.intValue, (1...3).contains(act), value["nodes"]?.arrayValue != nil else {
            throw SharedAssetError.invalid("invalid map layout")
        }
    case .publicFace:
        for key in kind.fields {
            let field = value[key]!
            if try SharedAvailability(checked: field) == .known, field["value"]?.arrayValue == nil {
                throw SharedAssetError.invalid("invalid public_face \(key)")
            }
        }
    }
}

private func referenceID(_ wrapper: JSONValue) -> String? {
    guard wrapper["kind"] == .string("reference"), hasFields(wrapper, ["kind", "id"]),
          let id = wrapper["id"]?.stringValue, isContentID(id) else { return nil }
    return id
}

private func referenceValue(_ id: String) -> JSONValue {
    .object(["kind": .string("reference"), "id": .string(id)])
}

private func inlineValue(_ wrapper: JSONValue, kind: SharedAssetKind) throws -> JSONValue {
    guard wrapper["kind"] == .string("inline"), hasFields(wrapper, ["kind", "value"]),
          let value = wrapper["value"] else {
        throw SharedAssetError.invalid("expected a \(kind.rawValue) wrapper")
    }
    try checkAssetValue(value, kind: kind)
    return value
}

/// Return a new value only along paths changed by normalization or shared-reference handling.
private func rewriteShared(
    _ value: JSONValue,
    _ transform: (JSONValue, SharedAssetKind) throws -> JSONValue?
) throws -> JSONValue? {
    switch value {
    case .number(let number):
        guard number.isFinite else { throw CanonicalJSONError.nonFiniteNumber }
        return number == 0 && number.sign == .minus ? .number(0) : nil
    case .array(let rows):
        var copy: [JSONValue]?
        for (index, row) in rows.enumerated() {
            if let replacement = try rewriteShared(row, transform) {
                if copy == nil { copy = rows }
                copy![index] = replacement
            }
        }
        return copy.map(JSONValue.array)
    case .object(let fields):
        if (fields["kind"] == .string("inline") && fields["value"] != nil)
            || (fields["kind"] == .string("reference") && fields["id"] != nil) {
            throw SharedAssetError.invalid("shared wrapper outside a declared field")
        }
        var copy: [String: JSONValue]?
        for (key, field) in fields {
            let replacement: JSONValue?
            if let kind = knownSharedFields[key] {
                let state = try SharedAvailability(checked: field)
                if state == .known, let child = try transform(field["value"]!, kind) {
                    replacement = .object(["state": .string("known"), "value": child])
                } else {
                    replacement = nil
                }
            } else if let kind = directSharedFields[key] {
                replacement = try transform(field, kind)
            } else {
                replacement = try rewriteShared(field, transform)
            }
            if let replacement {
                if copy == nil { copy = fields }
                copy![key] = replacement
            }
        }
        return copy.map(JSONValue.object)
    default:
        return nil
    }
}

/// Compare the resulting JCS UTF-8 bytes to sort card groups.
public func cardGroupKey(description: JSONValue, views: JSONValue) throws -> String {
    func normalizedReference(_ wrapper: JSONValue, _ kind: SharedAssetKind) throws -> JSONValue? {
        if referenceID(wrapper) != nil { return nil }
        let raw = try inlineValue(wrapper, kind: kind)
        let normalized = try rewriteShared(raw, normalizedReference) ?? raw
        return referenceValue(try contentID(kind: kind.rawValue, value: normalized))
    }
    let group = JSONValue.object(["description": description, "views": views])
    return try canonicalJSON(rewriteShared(group, normalizedReference) ?? group)
}

/// A store is scoped to one run and is used synchronously by its owning session.
public final class SharedAssetStore {
    public typealias Reader = (String) throws -> SharedAsset?
    public typealias Writer = (SharedAsset) throws -> Void

    private struct Dependency {
        let id: String
        let kind: SharedAssetKind
    }

    private final class Entry {
        let asset: SharedAsset
        let computedID: String
        let characters: Int
        let dependencies: [Dependency]
        let storedInlineChildren: Bool

        init(
            asset: SharedAsset, computedID: String, characters: Int,
            dependencies: [Dependency], storedInlineChildren: Bool
        ) {
            self.asset = asset
            self.computedID = computedID
            self.characters = characters
            self.dependencies = dependencies
            self.storedInlineChildren = storedInlineChildren
        }
    }

    private struct Graph {
        var entries: [String: Entry] = [:]
        var writeOrder: [Entry] = []
    }

    private static let maximumCachedRecords = 64
    private static let maximumCachedCharacters = 256 * 1024
    private let readAsset: Reader?
    private let writeAsset: Writer?
    private var imported: [String: SharedAsset] = [:]
    private var written: Set<String> = []
    private var resident: [String: Entry] = [:]
    private var external: [String: Entry] = [:]
    private var useOrder: [String] = []
    private var cachedCharacters = 0
    private var runID: String?

    public init(assets: [SharedAsset] = [], readAsset: Reader? = nil, writeAsset: Writer? = nil) throws {
        self.readAsset = readAsset
        self.writeAsset = writeAsset
        for asset in assets {
            guard isContentID(asset.id) else {
                throw SharedAssetError.invalid("expected a typed immutable content record")
            }
            guard imported.updateValue(asset, forKey: asset.id) == nil else {
                throw SharedAssetError.invalid("duplicate imported asset \(asset.id)")
            }
        }
    }

    public func readSnapshot(_ snapshot: JSONValue) throws -> JSONValue {
        try bind(snapshot)
        let operation = Operation(store: self)
        let (packed, graph) = try operation.pack(snapshot)
        return try operation.expandSnapshot(packed, graph: graph)
    }

    public func writeSnapshot(_ snapshot: JSONValue) throws -> (snapshot: JSONValue, assets: [SharedAsset]) {
        try bind(snapshot)
        let operation = Operation(store: self, writing: true)
        let (packed, graph) = try operation.pack(snapshot)
        var assets: [SharedAsset] = []
        for entry in graph.writeOrder where !written.contains(entry.asset.id) {
            do {
                try writeAsset?(entry.asset)
                assets.append(entry.asset)
            } catch {
                try operation.confirmStored(entry, originalFailure: error)
            }
            remember(entry, external: writeAsset != nil)
        }
        return (packed, assets)
    }

    public func resolve(_ reference: JSONValue, kind: SharedAssetKind) throws -> JSONValue {
        guard let id = referenceID(reference) else {
            throw SharedAssetError.invalid("expected a reference and known asset kind")
        }
        let operation = Operation(store: self)
        let graph = try operation.graph([Dependency(id: id, kind: kind)])
        return try operation.expandAsset(id: id, graph: graph)
    }

    private func bind(_ snapshot: JSONValue) throws {
        guard snapshot["schema"] == .string("scene-action-v2"),
              let id = snapshot["decision"]?["run_id"]?.stringValue, !id.isEmpty,
              snapshot["observation"]?.objectValue != nil, snapshot["actions"]?.objectValue != nil else {
            throw SharedAssetError.invalid("expected a scene-action-v2 snapshot")
        }
        if let runID, !runID.utf8.elementsEqual(id.utf8) {
            throw SharedAssetError.invalid("a shared-asset store belongs to a single run")
        }
        runID = id
    }

    private func remember(_ entry: Entry, external useExternalCache: Bool) {
        let id = entry.asset.id
        written.insert(id)
        // Raw parents with inline children are reloaded so the child values
        // remain available even after separate cache entries are evicted.
        if entry.storedInlineChildren { return }
        if readAsset == nil || !useExternalCache {
            resident[id] = entry
            if readAsset == nil { imported.removeValue(forKey: id) }
            return
        }
        guard entry.characters <= Self.maximumCachedCharacters, external[id] == nil else { return }
        while useOrder.count >= Self.maximumCachedRecords
            || cachedCharacters + entry.characters > Self.maximumCachedCharacters {
            let oldest = useOrder.removeFirst()
            cachedCharacters -= external.removeValue(forKey: oldest)!.characters
        }
        external[id] = entry
        useOrder.append(id)
        cachedCharacters += entry.characters
    }

    private func cached(_ id: String) -> Entry? {
        if let resident = resident[id] { return resident }
        guard let entry = external[id] else { return nil }
        useOrder.remove(at: useOrder.firstIndex(of: id)!)
        useOrder.append(id)
        return entry
    }

    private final class Operation {
        let store: SharedAssetStore
        let writing: Bool
        var local: [String: Entry] = [:]
        var loaded: [String: Entry] = [:]
        var missing: Set<String> = []
        private var faceIdentities: [JSONValue: (id: String, characters: Int)] = [:]

        init(store: SharedAssetStore, writing: Bool = false) {
            self.store = store
            self.writing = writing
        }

        func pack(_ snapshot: JSONValue) throws -> (JSONValue, Graph) {
            var roots: [Dependency] = []
            let rewritten = try rewriteShared(snapshot) { wrapper, kind in
                let id = try index(wrapper, kind: kind)
                roots.append(Dependency(id: id, kind: kind))
                return referenceID(wrapper) == nil ? referenceValue(id) : nil
            }
            return (rewritten ?? snapshot, try graph(roots))
        }

        private func index(_ wrapper: JSONValue, kind: SharedAssetKind) throws -> String {
            if let id = referenceID(wrapper) { return id }
            let entry = try normalize(inlineValue(wrapper, kind: kind), kind: kind)
            let id = entry.asset.id
            if local[id] == nil { local[id] = entry }
            return id
        }

        private func normalize(_ raw: JSONValue, kind: SharedAssetKind, storedID: String? = nil) throws -> Entry {
            var dependencies: [Dependency] = []
            var storedInlineChildren = false
            let value = try rewriteShared(raw) { wrapper, childKind in
                let id = try index(wrapper, kind: childKind)
                dependencies.append(Dependency(id: id, kind: childKind))
                if referenceID(wrapper) != nil { return nil }
                if storedID != nil { storedInlineChildren = true }
                return referenceValue(id)
            } ?? raw
            let identity = try identify(value, kind: kind)
            return Entry(
                asset: SharedAsset(id: storedID ?? identity.id, kind: kind, value: value),
                computedID: identity.id, characters: identity.characters,
                dependencies: dependencies, storedInlineChildren: storedInlineChildren
            )
        }

        private func identify(_ value: JSONValue, kind: SharedAssetKind) throws -> (id: String, characters: Int) {
            if kind == .publicFace, let previous = faceIdentities[value] { return previous }
            let encoded = try canonicalJSON(.object(["kind": .string(kind.rawValue), "value": value]))
            let result = (id: sha256Hex(Data(encoded.utf8)), characters: encoded.utf16.count)
            if kind == .publicFace { faceIdentities[value] = result }
            return result
        }

        private func checkKind(_ asset: SharedAsset, for dependency: Dependency) throws {
            guard asset.kind == dependency.kind else {
                throw SharedAssetError.invalid(
                    "expected \(dependency.kind.rawValue) for \(dependency.id), found \(asset.kind.rawValue)"
                )
            }
        }

        private func fromStorage(_ raw: SharedAsset, for dependency: Dependency) throws -> Entry {
            guard raw.id == dependency.id else {
                throw SharedAssetError.invalid("repository returned another content ID")
            }
            try checkKind(raw, for: dependency)
            try checkAssetValue(raw.value, kind: raw.kind)
            return try normalize(raw.value, kind: raw.kind, storedID: raw.id)
        }

        private func lookup(_ dependency: Dependency) throws -> Entry? {
            let id = dependency.id
            let staged = writing && store.imported[id] != nil ? nil : local[id]
            if let entry = staged ?? loaded[id] ?? store.cached(id) {
                try checkKind(entry.asset, for: dependency)
                return entry
            }
            if missing.contains(id) { return nil }
            guard let raw = try store.imported[id] ?? store.readAsset?(id) else {
                missing.insert(id)
                return nil
            }
            let entry = try fromStorage(raw, for: dependency)
            loaded[id] = entry
            return entry
        }

        func graph(_ roots: [Dependency]) throws -> Graph {
            var graph = Graph()
            var visiting: Set<String> = []
            // A parent supplied by storage may introduce an inline child
            // referred to by one of the other roots.
            for root in roots { _ = try lookup(root) }
            func verify(_ dependency: Dependency) throws {
                let id = dependency.id
                if let verified = graph.entries[id] {
                    try checkKind(verified.asset, for: dependency)
                    return
                }
                guard visiting.insert(id).inserted else {
                    throw SharedAssetError.invalid("cyclic shared reference \(id)")
                }
                guard let entry = try lookup(dependency) else {
                    throw SharedAssetError.invalid("unresolved shared reference \(id)")
                }
                for child in entry.dependencies { try verify(child) }
                visiting.remove(id)
                guard entry.computedID == id else {
                    throw SharedAssetError.invalid("content hash mismatch for \(id)")
                }
                graph.entries[id] = entry
                graph.writeOrder.append(entry)
            }
            for root in roots { try verify(root) }
            for entry in graph.writeOrder where loaded[entry.asset.id] === entry {
                store.remember(entry, external: true)
            }
            return graph
        }

        func confirmStored(_ entry: Entry, originalFailure: any Error) throws {
            let raw: SharedAsset?
            do {
                raw = try store.readAsset?(entry.asset.id)
            } catch {
                throw originalFailure
            }
            guard let raw else { throw originalFailure }
            let dependency = Dependency(id: entry.asset.id, kind: entry.asset.kind)
            let recovered = try fromStorage(raw, for: dependency)
            guard recovered.computedID == entry.asset.id else {
                throw SharedAssetError.invalid("content hash mismatch for \(entry.asset.id)")
            }
        }

        func expandSnapshot(_ snapshot: JSONValue, graph: Graph) throws -> JSONValue {
            let expander = Expander(graph)
            return try rewriteShared(snapshot, expander.inline) ?? snapshot
        }

        func expandAsset(id: String, graph: Graph) throws -> JSONValue {
            try Expander(graph).expand(id)
        }
    }

    private final class Expander {
        let graph: Graph
        var expanded: [String: JSONValue] = [:]

        init(_ graph: Graph) { self.graph = graph }

        func inline(_ reference: JSONValue, kind: SharedAssetKind) throws -> JSONValue? {
            .object(["kind": .string("inline"), "value": try expand(reference["id"]!.stringValue!)])
        }

        func expand(_ id: String) throws -> JSONValue {
            if let value = expanded[id] { return value }
            let entry = graph.entries[id]!
            let value = try entry.dependencies.isEmpty
                ? entry.asset.value
                : rewriteShared(entry.asset.value, inline) ?? entry.asset.value
            expanded[id] = value
            return value
        }
    }
}
