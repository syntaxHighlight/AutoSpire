import AutoSpireBridge
import AutoSpireCore

public struct TokenComponent: Sendable {
    public let record: EntityRecord
    public let role: String?

    public init(_ record: EntityRecord, role: String? = nil) {
        self.record = record.modelContent
        self.role = role
    }
}

/// Components of one model token. An attached entity uses the same base fields as scene encoding.
public struct ModelToken: Sendable {
    public let components: [TokenComponent]

    public init(components: [TokenComponent]) {
        self.components = components
    }

    public init(_ record: EntityRecord) {
        self.init(components: [TokenComponent(record)])
    }
}

public enum ActionReferenceRole: Int, CaseIterable, Hashable, Sendable {
    case source, target, reward, shopEntry, choiceItem, selectedCard, argumentCard, mapPosition, crystalCell

    fileprivate init?(_ token: ActionToken) {
        switch token {
        case .object(.source, _): self = .source
        case .object(.target, _): self = .target
        case .object(.reward, _): self = .reward
        case .object(.shopEntry, _): self = .shopEntry
        case .object(.choiceItem, _): self = .choiceItem
        case .object(.selectedCard, _): self = .selectedCard
        case .object(.argumentCard, _): self = .argumentCard
        case .mapPosition: self = .mapPosition
        case .crystalCell: self = .crystalCell
        default: return nil
        }
    }
}

public struct ActionSceneRelation: Hashable, Sendable {
    public let actionPosition: Int
    public let scenePosition: Int
    public let role: ActionReferenceRole

    public init(actionPosition: Int, scenePosition: Int, role: ActionReferenceRole) {
        self.actionPosition = actionPosition
        self.scenePosition = scenePosition
        self.role = role
    }
}

public struct ModelActionToken: Sendable {
    public let token: ModelToken
    public let scenePosition: Int?
    public let referenceRole: ActionReferenceRole?

    init(token: ModelToken, scenePosition: Int?, referenceRole: ActionReferenceRole? = nil) {
        self.token = token
        self.scenePosition = scenePosition
        self.referenceRole = referenceRole
    }
}

public enum ActionRecords {
    public static func feature(_ token: ActionToken, scene: SceneRecords, ordinal: Int? = nil) throws -> ModelActionToken {
        var fields = token.json.objectValue ?? [:]
        fields.removeValue(forKey: "key")
        if let ordinal {
            fields["selection_ordinal"] = .number(Double(ordinal))
        }
        let role = EntityRecord(kind: "action_token", fields: fields)
        let entity: SceneEntity?
        switch token {
        case .object(_, let reference):
            entity = try scene.entity(referencedBy: reference)
        case .mapPosition(let row, let col):
            entity = scene.entities.first {
                $0.address.collection == "map.nodes"
                    && $0.record.fields["position"]?["row"]?.intValue == row
                    && $0.record.fields["position"]?["col"]?.intValue == col
            }
            guard entity != nil else {
                throw ModelInputError.unresolvedReference("map node (\(row), \(col))")
            }
        case .crystalCell(let x, let y):
            entity = scene.entities.first {
                $0.address.collection == "scene.cells"
                    && $0.record.fields["x"]?.intValue == x
                    && $0.record.fields["y"]?.intValue == y
            }
            guard entity != nil else {
                throw ModelInputError.unresolvedReference("crystal cell (\(x), \(y))")
            }
        default:
            entity = nil
        }
        let entityRole = fields["role"]?.stringValue ?? fields["kind"]?.stringValue
        return ModelActionToken(
            token: ModelToken(components: [TokenComponent(role)] + (entity.map {
                [TokenComponent($0.record, role: entityRole)]
            } ?? [])),
            scenePosition: entity.flatMap { scene.position(of: $0.address) },
            referenceRole: ActionReferenceRole(token))
    }

    /// Uses binding in the action's original scene. The ordinal applies only to ordered selections.
    public static func complete(
        _ action: CompleteAction, in space: ActionSpace, scene: SceneRecords, ordered: Bool
    ) throws -> [ModelActionToken] {
        guard let sequence = space.tokens(for: action) else {
            throw ModelInputError.invalidAction("Action does not have a canonical sequence")
        }
        var selected = 0
        return try sequence.map { token in
            let ordinal: Int?
            switch token {
            case .object(.selectedCard, _), .object(.argumentCard, _):
                ordinal = ordered ? selected : nil
                selected += 1
            default:
                ordinal = nil
            }
            return try feature(token, scene: scene, ordinal: ordinal)
        }
    }

    public static func attentionRelations(_ tokens: [ModelActionToken]) -> [ActionSceneRelation] {
        tokens.enumerated().compactMap { index, token in
            guard let position = token.scenePosition, let role = token.referenceRole else { return nil }
            return ActionSceneRelation(actionPosition: index, scenePosition: position, role: role)
        }
    }
}
