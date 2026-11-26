import AutoSpireBridge

enum PolicyActionRoot: Equatable, Sendable {
    case finite(CompleteAction, [ActionToken])
    case composition(ActionRoot)

    var prefix: [ActionToken] {
        switch self {
        case .finite(_, let tokens): tokens
        case .composition(let root): root.prefix
        }
    }

    fileprivate var key: ActionRoot {
        switch self {
        case .finite(let action, _): .finite(action)
        case .composition(let root): root
        }
    }
}

/// The model's root distribution over the published complete actions and multi-card branches.
struct PolicyActionDomain: Sendable {
    let roots: [PolicyActionRoot]
    private let indices: [ActionRoot: Int]
    private let space: ActionSpace

    init(space: ActionSpace) throws {
        self.space = space
        roots = try space.roots.flatMap { root -> [PolicyActionRoot] in
            switch root {
            case .finite(let action):
                return [.finite(action, root.prefix)]
            case .composition:
                if let maximum = space.maximumSelectionCount(for: root), maximum <= 1 {
                    return try Self.expand(root, in: space)
                }
                return [.composition(root)]
            }
        }
        var indices: [ActionRoot: Int] = [:]
        for (index, root) in roots.enumerated() {
            guard indices.updateValue(index, forKey: root.key) == nil else {
                throw ActionContractError.invalid("duplicate model action root")
            }
        }
        self.indices = indices
    }

    func index(of action: CompleteAction) -> Int? {
        if let index = indices[.finite(action)] { return index }
        return space.root(for: action).flatMap { indices[$0] }
    }

    private static func expand(_ root: ActionRoot, in space: ActionSpace) throws -> [PolicyActionRoot] {
        let fixed = root.prefix
        func visit(_ prefix: [ActionToken]) throws -> [PolicyActionRoot] {
            switch space.inspect(root: root, prefix: prefix) {
            case .complete(let action):
                // A singleton already has its card token. Keep the terminator as the empty choice's feature.
                let tokens = prefix.count == fixed.count + 2 && prefix.last == .listEnd
                    ? Array(prefix.dropLast()) : prefix
                return [.finite(action, tokens)]
            case .branch(let next):
                return try next.flatMap { try visit(prefix + [$0]) }
            case .invalid:
                throw ActionContractError.invalid("bounded selection has an invalid legal prefix")
            }
        }
        return try visit(fixed)
    }
}
