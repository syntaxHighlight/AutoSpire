import AutoSpireCore

public struct CardSelection: Sendable, Equatable {
    public let candidates: [String]
    public let minimum: Int
    public let maximum: Int
    public let ordered: Bool
    public let cancelable: Bool
    let indices: [String: Int]
    private let ranks: [Int]?
    private let eligibleCounts: [Int]

    public init(
        candidates: [String], minimum: Int, maximum: Int, ordered: Bool,
        cancelable: Bool = false, definitions: [String: String]? = nil
    ) throws {
        guard minimum >= 0, minimum <= maximum, maximum <= candidates.count, !ordered || maximum > 1 else {
            throw ActionContractError.invalid("invalid card selection bounds or order")
        }
        var indices: [String: Int] = [:]
        for (index, key) in candidates.enumerated() {
            guard !key.isEmpty, indices.updateValue(index, forKey: key) == nil else {
                throw ActionContractError.invalid("card candidates must have distinct nonempty references")
            }
        }
        self.candidates = candidates
        self.minimum = minimum
        self.maximum = maximum
        self.ordered = ordered
        self.cancelable = cancelable
        self.indices = indices
        if let definitions {
            let names = candidates.compactMap { definitions[$0] }
            guard ordered, names.count == candidates.count, names.allSatisfy(actionCardDefinition) else {
                throw ActionContractError.invalid("definition order requires known deck card definitions")
            }
            let sorted = Set(names).sorted { $0.utf16.lexicographicallyPrecedes($1.utf16) }
            let rank = Dictionary(uniqueKeysWithValues: sorted.enumerated().map { ($1, $0) })
            let ranks = names.compactMap { rank[$0] }
            self.ranks = ranks
            var counts = Array(repeating: 0, count: sorted.count)
            for position in ranks { counts[position] += 1 }
            var remaining = 0
            for position in counts.indices.reversed() {
                remaining += counts[position]
                counts[position] = remaining
            }
            eligibleCounts = counts
        } else {
            ranks = nil
            eligibleCounts = []
        }
    }

    private struct SelectionState {
        var selected: [Int] = []
        var used: Set<Int> = []
        var usedAtLastRank = 0
        var last: Int { selected.last ?? -1 }
        var count: Int { selected.count }
    }

    private func canSelect(_ index: Int, from state: SelectionState) -> Bool {
        if state.count >= maximum { return false }
        if !ordered {
            return index > state.last && state.count + candidates.count - index >= minimum
        }
        if state.used.contains(index) { return false }
        guard let ranks else { return true }
        let lastRank = state.last == -1 ? -1 : ranks[state.last]
        let rank = ranks[index]
        let usedInSuffix = rank == lastRank ? state.usedAtLastRank : 0
        return rank >= lastRank && state.count + eligibleCounts[rank] - usedInSuffix >= minimum
    }

    private func append(_ key: String, to state: inout SelectionState) -> Bool {
        guard let index = indices[key], canSelect(index, from: state) else { return false }
        if ordered { state.used.insert(index) }
        if let ranks {
            state.usedAtLastRank = state.last != -1 && ranks[state.last] == ranks[index]
                ? state.usedAtLastRank + 1 : 1
        }
        state.selected.append(index)
        return true
    }

    func indices(for picks: [String]) -> [Int]? {
        guard (minimum...maximum).contains(picks.count) else { return nil }
        var state = SelectionState()
        for key in picks {
            guard append(key, to: &state) else { return nil }
        }
        return state.selected
    }

    func inspect(_ suffix: ArraySlice<ActionToken>, in action: CompositionalAction) -> ActionPrefix {
        var state = SelectionState()
        for (offset, token) in suffix.enumerated() {
            switch token {
            case .cancel where action == .pendingCards && cancelable && suffix.count == 1:
                return .complete(.cancel)
            case .listEnd where offset == suffix.count - 1 && state.count >= minimum:
                return .complete(action.action(cards: state.selected.map { candidates[$0] }))
            case .object(let role, let key) where role == action.role:
                guard append(key, to: &state) else { return .invalid }
            default: return .invalid
            }
        }
        var next: [ActionToken] = []
        if state.count == 0 && cancelable { next.append(.cancel) }
        if state.count >= minimum { next.append(.listEnd) }
        if state.count < maximum {
            let start = ordered ? 0 : state.last + 1
            for index in start..<candidates.count where canSelect(index, from: state) {
                next.append(.object(action.role, candidates[index]))
            }
        }
        return next.isEmpty ? .invalid : .branch(next)
    }
}

public struct ActionSpace: Sendable {
    public let roots: [ActionRoot]
    public let hasChoice: Bool
    private let finite: Set<CompleteAction>
    private let selections: [CompositionalAction: CardSelection]
    private let trie: [Node]

    private struct Node: Sendable {
        var edges: [ActionToken: Int] = [:]
        var edgeOrder: [ActionToken] = []
        var action: CompleteAction?
        var composition: CompositionalAction?
    }

    public init(roots: [ActionRoot], selections: [CompositionalAction: CardSelection] = [:]) throws {
        guard !roots.isEmpty else { throw ActionContractError.incomplete("empty active domain") }
        var trie = [Node()]
        var finite: Set<CompleteAction> = []
        var compositions: Set<CompositionalAction> = []
        for root in roots {
            let prefix = root.prefix
            guard !prefix.isEmpty, prefix.allSatisfy(\.isWellFormed) else {
                throw ActionContractError.invalid("invalid action parameter or fixed prefix")
            }
            var current = 0
            for token in prefix {
                guard trie[current].action == nil else {
                    throw ActionContractError.invalid("complete action has a legal extension")
                }
                if let next = trie[current].edges[token] {
                    current = next
                } else {
                    let next = trie.count
                    trie[current].edges[token] = next
                    trie[current].edgeOrder.append(token)
                    trie.append(Node())
                    current = next
                }
            }
            switch root {
            case .finite(let action):
                guard finite.insert(action).inserted else {
                    throw ActionContractError.invalid("duplicate complete action")
                }
                guard trie[current].edges.isEmpty, trie[current].composition == nil else {
                    throw ActionContractError.invalid("complete action has a legal extension")
                }
                trie[current].action = action
            case .composition(let composition):
                guard compositions.insert(composition).inserted, let selection = selections[composition],
                      !selection.cancelable || composition == .pendingCards,
                      trie[current].action == nil else {
                    throw ActionContractError.invalid("duplicate or invalid card argument rule")
                }
                trie[current].composition = composition
            }
        }
        guard compositions == Set(selections.keys) else {
            throw ActionContractError.invalid("selection contract without matching root")
        }
        if let pending = selections[.pendingCards], pending.minimum <= 1, pending.maximum >= 1 {
            for case .choose(let selected, nil) in finite where pending.indices[selected[0]] != nil {
                throw ActionContractError.invalid("finite choice duplicates a pending singleton")
            }
        }
        self.roots = roots
        self.finite = finite
        self.selections = selections
        self.trie = trie
        if roots.count == 1, case .composition(let composition) = roots[0], let selection = selections[composition] {
            var suffix: [ActionToken] = []
            while case .branch(let next) = selection.inspect(suffix[...], in: composition) {
                if next.count > 1 { break }
                suffix.append(next[0])
            }
            if case .complete = selection.inspect(suffix[...], in: composition) {
                hasChoice = false
            } else {
                hasChoice = true
            }
        } else {
            hasChoice = roots.count > 1
        }
    }

    public var json: JSONValue {
        var rules: [JSONValue] = []
        var contiguous: [JSONValue] = []
        for root in roots {
            switch root {
            case .finite(let action):
                contiguous.append(action.json)
            case .composition(let composition):
                if !contiguous.isEmpty {
                    rules.append(.object(["kind": .string("finite"), "legal": .array(contiguous)]))
                    contiguous = []
                }
                rules.append(composition.json)
            }
        }
        if !contiguous.isEmpty {
            rules.append(.object(["kind": .string("finite"), "legal": .array(contiguous)]))
        }
        return .object(["kind": .string("active"), "rules": .array(rules)])
    }

    /// Roots are ordered by first publication. Prefixes include the root's
    /// fixed tokens; conditional decoding begins with that prefix installed.
    public func inspect(root: ActionRoot, prefix: [ActionToken]) -> ActionPrefix {
        guard contains(root) else { return .invalid }
        let fixed = root.prefix
        if prefix.count < fixed.count {
            guard fixed.starts(with: prefix) else { return .invalid }
            return .branch([fixed[prefix.count]])
        }
        guard prefix.starts(with: fixed) else { return .invalid }
        switch root {
        case .finite(let action):
            return prefix.count == fixed.count ? .complete(action) : .invalid
        case .composition(let composition):
            return selections[composition]?.inspect(prefix.dropFirst(fixed.count), in: composition) ?? .invalid
        }
    }

    public func inspect(prefix: [ActionToken]) -> ActionPrefix {
        var current = 0
        for index in prefix.indices {
            let node = trie[current]
            if let next = node.edges[prefix[index]] {
                current = next
            } else if let composition = node.composition, let selection = selections[composition] {
                return selection.inspect(prefix[index...], in: composition)
            } else {
                return .invalid
            }
        }
        let node = trie[current]
        if let action = node.action { return .complete(action) }
        if let composition = node.composition, let selection = selections[composition],
           case .branch(let selectionNext) = selection.inspect(ArraySlice(), in: composition) {
            return .branch(node.edgeOrder + selectionNext)
        }
        return node.edgeOrder.isEmpty ? .invalid : .branch(node.edgeOrder)
    }

    public func root(for action: CompleteAction) -> ActionRoot? {
        if finite.contains(action) { return .finite(action) }
        return completedComposition(for: action).map { .composition($0.composition) }
    }

    func completedComposition(for action: CompleteAction) -> (composition: CompositionalAction, indices: [Int])? {
        let composition: CompositionalAction
        switch action {
        case .buy(let entry, .some): composition = .purchaseCards(shopEntry: entry)
        case .choose(let selected, .some):
            guard selected.count == 1 else { return nil }
            composition = .optionCards(option: selected[0])
        case .choose(_, nil), .cancel: composition = .pendingCards
        default: return nil
        }
        guard let selection = selections[composition] else { return nil }
        if action == .cancel { return selection.cancelable ? (composition, []) : nil }
        guard let picks = composition.cards(in: action),
              let indices = selection.indices(for: picks) else { return nil }
        return (composition, indices)
    }

    public func tokens(for action: CompleteAction) -> [ActionToken]? {
        guard let root = root(for: action) else { return nil }
        switch root {
        case .finite: return root.prefix
        case .composition(let composition):
            if action == .cancel { return composition.prefix + [.cancel] }
            guard let cards = composition.cards(in: action) else { return nil }
            return composition.prefix + cards.map { .object(composition.role, $0) } + [.listEnd]
        }
    }

    public func isOrdered(_ root: ActionRoot) -> Bool {
        guard case .composition(let composition) = root else { return false }
        return selections[composition]?.ordered == true
    }

    package func hasSameDomain(as other: ActionSpace) -> Bool {
        roots == other.roots && selections == other.selections
    }

    package func maximumSelectionCount(for root: ActionRoot) -> Int? {
        guard case .composition(let composition) = root else { return nil }
        return selections[composition]?.maximum
    }

    private func contains(_ root: ActionRoot) -> Bool {
        switch root {
        case .finite(let action): return finite.contains(action)
        case .composition(let composition): return selections[composition] != nil
        }
    }
}

func actionCardDefinition(_ value: String) -> Bool {
    guard value.hasPrefix("CARD."), value.utf8.count > 5 else { return false }
    return value.utf8.dropFirst(5).allSatisfy { (65...90).contains($0) || (48...57).contains($0) || $0 == 95 }
}
