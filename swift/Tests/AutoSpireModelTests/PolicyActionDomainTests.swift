import AutoSpireBridge
import Testing

@testable import AutoSpireModel

@Suite struct PolicyActionDomainTests {
    @Test func requiredSingletonScoresAsOneCompleteAction() throws {
        let root = ActionRoot.composition(.pendingCards)
        let selection = try CardSelection(candidates: ["card"], minimum: 1, maximum: 1, ordered: false)
        let space = try ActionSpace(roots: [root], selections: [.pendingCards: selection])
        let domain = try PolicyActionDomain(space: space)

        let action = CompleteAction.choose(selected: ["card"], cards: nil)
        let prefix: [ActionToken] = [.operation(.choose), .object(.selectedCard, "card")]
        #expect(domain.roots == [.finite(action, prefix)])
        #expect(domain.index(of: action) == 0)
        #expect(space.root(for: action) == root)
        #expect(space.tokens(for: action) == prefix + [.listEnd])
        #expect(!space.hasChoice)
    }

    @Test func emptyCancelAndSingletonHaveDistinctRootsInPublishedOrder() throws {
        let selection = try CardSelection(
            candidates: ["first", "second"], minimum: 0, maximum: 1, ordered: false, cancelable: true)
        let space = try ActionSpace(
            roots: [.finite(.endTurn), .composition(.pendingCards)], selections: [.pendingCards: selection])
        let domain = try PolicyActionDomain(space: space)

        let empty = CompleteAction.choose(selected: [], cards: nil)
        let first = CompleteAction.choose(selected: ["first"], cards: nil)
        let second = CompleteAction.choose(selected: ["second"], cards: nil)
        #expect(domain.roots == [
            .finite(.endTurn, [.operation(.endTurn)]),
            .finite(.cancel, [.operation(.choose), .cancel]),
            .finite(empty, [.operation(.choose), .listEnd]),
            .finite(first, [.operation(.choose), .object(.selectedCard, "first")]),
            .finite(second, [.operation(.choose), .object(.selectedCard, "second")]),
        ])
        #expect([.endTurn, .cancel, empty, first, second].map(domain.index(of:)) == [0, 1, 2, 3, 4])
        #expect(domain.index(of: .choose(selected: ["first", "second"], cards: nil)) == nil)
        #expect(domain.index(of: .choose(selected: ["missing"], cards: nil)) == nil)
    }

    @Test func zeroCapacityHasOnlyPublishedEmptyAndCancelActions() throws {
        let selection = try CardSelection(
            candidates: ["unused"], minimum: 0, maximum: 0, ordered: false, cancelable: true)
        let space = try ActionSpace(roots: [.composition(.pendingCards)], selections: [.pendingCards: selection])
        let domain = try PolicyActionDomain(space: space)
        let empty = CompleteAction.choose(selected: [], cards: nil)

        #expect(domain.roots == [
            .finite(.cancel, [.operation(.choose), .cancel]),
            .finite(empty, [.operation(.choose), .listEnd]),
        ])
        #expect(domain.index(of: .choose(selected: ["unused"], cards: nil)) == nil)
    }

    @Test func boundedServicesAndLazyMultiCardBranchesShareOneRootDomain() throws {
        let service = CompositionalAction.purchaseCards(shopEntry: "service")
        let multi = CompositionalAction.optionCards(option: "parent")
        let one = try CardSelection(candidates: ["first", "second"], minimum: 1, maximum: 1, ordered: false)
        let two = try CardSelection(candidates: ["first", "second", "third"], minimum: 2, maximum: 2, ordered: true)
        let immediate = CompleteAction.buy(shopEntry: "offer", cards: nil)
        let space = try ActionSpace(
            roots: [.finite(immediate), .composition(service), .composition(multi)],
            selections: [service: one, multi: two])
        let domain = try PolicyActionDomain(space: space)

        let first = CompleteAction.buy(shopEntry: "service", cards: ["first"])
        let second = CompleteAction.buy(shopEntry: "service", cards: ["second"])
        #expect(domain.roots == [
            .finite(immediate, [.operation(.buy), .object(.shopEntry, "offer")]),
            .finite(first, [.operation(.buy), .object(.shopEntry, "service"), .object(.argumentCard, "first")]),
            .finite(second, [.operation(.buy), .object(.shopEntry, "service"), .object(.argumentCard, "second")]),
            .composition(.composition(multi)),
        ])
        #expect(domain.index(of: first) == 1)
        #expect(domain.index(of: second) == 2)
        #expect(domain.index(of: .choose(selected: ["parent"], cards: ["first", "second"])) == 3)
        #expect(domain.index(of: .choose(selected: ["parent"], cards: ["second", "first"])) == 3)
        #expect(domain.index(of: .choose(selected: ["parent"], cards: ["first"])) == nil)
        #expect(domain.index(of: .buy(shopEntry: "service", cards: [])) == nil)
        #expect(space.tokens(for: first) == domain.roots[1].prefix + [.listEnd])
    }
}
