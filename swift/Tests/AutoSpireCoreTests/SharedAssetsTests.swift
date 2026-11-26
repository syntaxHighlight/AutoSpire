import AutoSpireCore
import Foundation
import XCTest

final class SharedAssetsTests: XCTestCase {
    func testCanonicalJSONUsesUTF16KeyOrderAndECMAScriptNumbers() throws {
        let value = JSONValue.object([
            "\u{fb33}": .null, "😀": .bool(false), "€": .bool(true), "2": .number(-0.0),
            "10": .array([.number(1e30), .number(333333333.33333329), .string("\n")]),
        ])
        XCTAssertEqual(
            try canonicalJSON(value),
            #"{"10":[1e+30,333333333.3333333,"\n"],"2":0,"€":true,"😀":false,"דּ":null}"#
        )
        let values: [(UInt64, String)] = [
            (0x0000_0000_0000_0001, "5e-324"),
            (0x8000_0000_0000_0001, "-5e-324"),
            (0x7fef_ffff_ffff_ffff, "1.7976931348623157e+308"),
            (0x4340_0000_0000_0000, "9007199254740992"),
            (0x4430_0000_0000_0000, "295147905179352830000"),
            (0x44b5_2d02_c7e1_4af6, "1e+23"),
            (0x444b_1ae4_d6e2_ef4f, "999999999999999900000"),
            (0x444b_1ae4_d6e2_ef50, "1e+21"),
            (0x3eb0_c6f7_a0b5_ed8c, "9.999999999999997e-7"),
            (0x3eb0_c6f7_a0b5_ed8d, "0.000001"),
            (0x4314_3ff3_c1cb_0959, "1424953923781206.2"),
        ]
        for (bits, expected) in values {
            XCTAssertEqual(try canonicalJSON(.number(Double(bitPattern: bits))), expected)
        }
        XCTAssertEqual(
            try canonicalJSON(.string("\u{0f}\nA'B\"\\\"/\u{2028}")),
            #""\u000f\nA'B\"\\\"/"# + "\u{2028}\""
        )
        XCTAssertThrowsError(try canonicalJSON(.number(.infinity)))
        XCTAssertThrowsError(try canonicalJSON(.number(.nan)))
        XCTAssertThrowsError(try JSONDecoder().decode(JSONValue.self, from: Data(#"{"value":"\ud800"}"#.utf8)))
    }

    func testContentIdentityNormalizesEmbeddedChildrenAndLeavesCardReferencesLocal() throws {
        let source = fixture()
        let store = try SharedAssetStore()
        let first = try store.writeSnapshot(source)
        XCTAssertEqual(first.assets.map(\.kind), [.publicFace, .deck])
        let faceAsset = try XCTUnwrap(first.assets.first)
        let deckAsset = try XCTUnwrap(first.assets.last)
        XCTAssertEqual(
            faceAsset.id,
            sha256Hex(Data(#"{"kind":"public_face","value":{"description":{"state":"unknown"},"notes":{"state":"not_provided"},"title":{"state":"known","value":[{"emphasis":"plain","kind":"text","text":"Ä"}]}}}"#.utf8))
        )
        XCTAssertEqual(try cardGroupKey(description: group(inline(face))["description"]!, views: absent),
                       try cardGroupKey(description: group(reference(faceAsset.id))["description"]!, views: absent))
        XCTAssertEqual(
            try cardGroupKey(description: group(inline(face))["description"]!, views: absent),
            try canonicalJSON(.object([
                "description": deckAsset.value["groups"]![0]!["description"]!,
                "views": absent,
            ]))
        )
        XCTAssertEqual(first.snapshot["observation"]?["player"]?["deck"], known(reference(deckAsset.id)))
        XCTAssertEqual(first.snapshot["observation"]?["scene"]?["candidates"], source["observation"]?["scene"]?["candidates"])
        XCTAssertEqual(first.snapshot["actions"], source["actions"])
        let second = try store.writeSnapshot(fixture(2, deck: inline(deck(reference(faceAsset.id)))))
        XCTAssertTrue(second.assets.isEmpty)
        let cold = try SharedAssetStore(assets: first.assets)
        XCTAssertEqual(try cold.readSnapshot(first.snapshot), source)
        XCTAssertEqual(try cold.readSnapshot(second.snapshot), fixture(2))
        XCTAssertEqual(try cold.resolve(reference(deckAsset.id), kind: .deck), deck())
        XCTAssertThrowsError(try store.writeSnapshot(fixture(3, runID: "other")))
    }

    func testRejectsMissingWrongKindTamperedAndCyclicAssetReferences() throws {
        let packed = try SharedAssetStore().writeSnapshot(fixture())
        let faceAsset = try XCTUnwrap(packed.assets.first)
        let deckAsset = try XCTUnwrap(packed.assets.last)
        let store = try SharedAssetStore(assets: packed.assets)
        XCTAssertThrowsError(try store.readSnapshot(fixture(deck: reference(String(repeating: "a", count: 64))))) {
            XCTAssertTrue($0.localizedDescription.contains("unresolved shared reference"))
        }
        XCTAssertThrowsError(try store.readSnapshot(fixture(deck: reference(faceAsset.id)))) {
            XCTAssertTrue($0.localizedDescription.contains("expected deck"))
        }
        var tampered = try XCTUnwrap(deckAsset.value.objectValue)
        tampered["display_order"] = known(.array([]))
        let tamperedStore = try SharedAssetStore(assets: [
            faceAsset, SharedAsset(id: deckAsset.id, kind: .deck, value: .object(tampered)),
        ])
        XCTAssertThrowsError(try tamperedStore.readSnapshot(packed.snapshot)) {
            XCTAssertTrue($0.localizedDescription.contains("content hash mismatch"))
        }
        let cyclic = try SharedAssetStore(assets: [
            SharedAsset(id: deckAsset.id, kind: .deck, value: deck(reference(deckAsset.id))),
        ])
        XCTAssertThrowsError(try cyclic.readSnapshot(packed.snapshot)) {
            XCTAssertTrue($0.localizedDescription.contains("cyclic shared reference"))
        }
        XCTAssertThrowsError(try JSONDecoder().decode(
            SharedAsset.self,
            from: Data(#"{"id":"a","value":{},"kind":"unknown","extra":null}"#.utf8)
        ))
    }

    func testSelfContainedForwardReferencesAndStoredInlineChildren() throws {
        let first = try SharedAssetStore().writeSnapshot(fixture())
        let faceAsset = try XCTUnwrap(first.assets.first)
        let deckAsset = try XCTUnwrap(first.assets.last)
        let inspection = known(.array([.object(["content": inline(face)])]))
        let source = fixture(deck: inline(deck(reference(faceAsset.id))), inspections: inspection)
        let expected = fixture(inspections: inspection)
        let offline = try SharedAssetStore(readAsset: { _ in throw StorageFailure.unavailable })
        XCTAssertEqual(try offline.readSnapshot(source), expected)
        XCTAssertEqual(try offline.writeSnapshot(source).assets.map(\.kind), [.publicFace, .deck])

        var reads: [String] = []
        let cold = try SharedAssetStore(readAsset: { id in
            reads.append(id)
            guard id == deckAsset.id else { throw StorageFailure.unavailable }
            return SharedAsset(id: deckAsset.id, kind: .deck, value: deck())
        })
        XCTAssertEqual(try cold.readSnapshot(first.snapshot), fixture())
        XCTAssertEqual(try cold.readSnapshot(first.snapshot), fixture())
        XCTAssertEqual(reads, [deckAsset.id, deckAsset.id])
    }

    func testWriteRetryAndColdReadReuseVerifiedSmallAssets() throws {
        var disk: [String: SharedAsset] = [:]
        var writes: [SharedAssetKind] = []
        var failDeck = true
        let writer = try SharedAssetStore(writeAsset: { asset in
            if failDeck, asset.kind == .deck { throw StorageFailure.unavailable }
            XCTAssertNil(disk.updateValue(asset, forKey: asset.id))
            writes.append(asset.kind)
        })
        XCTAssertThrowsError(try writer.writeSnapshot(fixture()))
        XCTAssertEqual(writes, [.publicFace])
        failDeck = false
        let successful = try writer.writeSnapshot(fixture())
        XCTAssertEqual(successful.assets.map(\.kind), [.deck])
        XCTAssertEqual(writes, [.publicFace, .deck])
        var reads: [String] = []
        let cold = try SharedAssetStore(readAsset: { id in
            reads.append(id)
            return disk[id]
        })
        XCTAssertEqual(try cold.readSnapshot(successful.snapshot), fixture())
        XCTAssertEqual(try cold.readSnapshot(successful.snapshot), fixture())
        XCTAssertEqual(reads.count, 2)
        XCTAssertEqual(reads.first, successful.assets[0].id)
    }

    func testUncertainInsertionRequiresAnIdenticalStoredBlock() throws {
        var disk: [String: SharedAsset] = [:]
        var readable = false
        let reader: SharedAssetStore.Reader = { id in
            guard readable else { throw StorageFailure.unavailable }
            return disk[id]
        }
        let writer: SharedAssetStore.Writer = { asset in
            guard disk[asset.id] == nil else { throw StorageFailure.insertion }
            disk[asset.id] = asset
            if !readable { throw StorageFailure.insertion }
        }
        let first = try SharedAssetStore(readAsset: reader, writeAsset: writer)
        XCTAssertThrowsError(try first.writeSnapshot(fixture())) {
            XCTAssertEqual($0 as? StorageFailure, .insertion)
        }
        readable = true
        let recovered = try first.writeSnapshot(fixture())
        XCTAssertEqual(recovered.assets.map(\.kind), [.deck])
        let competing = try SharedAssetStore(readAsset: reader, writeAsset: writer)
        XCTAssertEqual(try competing.writeSnapshot(fixture()).assets, [])
        let stored = try XCTUnwrap(disk.values.first { $0.kind == .publicFace })
        disk[stored.id] = SharedAsset(id: stored.id, kind: .publicFace, value: changedFace)
        let damaged = try SharedAssetStore(readAsset: reader, writeAsset: writer)
        XCTAssertThrowsError(try damaged.writeSnapshot(fixture())) {
            XCTAssertTrue($0.localizedDescription.contains("content hash mismatch"))
        }
    }

    func testOversizedBlocksAreDeduplicatedButReloadedWhenRead() throws {
        var disk: [String: SharedAsset] = [:]
        var reads: [String] = []
        let store = try SharedAssetStore(readAsset: { id in
            reads.append(id)
            return disk[id]
        }, writeAsset: { asset in
            XCTAssertNil(disk.updateValue(asset, forKey: asset.id))
        })
        var fields = try XCTUnwrap(face.objectValue)
        fields["description"] = known(.array([.string(String(repeating: "x", count: 256 * 1024))]))
        let inspections = known(.array([.object(["content": inline(.object(fields))])]))
        let source = fixture(inspections: inspections)
        let packed = try store.writeSnapshot(source)
        let largeID = try XCTUnwrap(packed.snapshot["observation"]?["inspections"]?["value"]?[0]?["content"]?["id"]?.stringValue)
        XCTAssertTrue(try store.writeSnapshot(source).assets.isEmpty)
        XCTAssertTrue(reads.isEmpty)
        XCTAssertEqual(try store.readSnapshot(packed.snapshot), source)
        XCTAssertEqual(try store.readSnapshot(packed.snapshot), source)
        XCTAssertEqual(reads, [largeID, largeID])
    }

    func testBeforeObservationReferencesRequireMatchingProvenance() throws {
        let before = fixture()
        let receipt = JSONValue.object([
            "status": .string("interrupted"), "before": before["decision"]!, "observed": before["observation"]!,
        ])
        XCTAssertEqual(packCLIReceipt(receipt, before: before), receipt)
        let packed = packCLIReceipt(receipt, before: before, observationIsReused: true)
        XCTAssertEqual(packed["observed"]?["kind"], .string("before_observation"))
        XCTAssertEqual(try unpackCLIReceipt(packed, before: before), receipt)
        XCTAssertThrowsError(try unpackCLIReceipt(packed, before: fixture(2)))
        XCTAssertThrowsError(try unpackCLIReceipt(packed, before: fixture(runID: "other")))
        var wrongStatus = try XCTUnwrap(packed.objectValue)
        wrongStatus["status"] = .string("advanced")
        XCTAssertThrowsError(try unpackCLIReceipt(.object(wrongStatus), before: before))
    }
}

private enum StorageFailure: Error {
    case unavailable
    case insertion
}

private func known(_ value: JSONValue) -> JSONValue {
    .object(["state": .string("known"), "value": value])
}

private func inline(_ value: JSONValue) -> JSONValue {
    .object(["kind": .string("inline"), "value": value])
}

private func reference(_ id: String) -> JSONValue {
    .object(["kind": .string("reference"), "id": .string(id)])
}

private let unknown = JSONValue.object(["state": .string("unknown")])
private let absent = JSONValue.object(["state": .string("not_provided")])
private let face = JSONValue.object([
    "title": known(.array([.object(["kind": .string("text"), "emphasis": .string("plain"), "text": .string("Ä")])])),
    "notes": absent, "description": unknown,
])
private let changedFace = JSONValue.object(["title": known(.array([])), "notes": absent, "description": unknown])

private func group(_ face: JSONValue) -> JSONValue {
    .object(["description": .object(["face": known(face)]), "views": absent, "count": .number(1)])
}

private func deck(_ faceWrapper: JSONValue = inline(face)) -> JSONValue {
    .object([
        "groups": .array([group(faceWrapper)]), "display_order": known(.array([.number(0)])),
        "sequence": .object(["state": .string("not_applicable")]),
    ])
}

private func fixture(
    _ revision: Int = 1, deck deckOverride: JSONValue? = nil,
    inspections: JSONValue = absent, runID: String = "assets"
) -> JSONValue {
    let key = JSONValue.string("card-\(revision)")
    let deckBlock = deckOverride ?? inline(deck())
    return .object([
        "schema": .string("scene-action-v2"),
        "decision": .object(["run_id": .string(runID), "revision": .number(Double(revision))]),
        "catalog_id": .string("fixture-catalog"), "publication_id": .string("fixture-publication"),
        "observation": .object([
            "player": .object(["deck": known(deckBlock)]),
            "scene": .object(["type": .string("card_select"), "candidates": .array([.object([
                "kind": .string("reference"), "key": key,
            ])])]),
            "card_refs": .array([.object([
                "key": key, "zone": .string("deck"), "group": .number(0),
                "display_position": known(.number(0)), "sequence_position": unknown,
            ])]),
            "inspections": inspections,
        ]),
        "actions": .object(["kind": .string("active"), "rules": .array([.object([
            "kind": .string("finite"),
            "legal": .array([.object([
                "operation": .string("choose"), "control": .string("submit"), "selected": .array([key]),
            ])]),
        ])])]),
    ])
}
