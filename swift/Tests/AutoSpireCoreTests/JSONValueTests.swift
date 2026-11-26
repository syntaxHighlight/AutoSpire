import Foundation
import Testing
import AutoSpireCore

@Test func jsonScalarsAndNestedContainersRoundTripWithoutCoercion() throws {
    let text = #"{"items":[null,false,0,5.5,"0",{"x":true}],"known_empty":[],"key_by_name":{}}"#
    let decoded = try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))

    #expect(decoded["items"]?[0] == JSONValue.null)
    #expect(decoded["items"]?[1]?.boolValue == false)
    #expect(decoded["items"]?[2]?.intValue == 0)
    #expect(decoded["items"]?[3]?.intValue == nil)
    #expect(decoded["items"]?[4]?.stringValue == "0")
    #expect(decoded["items"]?[5]?["x"]?.boolValue == true)
    #expect(decoded["items"]?[-1] == nil)
    #expect(decoded["items"]?[6] == nil)
    #expect(decoded["items"]?["x"] == nil)
    #expect(decoded["missing"] == nil)
    #expect(decoded["known_empty"]?.arrayValue == [])
    #expect(decoded["key_by_name"]?.objectValue == [:])

    let encoded = try JSONEncoder().encode(decoded)
    #expect(try JSONDecoder().decode(JSONValue.self, from: encoded) == decoded)
}

@Test func jsonPreservesExactStringContentAndBinary64ZeroSigns() throws {
    let minusZero = try JSONDecoder().decode(JSONValue.self, from: Data("-0".utf8))
    #expect(minusZero == .number(-0.0))
    #expect(minusZero != .number(0.0))
    #expect(JSONValue.number(Double(Int.max)).intValue == nil)
    #expect(JSONValue.string("é") != .string("e\u{301}"))
    #expect(Set([JSONValue.string("é"), .string("e\u{301}")]).count == 2)
    #expect(Set([JSONValue.number(-0.0), .number(0.0)]).count == 2)
}

@Test func jsonRejectsNonFiniteNumbersAtTheEncodingBoundary() {
    let encoder = JSONEncoder()
    encoder.nonConformingFloatEncodingStrategy = .convertToString(
        positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN"
    )
    #expect(throws: EncodingError.self) {
        try encoder.encode(JSONValue.number(.infinity))
    }
}
