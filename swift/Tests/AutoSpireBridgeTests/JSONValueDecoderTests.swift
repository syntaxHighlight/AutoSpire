@testable import AutoSpireBridge
import AutoSpireCore
import Foundation
import Testing

struct JSONValueDecoderTests {
    @Test(arguments: [
        #"{"type":"step","items":[null,false,{},[],{"name":"IRONCLAD","x":-23}]}"#,
        #"{"values":[-0,-0.0,999999999999999,9007199254740993,5e-324,1.00000000000000011102230246251565404236316680908203126]}"#,
        #"{"message":"金色 \uD83D\uDE00 \"quote\" \\ \/ \b\f\n\r\t"}"#,
        #"{"é":"café","\u0061":1}"#,
        #"{"name":"first","name":"second"}"#,
        #"{"outer":[{"\u00e9":1,"e\u0301":2}]}"#,
        String(repeating: "[", count: 130) + "0" + String(repeating: "]", count: 130),
    ])
    func matchesDefaultJSONValueDecoding(_ text: String) throws {
        let data = Data((text + "\n").utf8)
        let expected = try JSONDecoder().decode(JSONValue.self, from: data)
        // JSONValue equality compares the IEEE bit patterns and the original UTF-8.
        #expect(try JSONValueDecoder().decode(data) == expected)
    }

    @Test func malformedScalarKeepsItsNestedCodingPath() {
        let data = Data(#"{"items":[1,"\ud800"]}"#.utf8)
        do {
            _ = try JSONValueDecoder().decode(data)
            Issue.record("Expected the unpaired surrogate to be rejected")
        } catch DecodingError.typeMismatch(let type, let context) {
            #expect(ObjectIdentifier(type) == ObjectIdentifier(Double.self))
            #expect(context.codingPath.map(\.stringValue).first == "items")
            #expect(context.codingPath.count == 2)
            #expect(context.codingPath.last?.intValue == 1)
        } catch {
            Issue.record("Unexpected decoding error: \(error)")
        }
    }

    @Test(arguments: [
        #"{"items":[0]} x"#,
        #"{"items":[01]}"#,
        #"{"items":[1e999]}"#,
    ])
    func rejectsMalformedOrNonfiniteInput(_ text: String) {
        #expect(throws: DecodingError.self) {
            try JSONValueDecoder().decode(Data(text.utf8))
        }
    }

    @Test func malformedUTF8IsRejected() {
        let data = Data([0x5b, 0x22, 0xc0, 0xaf, 0x22, 0x5d])
        #expect(throws: DecodingError.self) {
            try JSONValueDecoder().decode(data)
        }
    }
}
