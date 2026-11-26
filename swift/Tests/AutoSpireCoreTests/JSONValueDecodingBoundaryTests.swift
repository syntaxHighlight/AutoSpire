import AutoSpireCore
import Foundation
import Testing

@Test func jsonNumberDecodingPreservesMidpointRoundingAndSubnormals() throws {
    let text = """
        [1.00000000000000011102230246251565404236316680908203125,
         1.00000000000000011102230246251565404236316680908203126,
         5e-324]
        """
    let decoded = try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    #expect(decoded == .array([.number(1), .number(1.0.nextUp), .number(.leastNonzeroMagnitude)]))
}

@Test func jsonMalformedScalarKeepsItsNestedCodingPath() {
    let text = #"{"items":[1,"\ud800"]}"#
    do {
        _ = try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
        Issue.record("Expected the unpaired surrogate to be rejected")
    } catch DecodingError.typeMismatch(let type, let context) {
        #expect(ObjectIdentifier(type) == ObjectIdentifier(Double.self))
        #expect(context.codingPath.count == 2)
        #expect(context.codingPath.first?.stringValue == "items")
        #expect(context.codingPath.last?.intValue == 1)
    } catch {
        Issue.record("Unexpected decoding error: \(error)")
    }
}
