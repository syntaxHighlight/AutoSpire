@testable import AutoSpireBridge
import AutoSpireCore
import Foundation
import Testing

struct TransportBufferTests {
    private let probe: JSONValue = .object(["cmd": .string("probe")])

    @Test func aReturnedRawReplySurvivesLaterReads() async throws {
        let firstFields: [String: JSONValue] = [
            "type": .string("reply"), "payload": .string(String(repeating: "a", count: 150000)),
        ]
        let firstPayload = try EngineProtobuf.encodePayload(firstFields)
        let firstFrame = try EngineProtobuf.frame(firstPayload)
        let transport = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand())
            \(emitBytes(firstFrame.prefix(1)))
            /bin/sleep 0.05
            \(emitBytes(firstFrame.dropFirst()))
            \(readCommand())
            \(emitFrame("reply", fields: ["payload": .string("second")]))
            \(readCommand("quit"))
            \(emitFrame("quit_result"))
            """)
        let first = try await transport.sendRaw(probe)
        let second = try await transport.send(probe)
        #expect(await transport.close()["code"] == .number(0))

        #expect(first == firstPayload)
        #expect(try EngineTransport.decodeReply(first) == .object(firstFields))
        #expect(EngineTransport.framedByteCount(payloadByteCount: first.count) == firstFrame.count)
        #expect(second["payload"] == .string("second"))
    }

    @Test func anExtraFrameInTheReplyIsRejected() async throws {
        let reply = try EngineProtobuf.frame(EngineProtobuf.encodePayload(["type": .string("reply")]))
        let extra = try EngineProtobuf.frame(EngineProtobuf.encodePayload(["type": .string("unexpected")]))
        let transport = try shellTransport("""
            \(emitFrame("ready"))
            \(readCommand())
            \(emitBytes(reply + extra))
            """)
        await #expect(throws: EngineTransportError.unsolicitedReply) { try await transport.sendRaw(probe) }
        await #expect(throws: EngineTransportError.closed) { try await transport.sendRaw(probe) }
        await transport.close()
    }

    @Test(arguments: [
        Data([0x81, 0x80, 0x80, 0x20]), // 64 MiB + 1
        Data([0x80, 0x80, 0x80, 0x80, 0x10]), // uint32 overflow
        Data([0x80, 0x80, 0x80, 0x80, 0x80]), // unterminated varint32
    ]) func rejectsInvalidFrameLengths(_ prefix: Data) async throws {
        let transport = try shellTransport("""
            \(emitBytes(prefix))
            """)
        await #expect(throws: EngineTransportError.invalidFrameLength) { try await transport.ready() }
        await #expect(throws: EngineTransportError.closed) { try await transport.ready() }
        await transport.close()
    }

    @Test func rejectsAnIncompleteFrameLength() async throws {
        let transport = try shellTransport(emitBytes(Data([0x80])))
        await #expect(throws: EngineTransportError.incompleteReply) { try await transport.ready() }
        await transport.close()
    }

    @Test func rejectsInvalidProtobufAndMissingReplyType() throws {
        let missingType = try EngineProtobuf.encodePayload(["other": .number(1)])
        let corrupt = Data([0x0a, 0x04, 0x32])
        #expect(throws: EngineTransportError.invalidReply) { try EngineTransport.decodeReply(missingType) }
        #expect(throws: EngineTransportError.invalidReply) { try EngineTransport.decodeReply(corrupt) }
        #expect(throws: EngineTransportError.invalidReply) { try EngineTransport.decodeReply(Data()) }
    }

    @Test func preservesJSONValuePresenceAndBinary64Bits() throws {
        let scalars: [JSONValue] = [
            .null, .bool(false), .bool(true), .number(0), .number(-0.0),
            .number(.leastNonzeroMagnitude), .number(.greatestFiniteMagnitude),
            .number(9_007_199_254_740_991), .string(""), .string("\u{feff}e\u{301}\n\u{0}"),
        ]
        let fields: [String: JSONValue] = [
            "type": .string("reply"), "scalars": .array(scalars),
            "empty_list": .array([]), "empty_object": .object([:]),
        ]
        let payload = try EngineProtobuf.encodePayload(fields)
        let decoded = try EngineStructDecoder.decode(payload)
        #expect(decoded == .object(fields))
        #expect(decoded["scalars"]?[4]?.numberValue?.bitPattern == (-0.0 as Double).bitPattern)
        #expect(decoded == (try EngineProtobuf.decodePayloadUsingSwiftProtobuf(payload)))
        #expect(throws: EngineTransportError.invalidCommand) {
            try EngineProtobuf.encodePayload(["invalid": .number(.infinity)])
        }
    }

    @Test func matchesTheStandardProtobufStructWireFormat() throws {
        // Struct.fields["type"].string_value = "ready".
        let framed = Data([0x11, 0x0a, 0x0f, 0x0a, 0x04, 0x74, 0x79, 0x70, 0x65,
            0x12, 0x07, 0x1a, 0x05, 0x72, 0x65, 0x61, 0x64, 0x79])
        let fields: [String: JSONValue] = ["type": .string("ready")]
        #expect(try EngineTransport.decodeReply(framed.dropFirst()) == .object(fields))
        #expect(try EngineProtobuf.frame(EngineProtobuf.encodePayload(fields)) == framed)
    }

    @Test func wireVariationsUseSwiftProtobufSemantics() throws {
        let xFalse = Data([0x0a, 0x07, 0x0a, 0x01, 0x78, 0x12, 0x02, 0x20, 0x00])
        let xTrue = Data([0x0a, 0x07, 0x0a, 0x01, 0x78, 0x12, 0x02, 0x20, 0x01])
        let reordered = Data([0x0a, 0x07, 0x12, 0x02, 0x20, 0x01, 0x0a, 0x01, 0x78])
        let missingKey = Data([0x0a, 0x05, 0x12, 0x03, 0x1a, 0x01, 0x61])
        let repeatedKey = Data([0x0a, 0x0a, 0x0a, 0x01, 0x78, 0x0a, 0x01, 0x79, 0x12, 0x02, 0x20, 0x00])
        let conflictingOneof = Data([0x0a, 0x09, 0x0a, 0x01, 0x78, 0x12, 0x04, 0x08, 0x00, 0x20, 0x00])
        let nonminimalLength = Data([0x0a, 0x87, 0x00]) + xTrue.dropFirst(2)
        let unknownField = xTrue + Data([0xf8, 0x01, 0x01])
        let composed = try EngineProtobuf.encodePayload(["é": .bool(false)])
        let decomposed = try EngineProtobuf.encodePayload(["e\u{301}": .bool(true)])

        let alternatives: [(Data, JSONValue)] = [
            (reordered, .object(["x": .bool(true)])),
            (missingKey, .object(["": .string("a")])),
            (repeatedKey, .object(["y": .bool(false)])),
            (conflictingOneof, .object(["x": .bool(false)])),
            (nonminimalLength, .object(["x": .bool(true)])),
            (unknownField, .object(["x": .bool(true)])),
            (xFalse + xTrue, .object(["x": .bool(true)])),
        ]
        for (payload, expected) in alternatives {
            #expect(throws: EngineStructDecoder.Declined.self) { try EngineStructDecoder.decode(payload) }
            #expect(try EngineProtobuf.decodePayload(payload) == expected)
        }

        let equivalentKeys = composed + decomposed
        #expect(throws: EngineStructDecoder.Declined.self) { try EngineStructDecoder.decode(equivalentKeys) }
        let decoded = try EngineProtobuf.decodePayload(equivalentKeys)
        #expect(decoded == (try EngineProtobuf.decodePayloadUsingSwiftProtobuf(equivalentKeys)))
        #expect(decoded.objectValue?.count == 1)
        #expect(decoded["é"] == .bool(true))
    }

    @Test func malformedValuesRemainInvalidThroughFallback() throws {
        let ready = try EngineProtobuf.encodePayload(["type": .string("ready")])
        let missingValue = Data([0x0a, 0x03, 0x0a, 0x01, 0x78])
        let invalidKeyUTF8 = Data([0x0a, 0x07, 0x0a, 0x01, 0xff, 0x12, 0x02, 0x20, 0x00])
        let invalidValueUTF8 = Data([0x0a, 0x08, 0x0a, 0x01, 0x78, 0x12, 0x03, 0x1a, 0x01, 0xff])
        let invalidNull = Data([0x0a, 0x07, 0x0a, 0x01, 0x78, 0x12, 0x02, 0x08, 0x01])
        let infinite = Data([0x0a, 0x0e, 0x0a, 0x01, 0x78, 0x12, 0x09, 0x11,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x7f])
        for invalid in [missingValue, invalidKeyUTF8, invalidValueUTF8, invalidNull, infinite] {
            let payload = ready + invalid
            #expect(throws: EngineStructDecoder.Declined.self) { try EngineStructDecoder.decode(payload) }
            #expect(throws: EngineTransportError.invalidReply) { try EngineTransport.decodeReply(payload) }
        }
    }

    @Test func delegatesDeeperValidMessagesToSwiftProtobuf() throws {
        let nested = (0..<30).reduce(JSONValue.null) { child, _ in .array([child]) }
        let fields: [String: JSONValue] = ["type": .string("reply"), "nested": nested]
        let payload = try EngineProtobuf.encodePayload(fields)
        #expect(throws: EngineStructDecoder.Declined.self) { try EngineStructDecoder.decode(payload) }
        #expect(try EngineTransport.decodeReply(payload) == .object(fields))
    }
}
