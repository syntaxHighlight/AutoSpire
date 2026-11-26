import AutoSpireCore
import Foundation
import SwiftProtobuf

enum EngineProtobuf {
    static let maximumPayloadByteCount = 64 * 1024 * 1024

    static func encodePayload(_ fields: [String: JSONValue]) throws -> Data {
        try structure(fields).serializedBytes()
    }

    static func decodePayload(_ payload: Data) throws -> JSONValue {
        do {
            return try EngineStructDecoder.decode(payload)
        } catch is EngineStructDecoder.Declined {
            return try decodePayloadUsingSwiftProtobuf(payload)
        }
    }

    static func decodePayloadUsingSwiftProtobuf(_ payload: Data) throws -> JSONValue {
        let message = try Google_Protobuf_Struct(serializedBytes: payload)
        return .object(try message.fields.mapValues(jsonValue))
    }

    static func frame(_ payload: Data) throws -> Data {
        guard payload.count <= maximumPayloadByteCount else {
            throw EngineTransportError.invalidFrameLength
        }
        var length = payload.count
        var frame = Data(capacity: framedByteCount(payloadByteCount: length))
        while length >= 0x80 {
            frame.append(UInt8(truncatingIfNeeded: length) | 0x80)
            length >>= 7
        }
        frame.append(UInt8(length))
        frame.append(payload)
        return frame
    }

    static func framedByteCount(payloadByteCount: Int) -> Int {
        let lengthBits = Int.bitWidth - payloadByteCount.leadingZeroBitCount
        return payloadByteCount + max(1, (lengthBits + 6) / 7)
    }

    struct LengthDecoder {
        private var value = 0
        private var shift = 0

        mutating func append(_ byte: UInt8) throws -> Int? {
            value |= Int(byte & 0x7f) << shift
            guard value <= maximumPayloadByteCount else { throw EngineTransportError.invalidFrameLength }
            if byte < 0x80 { return value }
            guard shift < 28 else { throw EngineTransportError.invalidFrameLength }
            shift += 7
            return nil
        }
    }

    private static func structure(_ fields: [String: JSONValue]) throws -> Google_Protobuf_Struct {
        var message = Google_Protobuf_Struct()
        message.fields = try fields.mapValues(value)
        return message
    }

    private static func value(_ json: JSONValue) throws -> Google_Protobuf_Value {
        var message = Google_Protobuf_Value()
        switch json {
        case .null:
            message.nullValue = .nullValue
        case .bool(let flag):
            message.boolValue = flag
        case .number(let number):
            guard number.isFinite else { throw EngineTransportError.invalidCommand }
            message.numberValue = number
        case .string(let string):
            message.stringValue = string
        case .array(let elements):
            var list = Google_Protobuf_ListValue()
            list.values = try elements.map(value)
            message.listValue = list
        case .object(let fields):
            message.structValue = try structure(fields)
        }
        return message
    }

    private static func jsonValue(_ message: Google_Protobuf_Value) throws -> JSONValue {
        switch message.kind {
        case .nullValue(.nullValue):
            return .null
        case .boolValue(let flag):
            return .bool(flag)
        case .numberValue(let number) where number.isFinite:
            return .number(number)
        case .stringValue(let string):
            return .string(string)
        case .listValue(let list):
            return .array(try list.values.map(jsonValue))
        case .structValue(let structure):
            return .object(try structure.fields.mapValues(jsonValue))
        case .none, .nullValue, .numberValue:
            throw EngineTransportError.invalidReply
        }
    }
}
