import AutoSpireCore
import Foundation

/// Reads the native producer's usual google.protobuf.Struct encoding directly into JSONValue.
/// The caller delegates all other encodings to SwiftProtobuf.
enum EngineStructDecoder {
    struct Declined: Error {}

    static func decode(_ payload: Data) throws -> JSONValue {
        try payload.withUnsafeBytes { bytes in
            var parser = Parser(bytes: bytes)
            return try parser.object(end: bytes.count, depth: 0)
        }
    }

    private struct Parser {
        // A Struct level can add a map entry and a Value before the child message.
        // This bound stays within SwiftProtobuf's default 100-message limit.
        static let depthLimit = 24

        let bytes: UnsafeRawBufferPointer
        var offset = 0

        mutating func byte(end: Int) throws -> UInt8 {
            guard offset < end else { throw Declined() }
            defer { offset += 1 }
            return bytes[offset]
        }

        mutating func expect(_ tag: UInt8, end: Int) throws {
            guard try byte(end: end) == tag else { throw Declined() }
        }

        mutating func blockEnd(_ end: Int) throws -> Int {
            var part = try byte(end: end)
            var length = Int(part & 0x7f)
            var shift = 0
            while part >= 0x80 {
                shift += 7
                guard shift <= 21 else { throw Declined() }
                part = try byte(end: end)
                length |= Int(part & 0x7f) << shift
            }
            guard length <= end - offset, shift == 0 || part > 0 else { throw Declined() }
            return offset + length
        }

        mutating func string(end: Int) throws -> String {
            let stop = try blockEnd(end)
            let codeUnits = bytes[offset..<stop]
            offset = stop
            if #available(macOS 15, *) {
                guard let text = String(validating: codeUnits, as: UTF8.self) else { throw Declined() }
                return text
            }
            // Match SwiftProtobuf's UTF-8 validation while preserving a leading BOM.
            var input = codeUnits.makeIterator()
            var parser = UTF8.ForwardParser()
            while true {
                switch parser.parseScalar(from: &input) {
                case .valid: continue
                case .error: throw Declined()
                case .emptyInput: return String(decoding: codeUnits, as: UTF8.self)
                }
            }
        }

        mutating func object(end: Int, depth: Int) throws -> JSONValue {
            guard depth <= Self.depthLimit else { throw Declined() }
            var fields = [String: JSONValue]()
            while offset < end {
                try expect(0x0a, end: end)      // Struct.fields
                let pairEnd = try blockEnd(end)
                try expect(0x0a, end: pairEnd)  // map entry key
                let key = try string(end: pairEnd)
                try expect(0x12, end: pairEnd)  // map entry value
                let valueEnd = try blockEnd(pairEnd)
                guard valueEnd == pairEnd else { throw Declined() }
                let field = try value(end: valueEnd, depth: depth)
                guard fields.updateValue(field, forKey: key) == nil else { throw Declined() }
            }
            return .object(fields)
        }

        mutating func list(end: Int, depth: Int) throws -> JSONValue {
            guard depth <= Self.depthLimit else { throw Declined() }
            var elements = [JSONValue]()
            while offset < end {
                try expect(0x0a, end: end)  // ListValue.values
                let valueEnd = try blockEnd(end)
                elements.append(try value(end: valueEnd, depth: depth))
            }
            return .array(elements)
        }

        mutating func value(end: Int, depth: Int) throws -> JSONValue {
            let field: JSONValue
            switch try byte(end: end) {
            case 0x08:  // null_value
                try expect(0, end: end)
                field = .null
            case 0x11:  // number_value
                guard end - offset == 8 else { throw Declined() }
                let bits = bytes.loadUnaligned(fromByteOffset: offset, as: UInt64.self)
                let number = Double(bitPattern: UInt64(littleEndian: bits))
                guard number.isFinite else { throw Declined() }
                offset += 8
                field = .number(number)
            case 0x1a:  // string_value
                field = .string(try string(end: end))
            case 0x20:  // bool_value
                let bit = try byte(end: end)
                guard bit <= 1 else { throw Declined() }
                field = .bool(bit != 0)
            case 0x2a:  // struct_value
                let childEnd = try blockEnd(end)
                guard childEnd == end else { throw Declined() }
                return try object(end: childEnd, depth: depth + 1)
            case 0x32:  // list_value
                let childEnd = try blockEnd(end)
                guard childEnd == end else { throw Declined() }
                return try list(end: childEnd, depth: depth + 1)
            default:
                throw Declined()
            }
            guard offset == end else { throw Declined() }
            return field
        }
    }
}
