import AutoSpireCore
import Foundation

/// Decodes online replies and archive rows with the default JSONValue decoding semantics.
struct JSONValueDecoder {
    private let foundation = JSONDecoder()

    func decode(_ data: Data) throws -> JSONValue {
        do {
            return try data.withUnsafeBytes { bytes in
                var parser = Parser(bytes: bytes.bindMemory(to: UInt8.self), decoder: foundation)
                let value = try parser.value(depth: 0)
                parser.skipWhitespace()
                guard parser.offset == bytes.count else { throw Declined() }
                return value
            }
        } catch is Declined {
            // Preserve Foundation's accepted input and the coding path of any failure.
            return try foundation.decode(JSONValue.self, from: data)
        }
    }

    private struct Declined: Error {}

    private struct Parser {
        let bytes: UnsafeBufferPointer<UInt8>
        let decoder: JSONDecoder
        var offset = 0

        var next: UInt8 {
            offset < bytes.count ? bytes[offset] : 0
        }

        mutating func skipWhitespace() {
            while offset < bytes.count {
                switch bytes[offset] {
                case 0x20, 0x0a, 0x0d, 0x09: offset += 1
                default: return
                }
            }
        }

        mutating func consume(_ expected: UInt8) -> Bool {
            guard next == expected else { return false }
            offset += 1
            return true
        }

        mutating func value(depth: Int) throws -> JSONValue {
            skipWhitespace()
            // Bound the direct parser's recursion. Foundation handles deeper input.
            guard depth <= 128 else { throw Declined() }
            switch next {
            case 0x7b: return try object(depth: depth)
            case 0x5b: return try array(depth: depth)
            case 0x22: return .string(try string(key: false))
            case 0x74:
                try keyword([0x74, 0x72, 0x75, 0x65])
                return .bool(true)
            case 0x66:
                try keyword([0x66, 0x61, 0x6c, 0x73, 0x65])
                return .bool(false)
            case 0x6e:
                try keyword([0x6e, 0x75, 0x6c, 0x6c])
                return .null
            case 0x2d, 0x30...0x39:
                return .number(try number())
            default: throw Declined()
            }
        }

        mutating func keyword(_ literal: [UInt8]) throws {
            guard literal.count <= bytes.count - offset else { throw Declined() }
            for index in literal.indices where bytes[offset + index] != literal[index] {
                throw Declined()
            }
            offset += literal.count
        }

        mutating func object(depth: Int) throws -> JSONValue {
            offset += 1
            skipWhitespace()
            var object: [String: JSONValue] = [:]
            if consume(0x7d) { return .object(object) }
            while next == 0x22 {
                let key = try string(key: true)
                skipWhitespace()
                guard consume(0x3a) else { throw Declined() }
                guard object.index(forKey: key) == nil else { throw Declined() }
                object[key] = try value(depth: depth + 1)
                skipWhitespace()
                if consume(0x7d) { return .object(object) }
                guard consume(0x2c) else { throw Declined() }
                skipWhitespace()
            }
            throw Declined()
        }

        mutating func array(depth: Int) throws -> JSONValue {
            offset += 1
            skipWhitespace()
            var elements: [JSONValue] = []
            if consume(0x5d) { return .array(elements) }
            while true {
                elements.append(try value(depth: depth + 1))
                skipWhitespace()
                if consume(0x5d) { return .array(elements) }
                guard consume(0x2c) else { throw Declined() }
            }
        }

        mutating func string(key: Bool) throws -> String {
            let start = offset
            offset += 1
            var special = false
            while offset < bytes.count {
                let byte = bytes[offset]
                guard byte >= 0x20 else { throw Declined() }
                let position = offset
                offset += 1
                if byte == 0x22 {
                    if !special {
                        return String(decoding: bytes[(start + 1)..<position], as: UTF8.self)
                    }
                    return try scalar(String.self, from: start)
                }
                if byte >= 0x80 || byte == 0x5c {
                    guard !key else { throw Declined() }
                    special = true
                    if byte == 0x5c {
                        guard offset < bytes.count else { throw Declined() }
                        offset += 1
                    }
                }
            }
            throw Declined()
        }

        mutating func number() throws -> Double {
            let start = offset
            let negative = consume(0x2d)
            let digitStart = offset
            let initialZero = consume(0x30)
            if !initialZero {
                while (0x30...0x39).contains(next) { offset += 1 }
                guard offset > digitStart else { throw Declined() }
            }
            let digits = digitStart..<offset
            var hasFractionOrExponent = false
            if consume(0x2e) {
                hasFractionOrExponent = true
                try digitsRequired()
            }
            if consume(0x65) || consume(0x45) {
                hasFractionOrExponent = true
                if !consume(0x2d) { _ = consume(0x2b) }
                try digitsRequired()
            }
            // Any integer with at most 15 decimal digits is exactly representable in binary64.
            if !hasFractionOrExponent && digits.count <= 15 {
                var integer: UInt64 = 0
                for index in digits {
                    integer = integer * 10 + UInt64(bytes[index] - 0x30)
                }
                let number = Double(integer)
                return negative ? -number : number
            }
            let number = try scalar(Double.self, from: start)
            guard number.isFinite else { throw Declined() }
            return number
        }

        mutating func digitsRequired() throws {
            let start = offset
            while (0x30...0x39).contains(next) { offset += 1 }
            guard offset != start else { throw Declined() }
        }

        func scalar<T: Decodable>(_ type: T.Type, from start: Int) throws -> T {
            // Scalar validation uses the same UTF-8 and IEEE conversion as the current reply decoder.
            // A scalar failure declines the frame so the normal decoder can recreate its coding path.
            let token = Data(bytes: bytes.baseAddress!.advanced(by: start), count: offset - start)
            do {
                return try decoder.decode(type, from: token)
            } catch {
                throw Declined()
            }
        }
    }
}
