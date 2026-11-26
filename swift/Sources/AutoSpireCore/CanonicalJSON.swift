import CryptoKit
import Foundation

public enum CanonicalJSONError: Error, Equatable {
    case nonFiniteNumber
}

/// Serialize an IEEE 754 JSON value using JCS (RFC 8785).
public func canonicalJSON(_ value: JSONValue) throws -> String {
    var result = ""
    try appendCanonical(value, into: &result)
    return result
}

public func sha256Hex(_ data: Data) -> String {
    let alphabet = Array("0123456789abcdef".utf8)
    var bytes: [UInt8] = []
    bytes.reserveCapacity(64)
    for byte in SHA256.hash(data: data) {
        bytes.append(alphabet[Int(byte >> 4)])
        bytes.append(alphabet[Int(byte & 0x0f)])
    }
    return String(decoding: bytes, as: UTF8.self)
}

public func isContentID(_ text: String) -> Bool {
    text.utf8.count == 64 && text.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
}

public func contentID(kind: String, value: JSONValue) throws -> String {
    sha256Hex(Data(try canonicalJSON(.object(["kind": .string(kind), "value": value])).utf8))
}

private func appendCanonical(_ value: JSONValue, into output: inout String) throws {
    switch value {
    case .null:
        output += "null"
    case .bool(let flag):
        output += flag ? "true" : "false"
    case .number(let number):
        guard number.isFinite else { throw CanonicalJSONError.nonFiniteNumber }
        output += canonicalNumber(number)
    case .string(let text):
        appendJSONString(text, into: &output)
    case .array(let rows):
        output += "["
        for (index, row) in rows.enumerated() {
            if index > 0 { output += "," }
            try appendCanonical(row, into: &output)
        }
        output += "]"
    case .object(let fields):
        output += "{"
        let sorted = fields.sorted { $0.key.utf16.lexicographicallyPrecedes($1.key.utf16) }
        for (index, field) in sorted.enumerated() {
            if index > 0 { output += "," }
            appendJSONString(field.key, into: &output)
            output += ":"
            try appendCanonical(field.value, into: &output)
        }
        output += "}"
    }
}

private func appendJSONString(_ value: String, into output: inout String) {
    output += "\""
    if value.utf8.allSatisfy({ $0 >= 0x20 && $0 != 0x22 && $0 != 0x5c }) {
        output += value
        output += "\""
        return
    }
    for scalar in value.unicodeScalars {
        switch scalar.value {
        case 0x08: output += "\\b"
        case 0x09: output += "\\t"
        case 0x0a: output += "\\n"
        case 0x0c: output += "\\f"
        case 0x0d: output += "\\r"
        case 0x22: output += "\\\""
        case 0x5c: output += "\\\\"
        case 0...0x1f:
            output += "\\u00" + (scalar.value < 16 ? "0" : "") + String(scalar.value, radix: 16)
        default:
            output.unicodeScalars.append(scalar)
        }
    }
    output += "\""
}

private func canonicalNumber(_ value: Double) -> String {
    // Beyond this range, an exact integer can have a shorter round-tripping decimal spelling.
    if abs(value) <= 9_007_199_254_740_992, let integer = Int64(exactly: value) {
        return String(integer)
    }
    let sign = value < 0 ? "-" : ""
    let magnitude = abs(value)
    // Use Swift's shortest round-tripping significand and apply the
    // ECMAScript thresholds and exponent spelling to it.
    let components = String(magnitude).split(separator: "e", maxSplits: 1)
    let significand = components[0]
    let exponent = components.count == 2 ? Int(components[1])! : 0
    let integral = significand.prefix { $0 != "." }
    var decimalPosition = integral.count + exponent
    var digits = Array(significand.filter { $0 != "." })
    while digits.first == "0" {
        digits.removeFirst()
        decimalPosition -= 1
    }
    while digits.last == "0" { digits.removeLast() }

    if (1...21).contains(decimalPosition) {
        if decimalPosition >= digits.count {
            return sign + String(digits) + String(repeating: "0", count: decimalPosition - digits.count)
        }
        return sign + String(digits.prefix(decimalPosition)) + "." + String(digits.dropFirst(decimalPosition))
    }
    if (-5...0).contains(decimalPosition) {
        return sign + "0." + String(repeating: "0", count: -decimalPosition) + String(digits)
    }
    let scientificExponent = decimalPosition - 1
    let tail = digits.count > 1 ? "." + String(digits.dropFirst()) : ""
    return sign + String(digits[0]) + tail + "e" + (scientificExponent >= 0 ? "+" : "") + String(scientificExponent)
}
