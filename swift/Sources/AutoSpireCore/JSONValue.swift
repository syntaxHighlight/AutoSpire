/// A JSON tree using binary64 numbers and value semantics. Object names are
/// Swift dictionary keys, so they must be unique under Swift string equality.
public enum JSONValue: Codable, Hashable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { return value }
        return nil
    }

    public var arrayValue: [JSONValue]? {
        if case .array(let value) = self { return value }
        return nil
    }

    public var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    public var boolValue: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    public var numberValue: Double? {
        if case .number(let value) = self { return value }
        return nil
    }

    public var intValue: Int? {
        numberValue.flatMap { Int(exactly: $0) }
    }

    public subscript(_ key: String) -> JSONValue? {
        objectValue?[key]
    }

    public subscript(_ index: Int) -> JSONValue? {
        guard let elements = arrayValue, elements.indices.contains(index) else { return nil }
        return elements[index]
    }

    public init(from decoder: any Decoder) throws {
        // Try scalars before constructing failed keyed and unkeyed container errors for every leaf.
        let scalar = try? decoder.singleValueContainer()
        if let scalar {
            if scalar.decodeNil() {
                self = .null
                return
            }
            if let flag = try? scalar.decode(Bool.self) {
                self = .bool(flag)
                return
            }
            if let string = try? scalar.decode(String.self) {
                self = .string(string)
                return
            }
            if let number = try? scalar.decode(Double.self), number.isFinite {
                self = .number(number)
                return
            }
        }

        if let fields = try? decoder.container(keyedBy: JSONKey.self) {
            let keys = fields.allKeys
            var values: [String: JSONValue] = [:]
            values.reserveCapacity(keys.count)
            for key in keys {
                guard values[key.stringValue] == nil else {
                    throw DecodingError.dataCorruptedError(
                        forKey: key, in: fields, debugDescription: "JSON object names must be unique"
                    )
                }
                values[key.stringValue] = try fields.decode(JSONValue.self, forKey: key)
            }
            self = .object(values)
            return
        }
        if var elements = try? decoder.unkeyedContainer() {
            var values: [JSONValue] = []
            if let count = elements.count { values.reserveCapacity(count) }
            while !elements.isAtEnd {
                values.append(try elements.decode(JSONValue.self))
            }
            self = .array(values)
            return
        }

        // At a malformed scalar, surface the decoder's original numeric error and coding path.
        let value = try scalar ?? decoder.singleValueContainer()
        let number = try value.decode(Double.self)
        guard number.isFinite else {
            throw DecodingError.dataCorruptedError(in: value, debugDescription: "Expected a finite JSON number")
        }
        self = .number(number)
    }

    public func encode(to encoder: any Encoder) throws {
        var value = encoder.singleValueContainer()
        switch self {
        case .null:
            try value.encodeNil()
        case .bool(let flag):
            try value.encode(flag)
        case .number(let number):
            guard number.isFinite else {
                throw EncodingError.invalidValue(
                    number, .init(codingPath: encoder.codingPath, debugDescription: "Expected a finite JSON number")
                )
            }
            try value.encode(number)
        case .string(let string):
            try value.encode(string)
        case .array(let elements):
            try value.encode(elements)
        case .object(let fields):
            try value.encode(fields)
        }
    }

    public static func == (lhs: JSONValue, rhs: JSONValue) -> Bool {
        switch (lhs, rhs) {
        case (.null, .null):
            return true
        case let (.bool(a), .bool(b)):
            return a == b
        case let (.number(a), .number(b)):
            return a.bitPattern == b.bitPattern || (a.isNaN && b.isNaN)
        case let (.string(a), .string(b)):
            return a.utf8.elementsEqual(b.utf8)
        case let (.array(a), .array(b)):
            return a == b
        case let (.object(a), .object(b)):
            return a.count == b.count && a.allSatisfy { name, element in
                guard let index = b.index(forKey: name), name.utf8.elementsEqual(b[index].key.utf8) else {
                    return false
                }
                return element == b[index].value
            }
        default:
            return false
        }
    }

    public func hash(into hasher: inout Hasher) {
        switch self {
        case .null:
            hasher.combine(0)
        case .bool(let flag):
            hasher.combine(1)
            hasher.combine(flag)
        case .number(let number):
            hasher.combine(2)
            hasher.combine(number.isNaN ? Double.nan.bitPattern : number.bitPattern)
        case .string(let string):
            hasher.combine(3)
            hasher.combine(string)
        case .array(let elements):
            hasher.combine(4)
            hasher.combine(elements)
        case .object(let fields):
            hasher.combine(5)
            hasher.combine(fields)
        }
    }
}

private struct JSONKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }

    init(stringValue: String) {
        self.stringValue = stringValue
    }

    init?(intValue: Int) {
        return nil
    }
}
