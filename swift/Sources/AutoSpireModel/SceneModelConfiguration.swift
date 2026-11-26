import Foundation
import MLX

public enum SceneModelConfigurationError: Error, Equatable, LocalizedError {
    case invalid(String)

    public var errorDescription: String? {
        switch self {
        case .invalid(let reason): "Invalid scene model configuration: \(reason)"
        }
    }
}

public enum HistoryArchitecture: String, Codable, Sendable {
    case transformer
    case gru
}

public struct SceneModelConfiguration: Codable, Equatable, Sendable {
    public let width: Int
    public let heads: Int
    public let historySlots: Int
    public let historyLayers: Int
    public let sceneLayers: Int
    public let decoderLayers: Int
    public let precision: PolicyPrecision
    public let historyArchitecture: HistoryArchitecture

    public init(
        width: Int, heads: Int, historySlots: Int, historyLayers: Int, sceneLayers: Int, decoderLayers: Int,
        precision: PolicyPrecision = .float32, historyArchitecture: HistoryArchitecture = .transformer
    ) throws {
        guard width > 0, heads > 0, width.isMultiple(of: heads) else {
            throw SceneModelConfigurationError.invalid("width and heads must be positive, and heads must divide width")
        }
        guard historySlots > 0, historyLayers > 0, sceneLayers > 0, decoderLayers > 0 else {
            throw SceneModelConfigurationError.invalid("history slots and layer counts must be positive")
        }
        guard width <= Int(Int32.max) / max(6, historySlots) else {
            throw SceneModelConfigurationError.invalid("a projected model dimension exceeds MLX's shape limit")
        }
        if precision == .bfloat16 {
            let headWidth = width / heads
            guard (8...64).contains(headWidth), headWidth.isMultiple(of: 8) else {
                throw SceneModelConfigurationError.invalid("BF16 packed attention requires a head width in 8, 16, …, 64")
            }
        }
        self.width = width
        self.heads = heads
        self.historySlots = historySlots
        self.historyLayers = historyLayers
        self.sceneLayers = sceneLayers
        self.decoderLayers = decoderLayers
        self.precision = precision
        self.historyArchitecture = historyArchitecture
    }

    private enum CodingKeys: String, CodingKey {
        case width, heads, historySlots, historyLayers, sceneLayers, decoderLayers, precision, historyArchitecture
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            width: values.decode(Int.self, forKey: .width), heads: values.decode(Int.self, forKey: .heads),
            historySlots: values.decode(Int.self, forKey: .historySlots),
            historyLayers: values.decode(Int.self, forKey: .historyLayers),
            sceneLayers: values.decode(Int.self, forKey: .sceneLayers),
            decoderLayers: values.decode(Int.self, forKey: .decoderLayers),
            precision: values.decode(PolicyPrecision.self, forKey: .precision),
            historyArchitecture: values.decodeIfPresent(HistoryArchitecture.self, forKey: .historyArchitecture) ?? .transformer)
    }

    public func encode(to encoder: any Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(width, forKey: .width)
        try values.encode(heads, forKey: .heads)
        try values.encode(historySlots, forKey: .historySlots)
        try values.encode(historyLayers, forKey: .historyLayers)
        try values.encode(sceneLayers, forKey: .sceneLayers)
        try values.encode(decoderLayers, forKey: .decoderLayers)
        try values.encode(precision, forKey: .precision)
        if historyArchitecture != .transformer {
            try values.encode(historyArchitecture, forKey: .historyArchitecture)
        }
    }

    public func makePolicy(vocabulary: EntityVocabulary, seed: UInt64? = nil) throws -> ScenePolicy {
        if let seed {
            return try withRandomState(MLXRandom.RandomState(seed: seed)) {
                try ScenePolicy(vocabulary: vocabulary, configuration: self)
            }
        }
        return try ScenePolicy(vocabulary: vocabulary, configuration: self)
    }
}
