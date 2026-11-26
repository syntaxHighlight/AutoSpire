import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum GRPOOptimizerConfigurationError: Error, Equatable, LocalizedError {
    case invalid(String)

    public var errorDescription: String? {
        switch self {
        case .invalid(let reason): "Invalid GRPO optimizer configuration: \(reason)"
        }
    }
}

/// Hyperparameters for the Adam control and a Muon optimizer with an AdamW companion.
public struct GRPOOptimizerConfiguration: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable {
        case adam
        case muon
    }

    struct AdamParameters: Codable, Equatable, Sendable {
        let learningRate: Float
        let beta1: Float
        let beta2: Float
        let epsilon: Float
        let biasCorrection: Bool

        func validate() throws {
            guard learningRate.isFinite, learningRate > 0, epsilon.isFinite, epsilon > 0,
                  (0..<1).contains(beta1), (0..<1).contains(beta2) else {
                throw GRPOOptimizerConfigurationError.invalid("expected positive learning rate and epsilon, and betas in [0, 1)")
            }
        }
    }

    private struct MuonParameters: Equatable, Sendable {
        let learningRate: Float
        let weightDecay: Float
        let adamWWeightDecay: Float
        let momentum: Float
        let nesterov: Bool
        let nsSteps: Int

        func validate() throws {
            guard learningRate.isFinite, learningRate > 0, weightDecay.isFinite, weightDecay >= 0,
                  adamWWeightDecay.isFinite, adamWWeightDecay >= 0,
                  (0..<1).contains(momentum), nsSteps > 0 else {
                throw GRPOOptimizerConfigurationError.invalid(
                    "expected positive Muon learning rate and Newton–Schulz steps, nonnegative decay, and momentum in [0, 1)")
            }
        }
    }

    let adamParameters: AdamParameters
    private let muonParameters: MuonParameters?

    public var kind: Kind { muonParameters == nil ? .adam : .muon }
    public var learningRate: Float { muonParameters?.learningRate ?? adamParameters.learningRate }
    public var adamWLearningRate: Float? { muonParameters == nil ? nil : adamParameters.learningRate }
    public var adamWWeightDecay: Float? { muonParameters?.adamWWeightDecay }
    public var muonWeightDecay: Float? { muonParameters?.weightDecay }

    init(adamParameters: AdamParameters) {
        self.init(adamParameters: adamParameters, muonParameters: nil)
    }

    private init(adamParameters: AdamParameters, muonParameters: MuonParameters?) {
        self.adamParameters = adamParameters
        self.muonParameters = muonParameters
    }

    public static func adam(
        learningRate: Float, betas: (Float, Float) = (0.9, 0.999),
        epsilon: Float = 1e-8, biasCorrection: Bool = false
    ) -> Self {
        Self(adamParameters: AdamParameters(learningRate: learningRate, beta1: betas.0, beta2: betas.1,
                                            epsilon: epsilon, biasCorrection: biasCorrection))
    }

    public static func muon(
        learningRate: Float, adamWLearningRate: Float, weightDecay: Float = 0.01,
        muonWeightDecay: Float = 0,
        momentum: Float = 0.95, nesterov: Bool = true, nsSteps: Int = 5,
        adamWBetas: (Float, Float) = (0.9, 0.999), adamWEpsilon: Float = 1e-8,
        adamWBiasCorrection: Bool = false
    ) -> Self {
        Self(adamParameters: AdamParameters(learningRate: adamWLearningRate, beta1: adamWBetas.0,
                                            beta2: adamWBetas.1, epsilon: adamWEpsilon,
                                            biasCorrection: adamWBiasCorrection),
             muonParameters: MuonParameters(learningRate: learningRate, weightDecay: muonWeightDecay,
                                            adamWWeightDecay: weightDecay,
                                            momentum: momentum, nesterov: nesterov, nsSteps: nsSteps))
    }

    public func validate() throws {
        try adamParameters.validate()
        try muonParameters?.validate()
    }

    public func makeOptimizer(for model: ScenePolicy) throws -> GRPOOptimizer {
        try validate()
        let adam = adamParameters
        let betas = (adam.beta1, adam.beta2)
        guard let muon = muonParameters else {
            return GRPOOptimizer(configuration: self, muonParameterNames: [], implementation: Adam(
                learningRate: adam.learningRate, betas: betas, eps: adam.epsilon, biasCorrection: adam.biasCorrection))
        }
        let names = GRPOOptimizer.hiddenMatrixNames(for: model)
        let implementation = MultiOptimizer(optimizers: [
            Muon(learningRate: muon.learningRate, momentum: muon.momentum, weightDecay: muon.weightDecay,
                 nesterov: muon.nesterov, nsSteps: muon.nsSteps),
            AdamW(learningRate: adam.learningRate, betas: betas, eps: adam.epsilon,
                  weightDecay: muon.adamWWeightDecay, biasCorrection: adam.biasCorrection),
        ], filters: [{ name, _ in names.contains(name) }])
        return GRPOOptimizer(configuration: self, muonParameterNames: names, implementation: implementation)
    }

    private enum CodingKeys: String, CodingKey {
        case kind, learningRate, adamWLearningRate, weightDecay, muonWeightDecay, momentum, nesterov, nsSteps
        case beta1, beta2, epsilon, biasCorrection
    }

    public init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try values.decode(Kind.self, forKey: .kind)
        let learningRate = try values.decode(Float.self, forKey: .learningRate)
        let betas = (
            try values.decodeIfPresent(Float.self, forKey: .beta1) ?? 0.9,
            try values.decodeIfPresent(Float.self, forKey: .beta2) ?? 0.999)
        let epsilon = try values.decodeIfPresent(Float.self, forKey: .epsilon) ?? 1e-8
        let biasCorrection = try values.decodeIfPresent(Bool.self, forKey: .biasCorrection) ?? false
        switch kind {
        case .adam:
            guard [CodingKeys.adamWLearningRate, .weightDecay, .muonWeightDecay, .momentum, .nesterov, .nsSteps]
                .allSatisfy({ !values.contains($0) }) else {
                throw GRPOOptimizerConfigurationError.invalid("Adam does not take Muon or AdamW options")
            }
            self = .adam(learningRate: learningRate, betas: betas, epsilon: epsilon, biasCorrection: biasCorrection)
        case .muon:
            self = try .muon(
                learningRate: learningRate, adamWLearningRate: values.decode(Float.self, forKey: .adamWLearningRate),
                weightDecay: values.decodeIfPresent(Float.self, forKey: .weightDecay) ?? 0.01,
                muonWeightDecay: values.decodeIfPresent(Float.self, forKey: .muonWeightDecay) ?? 0,
                momentum: values.decodeIfPresent(Float.self, forKey: .momentum) ?? 0.95,
                nesterov: values.decodeIfPresent(Bool.self, forKey: .nesterov) ?? true,
                nsSteps: values.decodeIfPresent(Int.self, forKey: .nsSteps) ?? 5, adamWBetas: betas,
                adamWEpsilon: epsilon, adamWBiasCorrection: biasCorrection)
        }
        try validate()
    }

    public func encode(to encoder: any Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(kind, forKey: .kind)
        try values.encode(learningRate, forKey: .learningRate)
        try values.encode(adamParameters.beta1, forKey: .beta1)
        try values.encode(adamParameters.beta2, forKey: .beta2)
        try values.encode(adamParameters.epsilon, forKey: .epsilon)
        try values.encode(adamParameters.biasCorrection, forKey: .biasCorrection)
        if let muonParameters {
            try values.encode(adamParameters.learningRate, forKey: .adamWLearningRate)
            try values.encode(muonParameters.adamWWeightDecay, forKey: .weightDecay)
            try values.encode(muonParameters.weightDecay, forKey: .muonWeightDecay)
            try values.encode(muonParameters.momentum, forKey: .momentum)
            try values.encode(muonParameters.nesterov, forKey: .nesterov)
            try values.encode(muonParameters.nsSteps, forKey: .nsSteps)
        }
    }
}

/// Keeps the algorithm and routing attached to MLX state for checkpoint publication.
public final class GRPOOptimizer: Optimizer {
    public let configuration: GRPOOptimizerConfiguration
    public let muonParameterNames: Set<String>
    private let implementation: any Optimizer

    fileprivate init(configuration: GRPOOptimizerConfiguration, muonParameterNames: Set<String>,
                     implementation: any Optimizer) {
        self.configuration = configuration
        self.muonParameterNames = muonParameterNames
        self.implementation = implementation
    }

    public func update(model: Module, gradients: ModuleParameters) {
        implementation.update(model: model, gradients: gradients)
    }

    public func innerState() -> [MLXArray] { implementation.innerState() }

    public func state() -> ModuleParameters { implementation.state() }

    public func update(parameters: ModuleParameters) {
        implementation.update(parameters: parameters)
    }

    static func hiddenMatrixNames(for model: ScenePolicy) -> Set<String> {
        var names = Set<String>()
        for (path, module) in model.namedModules() {
            if path.hasPrefix("history.gru.layers."), let gru = module as? GRU {
                // Wx and Wh contain the learned gates. The recurrent biases are AdamW parameters.
                if gru.wx.ndim == 2 { names.insert(path + ".Wx") }
                if gru.wh.ndim == 2 { names.insert(path + ".Wh") }
            } else if let linear = module as? Linear, linear.weight.ndim == 2,
                      path.hasPrefix("backbone.layers.blocks.")
                        || path.hasPrefix("actionDecoder.layers.blocks.")
                        || path.hasPrefix("history.temporal.blocks.")
                        || path.hasPrefix("history.poolingAttention.")
                        || path == "history.poolIn" || path == "history.poolOut" {
                names.insert(path + ".weight")
            }
        }
        return names
    }
}
