import MLX
import MLXNN

public enum PolicyPrecision: String, Codable, Sendable {
    case float32
    case bfloat16

    var dtype: DType {
        switch self {
        case .float32: .float32
        case .bfloat16: .bfloat16
        }
    }
}

/// These casts remain in the gradient graph. The stored parameters stay Float32.
func policyLinear(_ layer: Linear, _ input: MLXArray) -> MLXArray {
    if input.dtype == layer.weight.dtype { return layer(input) }
    let weight = layer.weight.asType(input.dtype).T
    if let bias = layer.bias {
        return addMM(bias.asType(input.dtype), input, weight)
    }
    return matmul(input, weight)
}

func policyNorm(_ layer: LayerNorm, _ input: MLXArray) -> MLXArray {
    layer(input.asType(.float32)).asType(input.dtype)
}
