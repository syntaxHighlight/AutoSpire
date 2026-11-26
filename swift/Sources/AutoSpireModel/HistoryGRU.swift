import MLX
import MLXNN

/// The recurrent replacement for the causal history stack. The pooling and scene readout live outside it.
final class HistoryGRU: Module {
    private let width: Int
    private let layers: [GRU]

    var layerCount: Int { layers.count }

    init(width: Int, layers: Int) {
        self.width = width
        self.layers = (0 ..< layers).map { _ in GRU(inputSize: width, hiddenSize: width, bias: true) }
        super.init()
    }

    /// The input and output are [episodes, steps, width]. Each incoming and outgoing state is [episodes, width].
    func callAsFunction(_ inputs: MLXArray, initialStates: [MLXArray]? = nil) -> (outputs: MLXArray, states: [MLXArray]) {
        let episodes = inputs.dim(0)
        let steps = inputs.dim(1)
        let dtype = inputs.dtype
        var sequence = inputs
        var states: [MLXArray] = []
        for (index, layer) in layers.enumerated() {
            let inputWeight = layer.wx.asType(dtype).T
            let recurrentWeight = layer.wh.asType(dtype).T
            let projected = addMM(layer.b!.asType(dtype), sequence.reshaped(episodes * steps, width), inputWeight)
                .reshaped(episodes, steps, 3 * width).asType(.float32)
            let candidateBias = layer.bhn!
            var state = initialStates?[index] ?? MLXArray.zeros([episodes, width], dtype: .float32)
            var prefix: [MLXArray] = []
            prefix.reserveCapacity(steps)
            for position in 0 ..< steps {
                let input = projected[0..., position, 0...]
                let recurrent = matmul(state.asType(dtype), recurrentWeight).asType(.float32)
                let gates = sigmoid(input[0..., 0 ..< 2 * width] + recurrent[0..., 0 ..< 2 * width])
                let reset = gates[0..., 0 ..< width]
                let update = gates[0..., width ..< 2 * width]
                let candidate = tanh(input[0..., (2 * width)...] + reset * (recurrent[0..., (2 * width)...] + candidateBias))
                // Keep the cell state and pointwise gates at FP32. The projection uses the model's compute dtype.
                state = (1 - update) * candidate + update * state
                prefix.append(state)
            }
            sequence = stacked(prefix, axis: 1).asType(dtype)
            states.append(state)
        }
        return (sequence, states)
    }
}
