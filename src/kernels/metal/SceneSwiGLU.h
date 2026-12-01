template <typename Elem>
inline Elem scene_sigmoid(Elem gate) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(gate)));
    return gate < 0 ? y : 1 - y;
}

template <int Width>
inline uint scene_gate_index(uint tid) {
    return tid + (tid / Width) * Width;
}
