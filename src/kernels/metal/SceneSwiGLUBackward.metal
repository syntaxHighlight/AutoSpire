#pragma clang fp contract(off)
uint tid = thread_position_in_grid.x;
uint gate_idx = scene_gate_index<Width>(tid);
uint up_idx = gate_idx + Width;
Elem gate = projected[gate_idx];
Elem up = projected[up_idx];
Elem p = scene_sigmoid(gate);
// Preserve the BF16 rounding of each primitive in MLX's gradient.
Elem d_silu = Elem(dy[tid] * up);
Elem d_sigmoid = Elem(d_silu * gate);
Elem p_prime = Elem(p * Elem(Elem(1) - p));
Elem direct = Elem(d_silu * p);
out[gate_idx] = Elem(direct + Elem(d_sigmoid * p_prime));
out[up_idx] = Elem(dy[tid] * Elem(gate * p));
