uint tid = thread_position_in_grid.x;
uint gate_idx = scene_gate_index<Width>(tid);
Elem gate = projected[gate_idx];
Elem up = projected[gate_idx + Width];
Elem p = scene_sigmoid(gate);
Elem silu = Elem(gate * p);
out[tid] = Elem(silu * up);
