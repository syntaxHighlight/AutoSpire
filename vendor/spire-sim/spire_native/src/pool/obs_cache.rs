//! Byte-exact `SPOC1` per-run deduplicated flat binary observation cache encoder,
//! 100% compatible with `main/data/obs_cache.py:decode_run_cache` and `SharedBank.harvest_obs_cache`.

use crate::enc::fields::NUMBER_WIDTH;
use crate::enc::representation::RustObservation;
use crate::enc::vocab::EncAssets;
use crate::pool::zlib_ffi::zlib_compress;
use ahash::AHashMap;
use serde_json::{json, Value};

const CACHE_MAGIC: &[u8; 5] = b"SPOC1";

pub struct CachedStepInput {
    pub obs: RustObservation,
    pub legal_mask: Vec<bool>,
    pub label: i16,
    /// Per-slot log-probabilities (grouped via `group_logs` from rounded native_logs), if recorded.
    pub drawn: Option<Vec<f32>>,
}

pub struct CachedMacroInput {
    pub macro_idx: i32,
    pub phase: String,
    pub is_fight: bool,
    pub old_log_prob: f64,
    pub temperature: f64, // NaN when None
    pub priv_rows: Vec<[i32; 4]>,
    pub steps: Vec<CachedStepInput>,
}

fn push_aligned(chunks: &mut Vec<u8>, layout: &mut Vec<Value>, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
    let pad = (8 - (chunks.len() & 7)) & 7;
    for _ in 0..pad {
        chunks.push(0);
    }
    let offset = chunks.len();
    chunks.extend_from_slice(raw);
    layout.push(json!([name, dtype, shape, offset, raw.len()]));
}

fn i32_slice_bytes(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn i16_slice_bytes(v: &[i16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}
fn f32_slice_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn f64_slice_bytes(v: &[f64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}
fn bool_slice_bytes(v: &[u8]) -> &[u8] {
    v
}

/// Encode a completed run's policy macros directly into a zlib-1 compressed `SPOC1` blob.
pub fn encode_run_cache_spoc1(
    assets: &EncAssets,
    run_id: &str,
    character: &str,
    ascension: u8,
    source: &str,
    macros: &[CachedMacroInput],
) -> Vec<u8> {
    let single_stack = assets.single_stack;

    let mut row_index: AHashMap<[u8; 16], i32> = AHashMap::new();
    let mut row_offsets: Vec<i32> = vec![0];
    let mut row_ids: Vec<i32> = Vec::new();
    let mut row_kinds: Vec<i16> = Vec::new();
    let mut row_numbers: Vec<f32> = Vec::new();
    let mut row_digests: Vec<u8> = Vec::new();
    let mut row_route_slots: Vec<i16> = Vec::new();

    let mut intern_row = |erow: &crate::enc::fields::EncodedRow| -> i32 {
        if let Some(&slot) = row_index.get(&erow.digest) {
            return slot;
        }
        let slot = row_index.len() as i32;
        row_index.insert(erow.digest, slot);
        row_ids.extend_from_slice(&erow.ids);
        row_kinds.extend_from_slice(&erow.kinds);
        for arr in &erow.numbers {
            row_numbers.extend_from_slice(arr);
        }
        row_offsets.push(row_ids.len() as i32);
        row_digests.extend_from_slice(&erow.digest);
        row_route_slots.push(erow.route_slot as i16);
        slot
    };

    let mut prog_index: AHashMap<[u8; 16], i32> = AHashMap::new();
    let mut prog_node_offsets: Vec<i32> = vec![0];
    let mut prog_node_rows: Vec<i32> = Vec::new();
    let mut prog_edge_offsets: Vec<i32> = vec![0];
    let mut prog_edges: Vec<i32> = Vec::new();
    let mut prog_digests: Vec<u8> = Vec::new();

    let mut macro_indices: Vec<i32> = Vec::with_capacity(macros.len());
    let mut macro_step_offsets: Vec<i32> = Vec::with_capacity(macros.len() + 1);
    macro_step_offsets.push(0);
    let mut macro_phases: Vec<String> = Vec::with_capacity(macros.len());
    let mut macro_fight: Vec<u8> = Vec::with_capacity(macros.len());
    let mut macro_old_lp: Vec<f64> = Vec::with_capacity(macros.len());
    let mut macro_temp: Vec<f64> = Vec::with_capacity(macros.len());
    let mut priv_offsets: Vec<i32> = Vec::with_capacity(macros.len() + 1);
    priv_offsets.push(0);
    let mut priv_rows: Vec<i32> = Vec::new();

    let mut step_n_tokens: Vec<i16> = Vec::new();
    let mut step_cap_tokens: Vec<i16> = Vec::new();
    let mut step_in_combat: Vec<u8> = Vec::new();
    let mut step_labels: Vec<i16> = Vec::new();
    let mut step_token_offsets: Vec<i32> = vec![0];
    let mut token_row_ids: Vec<i32> = Vec::new();
    let mut token_prog_ids: Vec<i32> = Vec::new();
    let mut step_binding_offsets: Vec<i32> = vec![0];
    let mut bindings: Vec<i32> = Vec::new();
    let mut step_edge_offsets: Vec<i32> = vec![0];
    let mut edges: Vec<i32> = Vec::new();
    let mut step_action_offsets: Vec<i32> = vec![0];
    let mut actions: Vec<i16> = Vec::new();
    let mut masks: Vec<u8> = Vec::new();
    let mut drawn_all: Option<Vec<f32>> = Some(Vec::new());

    for m in macros {
        if m.steps.is_empty() {
            continue;
        }
        for step in &m.steps {
            let obs = &step.obs;
            step_n_tokens.push(obs.encoded_tokens.len() as i16);
            step_cap_tokens.push(obs.capacity_tokens() as i16);
            step_in_combat.push(u8::from(obs.in_combat));
            step_labels.push(step.label);

            for (erow, eeff) in obs.encoded_tokens.iter().zip(obs.encoded_effects.iter()) {
                let rid = intern_row(erow);
                token_row_ids.push(rid);

                let pid = if let Some(&slot) = prog_index.get(&eeff.digest) {
                    slot
                } else {
                    let slot = prog_index.len() as i32;
                    prog_index.insert(eeff.digest, slot);
                    for nr in &eeff.nodes {
                        let nid = intern_row(nr);
                        prog_node_rows.push(nid);
                    }
                    prog_node_offsets.push(prog_node_rows.len() as i32);
                    for ed in &eeff.edges {
                        prog_edges.extend_from_slice(ed);
                    }
                    prog_edge_offsets.push((prog_edges.len() / 3) as i32);
                    prog_digests.extend_from_slice(&eeff.digest);
                    slot
                };
                token_prog_ids.push(pid);
            }
            for b in &obs.encoded_bindings {
                bindings.extend_from_slice(b);
            }
            step_token_offsets.push(token_row_ids.len() as i32);
            step_binding_offsets.push((bindings.len() / 4) as i32);

            for ed in &obs.encoded_edges {
                edges.extend_from_slice(ed);
            }
            step_edge_offsets.push((edges.len() / 4) as i32);

            for &ai in &obs.action_indices {
                actions.push(ai as i16);
            }
            for &mk in &step.legal_mask {
                masks.push(u8::from(mk));
            }
            if let Some(ref mut dl) = drawn_all {
                if let Some(ref dr) = step.drawn {
                    dl.extend_from_slice(dr);
                } else {
                    drawn_all = None;
                }
            }
            step_action_offsets.push(actions.len() as i32);
        }

        macro_indices.push(m.macro_idx);
        macro_step_offsets.push(step_n_tokens.len() as i32);
        macro_phases.push(m.phase.clone());
        macro_fight.push(u8::from(m.is_fight));
        macro_old_lp.push(m.old_log_prob);
        macro_temp.push(m.temperature);
        for pr in &m.priv_rows {
            priv_rows.extend_from_slice(pr);
        }
        priv_offsets.push((priv_rows.len() / 4) as i32);
    }

    let n_rows = row_index.len();
    let n_row_fields = row_ids.len();
    let n_progs = prog_index.len();
    let n_prog_edges = prog_edges.len() / 3;
    let n_macros = macro_indices.len();
    let n_priv = priv_rows.len() / 4;
    let n_steps = step_n_tokens.len();
    let n_bindings = bindings.len() / 4;
    let n_edges = edges.len() / 4;

    let mut chunks: Vec<u8> = Vec::with_capacity(65536);
    let mut layout: Vec<Value> = Vec::with_capacity(34);

    push_aligned(&mut chunks, &mut layout, "row_offsets", "int32", &[row_offsets.len()], i32_slice_bytes(&row_offsets));
    push_aligned(&mut chunks, &mut layout, "row_ids", "int32", &[n_row_fields], i32_slice_bytes(&row_ids));
    push_aligned(&mut chunks, &mut layout, "row_kinds", "int16", &[n_row_fields], i16_slice_bytes(&row_kinds));
    push_aligned(&mut chunks, &mut layout, "row_numbers", "float32", &[n_row_fields, NUMBER_WIDTH], f32_slice_bytes(&row_numbers));
    push_aligned(&mut chunks, &mut layout, "row_digests", "uint8", &[n_rows, 16], &row_digests);
    push_aligned(&mut chunks, &mut layout, "row_route_slots", "int16", &[n_rows], i16_slice_bytes(&row_route_slots));

    push_aligned(&mut chunks, &mut layout, "prog_node_offsets", "int32", &[prog_node_offsets.len()], i32_slice_bytes(&prog_node_offsets));
    push_aligned(&mut chunks, &mut layout, "prog_node_rows", "int32", &[prog_node_rows.len()], i32_slice_bytes(&prog_node_rows));
    push_aligned(&mut chunks, &mut layout, "prog_edge_offsets", "int32", &[prog_edge_offsets.len()], i32_slice_bytes(&prog_edge_offsets));
    push_aligned(&mut chunks, &mut layout, "prog_edges", "int32", &[n_prog_edges, 3], i32_slice_bytes(&prog_edges));
    push_aligned(&mut chunks, &mut layout, "prog_digests", "uint8", &[n_progs, 16], &prog_digests);

    push_aligned(&mut chunks, &mut layout, "macro_indices", "int32", &[n_macros], i32_slice_bytes(&macro_indices));
    push_aligned(&mut chunks, &mut layout, "macro_step_offsets", "int32", &[macro_step_offsets.len()], i32_slice_bytes(&macro_step_offsets));
    push_aligned(&mut chunks, &mut layout, "macro_fight", "bool", &[n_macros], bool_slice_bytes(&macro_fight));
    push_aligned(&mut chunks, &mut layout, "macro_old_lp", "float64", &[n_macros], f64_slice_bytes(&macro_old_lp));
    push_aligned(&mut chunks, &mut layout, "macro_temp", "float64", &[n_macros], f64_slice_bytes(&macro_temp));
    push_aligned(&mut chunks, &mut layout, "priv_offsets", "int32", &[priv_offsets.len()], i32_slice_bytes(&priv_offsets));
    push_aligned(&mut chunks, &mut layout, "priv_rows", "int32", &[n_priv, 4], i32_slice_bytes(&priv_rows));

    push_aligned(&mut chunks, &mut layout, "step_n_tokens", "int16", &[n_steps], i16_slice_bytes(&step_n_tokens));
    push_aligned(&mut chunks, &mut layout, "step_cap_tokens", "int16", &[n_steps], i16_slice_bytes(&step_cap_tokens));
    push_aligned(&mut chunks, &mut layout, "step_in_combat", "bool", &[n_steps], bool_slice_bytes(&step_in_combat));
    push_aligned(&mut chunks, &mut layout, "step_labels", "int16", &[n_steps], i16_slice_bytes(&step_labels));
    push_aligned(&mut chunks, &mut layout, "step_token_offsets", "int32", &[step_token_offsets.len()], i32_slice_bytes(&step_token_offsets));
    push_aligned(&mut chunks, &mut layout, "token_row_ids", "int32", &[token_row_ids.len()], i32_slice_bytes(&token_row_ids));
    push_aligned(&mut chunks, &mut layout, "token_prog_ids", "int32", &[token_prog_ids.len()], i32_slice_bytes(&token_prog_ids));
    push_aligned(&mut chunks, &mut layout, "step_binding_offsets", "int32", &[step_binding_offsets.len()], i32_slice_bytes(&step_binding_offsets));
    push_aligned(&mut chunks, &mut layout, "bindings", "int32", &[n_bindings, 4], i32_slice_bytes(&bindings));
    push_aligned(&mut chunks, &mut layout, "step_edge_offsets", "int32", &[step_edge_offsets.len()], i32_slice_bytes(&step_edge_offsets));
    push_aligned(&mut chunks, &mut layout, "edges", "int32", &[n_edges, 4], i32_slice_bytes(&edges));
    push_aligned(&mut chunks, &mut layout, "step_action_offsets", "int32", &[step_action_offsets.len()], i32_slice_bytes(&step_action_offsets));
    push_aligned(&mut chunks, &mut layout, "actions", "int16", &[actions.len()], i16_slice_bytes(&actions));
    push_aligned(&mut chunks, &mut layout, "masks", "bool", &[masks.len()], bool_slice_bytes(&masks));
    if let Some(ref dl) = drawn_all {
        push_aligned(&mut chunks, &mut layout, "drawn", "float32", &[dl.len()], f32_slice_bytes(dl));
    }

    let meta_bytes = serde_json::to_vec(&json!({
        "vocab": assets.vocab_digest,
        "single_stack": single_stack,
        "run_id": run_id,
        "character": character,
        "ascension": ascension,
        "source": source,
        "macro_phases": macro_phases,
        "unregistered": [],
        "arrays": layout,
    }))
    .unwrap();

    let mut payload = Vec::with_capacity(9 + meta_bytes.len() + chunks.len());
    payload.extend_from_slice(CACHE_MAGIC);
    payload.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    payload.extend_from_slice(&meta_bytes);
    payload.extend_from_slice(&chunks);

    zlib_compress(&payload, 1)
}
