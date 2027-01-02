//! Single-pass Rust Critic anchor planning, private token packing, and V8 hidden-map encoding.

use super::{frame::Frame, scene::Layout};
use std::collections::HashMap;

pub(crate) const CRITIC_KIND_NORMAL: u32 = 1;
pub(crate) const CRITIC_KIND_ELITE: u32 = 2;
pub(crate) const CRITIC_KIND_MOVES: u32 = 3;
pub(crate) const CRITIC_KIND_ROOMS: u32 = 4;
pub(crate) const CRITIC_KIND_EMPTY_DRAW: u32 = 5;

fn section_span(frame: &Frame, section: u32) -> (i32, u32) {
    let mut first = 0;
    for &[kind, count] in &frame.sections {
        if kind == section {
            return (first, count);
        }
        first += count as i32;
    }
    (0, 0)
}

fn map_span(frame: &Frame, section: u32) -> (i32, u32) {
    frame.map_span.map_or_else(
        || section_span(frame, section),
        |span| (span.first as i32, span.count),
    )
}

/// V8 lean Critic omits unpreviewed hidden map nodes (38-44 redundant tokens/step)
/// because Actor's public trunk already exposes `map_summary` + visible 5-hop map,
/// while Critic retains all high-signal privileged tokens (`draw_order`, `enemy_moves`,
/// upcoming `normal`/`elite` encounters, and `unknown_rooms` previews).
pub(crate) fn compute_hidden_map_locals(_frame: &Frame, _layout: &Layout, _section: u32) -> Vec<u32> {
    Vec::new()
}

#[cfg(test)]
pub(crate) fn critic_hidden_map_count(frame: &Frame, layout: &Layout, section: u32) -> usize {
    compute_hidden_map_locals(frame, layout, section).len()
}

pub(crate) struct CriticBatchEntry<'a> {
    pub(crate) frame: &'a Frame,
    pub(crate) layout: &'a Layout,
    pub(crate) hidden_map_locals: &'a [u32],
    pub(crate) is_numeric: &'a [u8],
}

pub(crate) struct PackedCriticBatchData {
    // Anchor fields (matching PackedCriticAnchors)
    pub(crate) visible_gather: Vec<i32>,
    pub(crate) visible_starts: Vec<i32>,
    pub(crate) enemy_indices: Vec<i32>,
    pub(crate) room_visible_src: Vec<i32>,
    pub(crate) room_order: Vec<i32>,
    pub(crate) hidden_room_count: usize,
    pub(crate) hidden_gather: Vec<i32>,
    pub(crate) hidden_map_counts: Vec<i32>,
    pub(crate) hidden_map_local_rows: Vec<u32>,
    // Directly assembled V8 fixed-width [R, 32] hidden map tensors
    pub(crate) hidden_map_row_count: usize,
    pub(crate) hidden_map_cat_ids: Vec<i32>,
    pub(crate) hidden_map_num_ids: Vec<i32>,
    pub(crate) hidden_map_num_vals: Vec<f32>,
    // Private batch fields (matching PackedCriticBatch)
    pub(crate) lengths: Vec<i32>,
    pub(crate) starts: Vec<i32>,
    /// Row-major `[n_decisions, 12]` float32 availability + counts matrix.
    pub(crate) availability: Vec<f32>,
    pub(crate) public_slots: Option<Vec<i32>>,
    pub(crate) draw_cards: Option<Vec<u32>>,
    pub(crate) draw_levels: Option<Vec<u32>>,
    pub(crate) draw_positions: Option<Vec<i32>>,
    pub(crate) draw_next_turn: Option<Vec<u8>>,
    pub(crate) encounter_ids: Option<Vec<u32>>,
    pub(crate) encounter_positions: Option<Vec<i32>>,
    pub(crate) enemy_local_rows: Option<Vec<u32>>,
    pub(crate) enemy_moves: Option<Vec<u32>>,
    pub(crate) room_local_rows: Option<Vec<u32>>,
    pub(crate) room_kinds: Option<Vec<u8>>,
    pub(crate) room_event_ids: Option<Vec<u32>>,
    pub(crate) private_slots: Vec<i32>,
    pub(crate) private_kinds: Vec<i32>,
}

/// Single-pass Rust Critic anchor planning + private batch packing + V8 hidden-map encoding.
pub(crate) fn pack_critic_batch_rust(
    output_spans: &[(i32, i32)],
    entity_offset: i32,
    entries: &[Option<CriticBatchEntry<'_>>],
    enemies_section_id: u32,
    map_nodes_section_id: u32,
) -> Result<PackedCriticBatchData, &'static str> {
    if output_spans.len() != entries.len() {
        return Err("Mismatched output_spans and critic batch entries");
    }
    let n = output_spans.len();
    let mut visible_starts = Vec::with_capacity(n + 1);
    visible_starts.push(0i32);
    let mut total_visible = 0i32;
    for &(start, stop) in output_spans {
        let len = stop - start - entity_offset + 1;
        if len < 1 {
            return Err("Invalid critic output span length");
        }
        total_visible += len;
        visible_starts.push(total_visible);
    }
    let mut visible_gather = Vec::with_capacity(total_visible as usize);
    for (i, &(start, _)) in output_spans.iter().enumerate() {
        let len = visible_starts[i + 1] - visible_starts[i];
        visible_gather.push(start);
        let base = start + entity_offset;
        for k in 0..(len - 1) {
            visible_gather.push(base + k);
        }
    }

    let mut enemy_indices = Vec::new();
    let mut raw_room_sources = Vec::new();
    let mut hidden_rooms = Vec::new();
    let mut hidden_nodes = Vec::new();
    let mut unique_rows = 0i32;
    let mut sources: HashMap<u64, Vec<i32>> = HashMap::new();

    let mut hidden_map_counts = Vec::with_capacity(n);
    let mut hidden_map_local_rows = Vec::new();
    let mut hm_cat_ids = Vec::<i32>::new();
    let mut hm_num_ids = Vec::<i32>::new();
    let mut hm_num_vals = Vec::<f32>::new();

    let mut draw_cards = Vec::<u32>::new();
    let mut draw_levels = Vec::<u32>::new();
    let mut draw_positions = Vec::<i32>::new();
    let mut draw_next_turn = Vec::<u8>::new();
    let mut encounter_ids = Vec::<u32>::new();
    let mut encounter_positions = Vec::<i32>::new();
    let mut enemy_local_rows = Vec::<u32>::new();
    let mut enemy_moves = Vec::<u32>::new();
    let mut room_local_rows = Vec::<u32>::new();
    let mut room_kinds = Vec::<u8>::new();
    let mut room_event_ids = Vec::<u32>::new();
    let mut has_room_event_ids = false;

    let mut lengths = Vec::with_capacity(n);
    let mut starts = Vec::with_capacity(n + 1);
    starts.push(0i32);
    let mut availability = vec![0.0f32; n * 12];
    let mut counts = vec![[0i32; 6]; n];
    let mut total_private = 0usize;

    for (i, entry_opt) in entries.iter().enumerate() {
        let pub_len = visible_starts[i + 1] - visible_starts[i];
        let base = visible_starts[i] + 1;
        let Some(entry) = entry_opt else {
            hidden_map_counts.push(0);
            let dec_len = pub_len + 2;
            lengths.push(dec_len);
            starts.push(*starts.last().unwrap() + dec_len);
            continue;
        };
        let critic = &entry.frame.critic;
        let (draw, normal, elite, moves, rooms, known_draw) = if critic.is_empty() {
            (&[][..], &[][..], &[][..], &[][..], &[][..], false)
        } else {
            let b1 = critic.partition_point(|r| r[0] < CRITIC_KIND_NORMAL);
            let b2 = b1 + critic[b1..].partition_point(|r| r[0] < CRITIC_KIND_ELITE);
            let b3 = b2 + critic[b2..].partition_point(|r| r[0] < CRITIC_KIND_MOVES);
            let b4 = b3 + critic[b3..].partition_point(|r| r[0] < CRITIC_KIND_ROOMS);
            let b5 = b4 + critic[b4..].partition_point(|r| r[0] < CRITIC_KIND_EMPTY_DRAW);
            let known_draw = b1 > 0 || (b5 < critic.len() && critic[b5][0] == CRITIC_KIND_EMPTY_DRAW);
            (
                &critic[..b1],
                &critic[b1..b2],
                &critic[b2..b3],
                &critic[b3..b4],
                &critic[b4..b5],
                known_draw,
            )
        };

        for (pos, &[_, card_def, level, next_turn]) in draw.iter().enumerate() {
            draw_cards.push(card_def);
            draw_levels.push(level);
            draw_positions.push(pos as i32);
            draw_next_turn.push(next_turn as u8);
        }
        for (pos, &[_, enc_def, _, _]) in normal.iter().enumerate() {
            encounter_ids.push(enc_def);
            encounter_positions.push(pos as i32);
        }
        for (pos, &[_, enc_def, _, _]) in elite.iter().enumerate() {
            encounter_ids.push(enc_def);
            encounter_positions.push(pos as i32);
        }

        let positions = entry.layout.retained.as_ref().map(|_| entry.layout.positions.as_slice());
        if !moves.is_empty() {
            let enemy_off = section_span(entry.frame, enemies_section_id).0;
            for &[_, row, move_idx, _] in moves {
                let native = enemy_off + row as i32;
                let p = match positions {
                    Some(pos) => *pos.get(native as usize).ok_or("Enemy row out of range")?,
                    None => native,
                };
                if p < 0 {
                    return Err("Missing visible enemy anchor");
                }
                enemy_indices.push(base + p);
                enemy_local_rows.push(row);
                enemy_moves.push(move_idx);
            }
        }

        let (map_off, map_len) = map_span(entry.frame, map_nodes_section_id);
        let hm_count: i32;
        if let Some(pos) = positions {
            let map_version = entry.frame.map_span.map(|span| span.version);
            let mut indices = map_version.map(|version| {
                sources
                    .entry(version)
                    .or_insert_with(|| vec![-1; map_len as usize])
            });
            let frame_rows = &entry.frame.rows;
            let row_limit = frame_rows.offsets.len().saturating_sub(1);
            let mut source = |local: u32| -> Result<i32, &'static str> {
                if let Some(rows) = &mut indices {
                    let slot = rows
                        .get_mut(local as usize)
                        .ok_or("Map node row out of range")?;
                    if *slot >= 0 {
                        return Ok(*slot);
                    }
                    *slot = unique_rows;
                }
                let native = (map_off + local as i32) as usize;
                if native >= row_limit {
                    return Err("Map node row out of range");
                }
                let lo = frame_rows.offsets[native] as usize;
                let hi = frame_rows.offsets[native + 1] as usize;
                let cat_off = hm_cat_ids.len();
                let num_off = hm_num_ids.len();
                hm_cat_ids.resize(cat_off + super::v8_pack::V8_CAT_SLOTS, 0);
                hm_num_ids.resize(num_off + super::v8_pack::V8_NUM_SLOTS, 0);
                hm_num_vals.resize(num_off + super::v8_pack::V8_NUM_SLOTS, 0.0);
                super::v8_pack::pack_single_csr_row_fixed(
                    &frame_rows.indices[lo..hi],
                    &frame_rows.weights[lo..hi],
                    entry.is_numeric,
                    &mut hm_cat_ids[cat_off..],
                    &mut hm_num_ids[num_off..],
                    &mut hm_num_vals[num_off..],
                );
                let out = unique_rows;
                unique_rows += 1;
                Ok(out)
            };
            let start = map_off as usize;
            let map = pos
                .get(start..start + map_len as usize)
                .ok_or("Map node row out of range")?;
            for &[_, local, kind, event_def] in rooms {
                let p = *map.get(local as usize).ok_or("Map node row out of range")?;
                if p >= 0 {
                    raw_room_sources.push(base + p);
                } else {
                    raw_room_sources.push(-1);
                    hidden_rooms.push(source(local)?);
                }
                room_local_rows.push(local);
                room_kinds.push(kind as u8);
                room_event_ids.push(event_def);
                has_room_event_ids |= event_def != 0;
            }
            for &local_u32 in entry.hidden_map_locals {
                hidden_map_local_rows.push(local_u32);
                hidden_nodes.push(source(local_u32)?);
            }
            hm_count = entry.hidden_map_locals.len() as i32;
        } else {
            for &[_, local, kind, event_def] in rooms {
                raw_room_sources.push(base + map_off + local as i32);
                room_local_rows.push(local);
                room_kinds.push(kind as u8);
                room_event_ids.push(event_def);
                has_room_event_ids |= event_def != 0;
            }
            hm_count = 0;
        }
        hidden_map_counts.push(hm_count);

        let c = [
            draw.len() as i32,
            normal.len() as i32,
            elite.len() as i32,
            moves.len() as i32,
            rooms.len() as i32,
            hm_count,
        ];
        counts[i] = c;
        let row_avail = &mut availability[i * 12..(i + 1) * 12];
        row_avail[0] = f32::from(u8::from(known_draw));
        row_avail[1] = f32::from(u8::from(!normal.is_empty()));
        row_avail[2] = f32::from(u8::from(!elite.is_empty()));
        row_avail[3] = f32::from(u8::from(!moves.is_empty()));
        row_avail[4] = f32::from(u8::from(!rooms.is_empty()));
        row_avail[5] = f32::from(u8::from(hm_count > 0));
        for k in 0..6 {
            row_avail[6 + k] = c[k] as f32;
        }
        let priv_sum: i32 = c.iter().sum();
        total_private += priv_sum as usize;
        let dec_len = pub_len + 2 + priv_sum;
        lengths.push(dec_len);
        starts.push(*starts.last().unwrap() + dec_len);
    }

    let public_slots = if total_visible > 0 {
        let mut slots = Vec::with_capacity(total_visible as usize);
        for i in 0..n {
            let first_pub = starts[i] + 2;
            let pub_len = visible_starts[i + 1] - visible_starts[i];
            for k in 0..pub_len {
                slots.push(first_pub + k);
            }
        }
        Some(slots)
    } else {
        None
    };

    let mut kind_starts = vec![[0i32; 6]; n];
    for i in 0..n {
        let mut cur = starts[i] + 2 + (visible_starts[i + 1] - visible_starts[i]);
        for k in 0..6 {
            kind_starts[i][k] = cur;
            cur += counts[i][k];
        }
    }
    let mut private_slots = Vec::with_capacity(total_private);
    let mut private_kinds = Vec::with_capacity(total_private);
    let mut push_kind = |dec: usize, kind: usize| {
        let cnt = counts[dec][kind];
        let s = kind_starts[dec][kind];
        for offset in 0..cnt {
            private_slots.push(s + offset);
            private_kinds.push(kind as i32);
        }
    };
    // Exact group order matching Python `pack_critic_batch`:
    // [0: draw], [1: normal then 2: elite per decision], [3: moves], [4: rooms], [5: hidden_map].
    for i in 0..n {
        push_kind(i, 0);
    }
    for i in 0..n {
        push_kind(i, 1);
        push_kind(i, 2);
    }
    for i in 0..n {
        push_kind(i, 3);
    }
    for i in 0..n {
        push_kind(i, 4);
    }
    for i in 0..n {
        push_kind(i, 5);
    }

    let (room_visible_src, room_order) = if hidden_rooms.is_empty() {
        (raw_room_sources, Vec::new())
    } else {
        let vis_count = raw_room_sources.iter().filter(|&&s| s >= 0).count();
        let mut visible = Vec::with_capacity(vis_count);
        let mut order = if vis_count > 0 {
            vec![0i32; raw_room_sources.len()]
        } else {
            Vec::new()
        };
        let mut v_cur = 0i32;
        let mut h_cur = vis_count as i32;
        for (idx, &src) in raw_room_sources.iter().enumerate() {
            if src >= 0 {
                visible.push(src);
                if vis_count > 0 {
                    order[idx] = v_cur;
                    v_cur += 1;
                }
            } else if vis_count > 0 {
                order[idx] = h_cur;
                h_cur += 1;
            }
        }
        (visible, order)
    };

    let hidden_room_count = hidden_rooms.len();
    let hidden_gather = if hidden_room_count + hidden_nodes.len() == unique_rows as usize
        && (hidden_rooms.is_empty() || hidden_nodes.is_empty())
    {
        Vec::new()
    } else if hidden_rooms.is_empty() {
        hidden_nodes
    } else {
        hidden_rooms.extend(hidden_nodes);
        hidden_rooms
    };

    let hidden_map_row_count = unique_rows as usize;
    let has_rooms = !room_local_rows.is_empty();
    Ok(PackedCriticBatchData {
        visible_gather,
        visible_starts,
        enemy_indices,
        room_visible_src,
        room_order,
        hidden_room_count,
        hidden_gather,
        hidden_map_counts,
        hidden_map_local_rows,
        hidden_map_row_count,
        hidden_map_cat_ids: hm_cat_ids,
        hidden_map_num_ids: hm_num_ids,
        hidden_map_num_vals: hm_num_vals,
        lengths,
        starts,
        availability,
        public_slots,
        draw_cards: (!draw_cards.is_empty()).then_some(draw_cards),
        draw_levels: (!draw_levels.is_empty()).then_some(draw_levels),
        draw_positions: (!draw_positions.is_empty()).then_some(draw_positions),
        draw_next_turn: (!draw_next_turn.is_empty()).then_some(draw_next_turn),
        encounter_ids: (!encounter_ids.is_empty()).then_some(encounter_ids),
        encounter_positions: (!encounter_positions.is_empty()).then_some(encounter_positions),
        enemy_local_rows: (!enemy_local_rows.is_empty()).then_some(enemy_local_rows),
        enemy_moves: (!enemy_moves.is_empty()).then_some(enemy_moves),
        room_local_rows: has_rooms.then_some(room_local_rows),
        room_kinds: (!room_kinds.is_empty()).then_some(room_kinds),
        room_event_ids: (has_rooms && has_room_event_ids).then_some(room_event_ids),
        private_slots,
        private_kinds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_map_omits_unpreviewed_nodes_while_keeping_room_previews() {
        // Map has 4 nodes at rows 1..5: local 0 is visible (pos 1), local 1 is hidden & unreachable,
        // local 2 is hidden & reachable (omitted by lean Critic), local 3 has a room preview (kept).
        let pos = [0, 1, -1, -1, -1];
        let reachable = [false, false, true, true];
        let mut frame = Frame::default();
        frame.rows.offsets = vec![0; 6];
        frame.sections = vec![[0, 1], [3, 4]];
        frame.critic = vec![[CRITIC_KIND_ROOMS, 3, 1, 0]];
        frame.map_reachable = Some(std::sync::Arc::new(reachable.to_vec()));
        let layout = Layout {
            positions: pos.to_vec(),
            actor_inputs: None,
            retained: Some(vec![0, 1]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
        };
        let hidden_locals = compute_hidden_map_locals(&frame, &layout, 3);
        assert_eq!(critic_hidden_map_count(&frame, &layout, 3), 0);
        let out = pack_critic_batch_rust(
            &[(0, 4)],
            1,
            &[Some(CriticBatchEntry {
                frame: &frame,
                layout: &layout,
                hidden_map_locals: &hidden_locals,
                is_numeric: &[],
            })],
            2,
            3,
        )
        .unwrap();
        assert_eq!(out.hidden_map_counts, vec![0]);
        assert!(out.hidden_map_local_rows.is_empty());
        assert_eq!(out.hidden_room_count, 1);
    }

    #[test]
    fn pack_critic_batch_rust_matches_anchors_private_slots_and_v8_hidden_map() {
        use crate::training::frame::MapSpan;
        use crate::training::rows::Rows;
        use crate::training::v8_pack::{V8_CAT_SLOTS, V8_NUM_SLOTS};

        // Frame 0: 5 entity rows: 0=player, 1=enemy0, 2=map0(hidden,room), 3=map1(visible,room), 4=map2(hidden,reachable)
        let mut f0 = Frame::default();
        f0.rows = Rows {
            offsets: vec![0, 1, 2, 4, 5, 8],
            indices: vec![10, 20, 30, 31, 40, 50, 51, 52],
            weights: vec![1.0, 1.0, 2.0, 3.0, 1.0, 4.0, 5.0, 6.0],
        };
        f0.sections = vec![[0, 1], [2, 1], [3, 3]];
        f0.map_span = Some(MapSpan {
            version: 77,
            first: 2,
            count: 3,
        });
        f0.map_reachable = Some(std::sync::Arc::new(vec![true, true, true]));
        f0.critic = vec![
            [0, 100, 1, 1],                  // draw 0 (next_turn = 1)
            [0, 101, 0, 0],                  // draw 1 (next_turn = 0)
            [CRITIC_KIND_NORMAL, 200, 0, 0], // normal 0
            [CRITIC_KIND_ELITE, 300, 0, 0],  // elite 0
            [CRITIC_KIND_MOVES, 0, 42, 0],   // enemy move 0
            [CRITIC_KIND_ROOMS, 0, 1, 900],  // hidden room preview with event_def=900
            [CRITIC_KIND_ROOMS, 1, 4, 0],    // visible room preview (shop)
        ];
        let l0 = Layout {
            positions: vec![0, 1, -1, 2, -1],
            actor_inputs: None,
            retained: Some(vec![0, 1, 3]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
        };
        let hm0 = compute_hidden_map_locals(&f0, &l0, 3);
        assert!(hm0.is_empty());

        // Frame 1: EmptyDraw marker + same map_version 77 sharing hidden map node 2
        let mut f1 = Frame::default();
        f1.rows = Rows {
            offsets: f0.rows.offsets.clone(),
            indices: f0.rows.indices.clone(),
            weights: f0.rows.weights.clone(),
        };
        f1.sections = vec![[0, 1], [2, 1], [3, 3]];
        f1.map_span = Some(MapSpan {
            version: 77,
            first: 2,
            count: 3,
        });
        f1.map_reachable = Some(std::sync::Arc::new(vec![false, false, true]));
        f1.critic = vec![[CRITIC_KIND_EMPTY_DRAW, 0, 0, 0]];
        let l1 = Layout {
            positions: vec![0, 1, -1, -1, -1],
            actor_inputs: None,
            retained: Some(vec![0, 1]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
        };
        let hm1 = compute_hidden_map_locals(&f1, &l1, 3);
        assert!(hm1.is_empty());

        let mut is_numeric = vec![0u8; 32];
        is_numeric[31] = 1;
        let spans = [(0i32, 6), (6, 11), (11, 15)];
        let packed = pack_critic_batch_rust(
            &spans,
            3,
            &[
                Some(CriticBatchEntry {
                    frame: &f0,
                    layout: &l0,
                    hidden_map_locals: &hm0,
                    is_numeric: &is_numeric,
                }),
                Some(CriticBatchEntry {
                    frame: &f1,
                    layout: &l1,
                    hidden_map_locals: &hm1,
                    is_numeric: &is_numeric,
                }),
                None,
            ],
            2,
            3,
        )
        .unwrap();

        // Verify anchor planning outputs directly.
        assert_eq!(packed.visible_starts, vec![0, 4, 7, 9]);
        assert_eq!(packed.visible_gather, vec![0, 3, 4, 5, 6, 9, 10, 11, 14]);
        assert_eq!(packed.enemy_indices, vec![2]);
        assert_eq!(packed.room_visible_src, vec![3]);
        assert_eq!(packed.room_order, vec![1, 0]);
        assert_eq!(packed.hidden_room_count, 1);
        assert!(packed.hidden_gather.is_empty());
        assert_eq!(packed.hidden_map_counts, vec![0, 0, 0]);
        assert!(packed.hidden_map_local_rows.is_empty());

        // Direct V8 hidden-map tensors: only f0 row 2 (local 0, hidden room preview) is encoded;
        // unpreviewed hidden map nodes are omitted by lean V8 Critic.
        assert_eq!(packed.hidden_map_row_count, 1);
        assert_eq!(packed.hidden_map_cat_ids.len(), V8_CAT_SLOTS);
        assert_eq!(packed.hidden_map_num_ids.len(), V8_NUM_SLOTS);
        assert_eq!(packed.hidden_map_num_vals.len(), V8_NUM_SLOTS);
        assert_eq!(&packed.hidden_map_cat_ids[..2], &[30, 0]);
        assert_eq!(&packed.hidden_map_num_ids[..2], &[31, 0]);
        assert_eq!(&packed.hidden_map_num_vals[..2], &[3.0, 0.0]);

        // Verify lengths, starts, availability, public_slots, private_slots & private_kinds.
        assert_eq!(packed.lengths, vec![13, 5, 4]);
        assert_eq!(packed.starts, vec![0, 13, 18, 22]);
        assert_eq!(
            &packed.availability[0..12],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, 1.0, 2.0, 0.0]
        );
        assert_eq!(
            &packed.availability[12..24],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(&packed.availability[24..36], &[0.0; 12]);

        assert_eq!(packed.public_slots, Some(vec![2, 3, 4, 5, 15, 16, 17, 20, 21]));
        assert_eq!(packed.draw_cards, Some(vec![100, 101]));
        assert_eq!(packed.draw_levels, Some(vec![1, 0]));
        assert_eq!(packed.draw_positions, Some(vec![0, 1]));
        assert_eq!(packed.draw_next_turn, Some(vec![1, 0]));
        assert_eq!(packed.encounter_ids, Some(vec![200, 300]));
        assert_eq!(packed.encounter_positions, Some(vec![0, 0]));
        assert_eq!(packed.enemy_local_rows, Some(vec![0]));
        assert_eq!(packed.enemy_moves, Some(vec![42]));
        assert_eq!(packed.room_local_rows, Some(vec![0, 1]));
        assert_eq!(packed.room_kinds, Some(vec![1, 4]));
        assert_eq!(packed.room_event_ids, Some(vec![900, 0]));
    }
}
