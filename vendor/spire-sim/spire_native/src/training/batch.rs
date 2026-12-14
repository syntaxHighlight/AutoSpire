//! Synchronous batch kernels. Python owns the input views and the fresh output
//! arrays for the entire call. Nothing here retains a pointer across calls.
use std::{ptr, slice};

#[repr(C)]
pub struct Part {
    offsets: *const u8,
    offset_width: usize,
    rows: usize,
    indices: *const u8,
    index_width: usize,
    terms: usize,
    weights: *const f32,
    positions: *const u32,
    weight_count: usize,
}

// Published NumPy columns may start at an unaligned byte in a frame.
unsafe fn unsigned(data: *const u8, width: usize, i: usize) -> u32 {
    if width == 2 {
        data.cast::<u16>().add(i).read_unaligned() as u32
    } else {
        data.cast::<u32>().add(i).read_unaligned()
    }
}

/// # Safety
/// Each part describes readable, contiguous u16/u32 offsets (rows + 1)
/// and indices (terms), and optional contiguous weights and positions.
/// Outputs are exclusive, aligned, sized for the sum of part lengths and
/// disjoint from every input. Weights may be null if all terms have unit weight.
/// Returns zero on success, otherwise the one-based invalid part number.
#[no_mangle]
pub unsafe extern "C" fn spire_pack_csr(
    parts: *const Part,
    count: usize,
    offsets: *mut u32,
    indices: *mut u32,
    weights: *mut f32,
) -> usize {
    pack_csr(slice::from_raw_parts(parts, count), offsets, indices, weights)
}

/// Same buffer contract as spire_pack_csr, with either wire or device index width.
pub(super) unsafe fn pack_csr<T: From<u32>>(
    parts: &[Part],
    offsets: *mut T,
    indices: *mut T,
    weights: *mut f32,
) -> usize {
    let (mut row, mut term) = (0, 0usize);
    offsets.write(T::from(0));
    for (index, part) in parts.iter().enumerate() {
        let error = index + 1;
        if part.terms > u32::MAX as usize - term {
            return error;
        }
        let origin = unsigned(part.offsets, part.offset_width, 0);
        let mut prev = 0;
        for i in 1..=part.rows {
            let value = unsigned(part.offsets, part.offset_width, i);
            let Some(local) = value.checked_sub(origin) else {
                return error;
            };
            if local < prev || local as usize > part.terms {
                return error;
            }
            offsets.add(row + i).write(T::from(term as u32 + local));
            prev = local;
        }
        if prev as usize != part.terms {
            return error;
        }
        if part.index_width == 4 && size_of::<T>() == 4 {
            ptr::copy_nonoverlapping(part.indices, indices.add(term).cast(), part.terms * 4);
        } else {
            for i in 0..part.terms {
                indices.add(term + i).write(T::from(unsigned(part.indices, part.index_width, i)));
            }
        }
        if !weights.is_null() {
            let out = weights.add(term);
            if part.positions.is_null() && part.weight_count != 0 {
                if part.weight_count != part.terms {
                    return error;
                }
                ptr::copy_nonoverlapping(part.weights.cast::<u8>(), out.cast(), part.terms * 4);
            } else {
                for i in 0..part.terms {
                    out.add(i).write(1.0);
                }
                for i in 0..part.weight_count {
                    let pos = part.positions.add(i).read_unaligned().wrapping_sub(origin) as usize;
                    if pos >= part.terms {
                        return error;
                    }
                    out.add(pos).write(part.weights.add(i).read_unaligned());
                }
            }
        }
        row += part.rows;
        term += part.terms;
    }
    0
}

#[repr(C)]
pub struct Span {
    source: *const i64,
    count: usize,
    start: i64,
    stop: i64,
}

/// # Safety
/// Spans describe contiguous i64 inputs. The exclusive output has space for
/// their combined length. A negative stop denotes a literal (no row lookup).
#[no_mangle]
pub unsafe extern "C" fn spire_relocate(
    spans: *const Span,
    count: usize,
    mut output: *mut i64,
) -> usize {
    for (index, span) in slice::from_raw_parts(spans, count).iter().enumerate() {
        if span.stop == -1 {
            ptr::copy_nonoverlapping(span.source.cast::<u8>(), output.cast(), span.count * 8);
        } else {
            for i in 0..span.count {
                let local = span.source.add(i).read_unaligned();
                let Some(global) = span.start.checked_add(local) else {
                    return index + 1;
                };
                if span.start < 0 || local < 0 || global >= span.stop {
                    return index + 1;
                }
                output.add(i).write(global);
            }
        }
        output = output.add(span.count);
    }
    0
}

/// One settled step. The input recipe rows are operands, picks, old, removed,
/// new. History slots instead group the two observations before removals.
#[repr(C)]
pub struct HistoryStep {
    operands: usize,
    picks: usize,
    ordered: usize,
    control: i64,
    old: usize,
    new: usize,
    removed: usize,
}

/// # Safety
/// Steps are contiguous, with counts summing to at most isize::MAX.
/// Output is exclusive, aligned and sized for len i64s.
#[no_mangle]
pub unsafe extern "C" fn spire_history_indices(
    steps: *const HistoryStep,
    count: usize,
    output: *mut i64,
    len: usize,
) -> bool {
    let steps = slice::from_raw_parts(steps, count);
    let (mut picks, mut choices, mut old, mut new, mut removed) = (0, 0, 0, 0, 0);
    let mut ordered = false;
    for s in steps {
        picks += s.picks;
        choices += usize::from(s.control >= 0);
        ordered |= s.ordered != 0 && s.picks > 0;
        old += s.old;
        new += s.new;
        removed += s.removed;
    }
    let source = old + removed;
    let ranks = if ordered { picks } else { 0 };
    if len != 2 * (picks + choices + source + new) + ranks + removed + old + new {
        return false;
    }
    let output = slice::from_raw_parts_mut(output, len);
    let (picked_rows, rest) = output.split_at_mut(picks);
    let (pick_owners, rest) = rest.split_at_mut(picks);
    let (positions, rest) = rest.split_at_mut(ranks);
    let (choice_owners, rest) = rest.split_at_mut(choices);
    let (controls, rest) = rest.split_at_mut(choices);
    let (source_rows, rest) = rest.split_at_mut(source);
    let (source_slots, rest) = rest.split_at_mut(source);
    let (after_rows, rest) = rest.split_at_mut(new);
    let (after_slots, rest) = rest.split_at_mut(new);
    let (removed_slots, position_slots) = rest.split_at_mut(removed);
    let (mut row, mut slot, mut pick, mut choice, mut src, mut dst, mut rem) =
        (0, 0, 0, 0, 0, 0, 0);
    for (owner, s) in steps.iter().enumerate() {
        if s.control >= 0 {
            choice_owners[choice] = owner as i64;
            controls[choice] = s.control;
            choice += 1;
        }
        row += s.operands;
        for i in 0..s.picks {
            picked_rows[pick] = (row + i) as i64;
            pick_owners[pick] = owner as i64;
            if ordered {
                positions[pick] = if s.ordered != 0 { (i + 1) as i64 } else { 0 };
            }
            pick += 1;
        }
        row += s.picks;
        for i in 0..s.old + s.removed {
            source_rows[src + i] = (row + i) as i64;
            source_slots[src + i] = (slot + i + if i < s.old { 0 } else { s.new }) as i64;
        }
        for i in 0..s.removed {
            removed_slots[rem + i] = (slot + s.old + s.new + i) as i64;
        }
        for i in 0..s.old + s.new {
            position_slots[slot - rem + i] = (slot + i) as i64;
        }
        row += s.old + s.removed;
        for i in 0..s.new {
            after_rows[dst + i] = (row + i) as i64;
            after_slots[dst + i] = (slot + s.old + i) as i64;
        }
        src += s.old + s.removed;
        dst += s.new;
        rem += s.removed;
        row += s.new;
        slot += s.old + s.new + s.removed;
    }
    true
}

#[repr(C)]
pub struct Scene {
    readout: usize,
    start: usize,
    stop: usize,
    rows: *const i32,
    count: usize,
}

/// # Safety
/// Each optional scene row column contains count readable i32 indices.
/// Output is exclusive, aligned and sized for len i32s.
#[no_mangle]
pub unsafe extern "C" fn spire_scene_gather(
    scenes: *const Scene,
    count: usize,
    slots: usize,
    output: *mut i32,
    len: usize,
) -> usize {
    let mut rest = slice::from_raw_parts_mut(output, len);
    for (index, scene) in slice::from_raw_parts(scenes, count).iter().enumerate() {
        let Some((part, tail)) = rest.split_at_mut_checked(1 + slots + scene.count) else {
            return index + 1;
        };
        rest = tail;
        part[0] = 0;
        for i in 0..slots {
            part[1 + i] = (scene.readout + i) as i32;
        }
        for i in 0..scene.count {
            let local = if scene.rows.is_null() {
                i
            } else {
                scene.rows.add(i).read_unaligned() as usize
            };
            if scene.start > scene.stop || local >= scene.stop - scene.start {
                return index + 1;
            }
            part[1 + slots + i] = (scene.start + local) as i32;
        }
    }
    if rest.is_empty() {
        0
    } else {
        count + 1
    }
}

#[repr(C)]
pub struct Prefix {
    rows: *const i64,
    count: usize,
    picks: usize,
    legal: usize,
}

/// # Safety
/// Prefix rows have count readable i64 entries. Tokens are packed picks then
/// legal tokens for each prefix, with completion controls encoded as negatives.
/// Output has space for two columns per legal token and one row per pick and
/// two indices per add token. All buffers are aligned and output is exclusive.
#[no_mangle]
pub unsafe extern "C" fn spire_prefix_indices(
    prefixes: *const Prefix,
    count: usize,
    tokens: *const i64,
    add_control: i64,
    output: *mut i64,
    len: usize,
) -> usize {
    let prefixes = slice::from_raw_parts(prefixes, count);
    let candidates = prefixes.iter().map(|p| p.legal).sum::<usize>();
    let picks = prefixes.iter().map(|p| p.picks).sum::<usize>();
    let tokens = slice::from_raw_parts(tokens, candidates + picks);
    if len < 2 * candidates + picks {
        return count + 1;
    }
    let (controls, rest) = slice::from_raw_parts_mut(output, len).split_at_mut(candidates);
    let (owners, rest) = rest.split_at_mut(candidates);
    let (selected, rest) = rest.split_at_mut(picks);
    let (positions, rows) = rest.split_at_mut(rest.len() / 2);
    let (mut pick, mut candidate, mut add) = (0, 0, 0);
    for (owner, prefix) in prefixes.iter().enumerate() {
        let local = slice::from_raw_parts(prefix.rows, prefix.count);
        for _ in 0..prefix.picks {
            let Some(row) = local.get(tokens[pick + candidate] as usize) else {
                return owner + 1;
            };
            selected[pick] = *row;
            pick += 1;
        }
        for _ in 0..prefix.legal {
            let token = tokens[pick + candidate];
            owners[candidate] = owner as i64;
            if token < 0 {
                controls[candidate] = -token;
            } else {
                let Some(row) = local.get(token as usize) else {
                    return owner + 1;
                };
                if add >= positions.len() {
                    return owner + 1;
                }
                controls[candidate] = add_control;
                positions[add] = candidate as i64;
                rows[add] = *row;
                add += 1;
            }
            candidate += 1;
        }
    }
    if add == positions.len() && add == rows.len() {
        0
    } else {
        count + 1
    }
}
