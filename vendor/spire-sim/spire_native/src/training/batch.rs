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

/// One settled step. The input recipe rows are operands, old, removed,
/// new. History slots instead group the two observations before removals.
#[repr(C)]
pub struct HistoryStep {
    operands: usize,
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
    let (mut old, mut new, mut removed) = (0, 0, 0);
    for s in steps {
        old += s.old;
        new += s.new;
        removed += s.removed;
    }
    let source = old + removed;
    if len != 3 * (source + new) {
        return false;
    }
    let rest = slice::from_raw_parts_mut(output, len);
    let (source_rows, rest) = rest.split_at_mut(source);
    let (source_slots, rest) = rest.split_at_mut(source);
    let (after_rows, rest) = rest.split_at_mut(new);
    let (after_slots, rest) = rest.split_at_mut(new);
    let (removed_slots, position_slots) = rest.split_at_mut(removed);
    let (mut row, mut slot, mut src, mut dst, mut rem) = (0, 0, 0, 0, 0);
    for s in steps {
        row += s.operands;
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
