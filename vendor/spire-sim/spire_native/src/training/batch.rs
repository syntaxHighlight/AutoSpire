//! Synchronous batch kernels. Python owns the input views and the fresh output
//! arrays for the entire call. Nothing here retains a pointer across calls.
use std::ptr;

#[repr(C)]
pub struct Part {
    pub(crate) offsets: *const u8,
    pub(crate) offset_width: usize,
    pub(crate) rows: usize,
    pub(crate) indices: *const u8,
    pub(crate) index_width: usize,
    pub(crate) terms: usize,
    pub(crate) weights: *const f32,
    pub(crate) weight_count: usize,
}

/// Shared CSR concatenation kernel for validated u32/f32 slices.
/// Returns `Some((total_rows, total_terms))` on success, `None` on invalid input or capacity overflow.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn pack_csr_into<T: Copy>(
    parts: &[(&[u32], &[u32], Option<&[f32]>)],
    from_u32: fn(u32) -> T,
    out_offsets: &mut [T],
    out_indices: &mut [T],
    out_values: &mut [f32],
) -> Option<(usize, usize)> {
    let mut row_cursor = 0usize;
    let mut term_cursor = 0usize;
    if out_offsets.is_empty() {
        return None;
    }
    for &(offsets, indices, values) in parts {
        if offsets.is_empty() {
            return None;
        }
        let rows = offsets.len() - 1;
        let terms = indices.len();
        let origin = offsets[0];
        if offsets[rows].checked_sub(origin)? as usize != terms
            || offsets.windows(2).any(|w| w[1] < w[0])
        {
            return None;
        }
        if term_cursor > u32::MAX as usize - terms
            || row_cursor + rows >= out_offsets.len()
            || term_cursor + terms > out_indices.len()
            || term_cursor + terms > out_values.len()
        {
            return None;
        }
        let base = term_cursor as u32;
        for (dst, &src) in out_offsets[row_cursor..row_cursor + rows]
            .iter_mut()
            .zip(&offsets[..rows])
        {
            *dst = from_u32(base + (src - origin));
        }
        for (dst, &src) in out_indices[term_cursor..term_cursor + terms]
            .iter_mut()
            .zip(indices)
        {
            *dst = from_u32(src);
        }
        if let Some(vals) = values {
            if vals.len() != terms {
                return None;
            }
            out_values[term_cursor..term_cursor + terms].copy_from_slice(vals);
        } else {
            out_values[term_cursor..term_cursor + terms].fill(1.0);
        }
        row_cursor += rows;
        term_cursor += terms;
    }
    out_offsets[row_cursor] = from_u32(term_cursor as u32);
    Some((row_cursor, term_cursor))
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
pub(crate) unsafe fn pack_csr_u32(
    parts: &[Part],
    offsets: *mut u32,
    offsets_len: usize,
    indices: *mut u32,
    indices_len: usize,
    weights: *mut f32,
    weights_len: usize,
) -> usize {
    pack_csr(
        parts,
        offsets,
        offsets_len,
        indices,
        indices_len,
        weights,
        weights_len,
    )
}

/// Same buffer contract as spire_pack_csr, with either wire or device index width.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn pack_csr<T: From<u32>>(
    parts: &[Part],
    offsets: *mut T,
    offsets_len: usize,
    indices: *mut T,
    indices_len: usize,
    weights: *mut f32,
    weights_len: usize,
) -> usize {
    if offsets.is_null() || offsets_len == 0 {
        return 1;
    }
    let (mut row, mut term) = (0usize, 0usize);
    offsets.write(T::from(0));
    for (index, part) in parts.iter().enumerate() {
        let error = index + 1;
        if !matches!(part.offset_width, 2 | 4)
            || !matches!(part.index_width, 2 | 4)
            || part.offsets.is_null()
            || (part.terms > 0 && (part.indices.is_null() || indices.is_null()))
            || (part.weight_count > 0 && part.weights.is_null())
        {
            return error;
        }
        if part.terms > u32::MAX as usize - term
            || part.rows > offsets_len - 1 - row
            || part.terms > indices_len - term
            || (!weights.is_null() && part.terms > weights_len - term)
        {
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
        if part.terms > 0 {
            if part.index_width == 4 && size_of::<T>() == 4 {
                ptr::copy_nonoverlapping(part.indices, indices.add(term).cast(), part.terms * 4);
            } else {
                for i in 0..part.terms {
                    indices
                        .add(term + i)
                        .write(T::from(unsigned(part.indices, part.index_width, i)));
                }
            }
        }
        if !weights.is_null() {
            let out = weights.add(term);
            if part.weight_count != 0 {
                if part.weight_count != part.terms {
                    return error;
                }
                if part.terms > 0 {
                    ptr::copy_nonoverlapping(part.weights.cast::<u8>(), out.cast(), part.terms * 4);
                }
            } else {
                for i in 0..part.terms {
                    out.add(i).write(1.0);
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
    pub(crate) source: *const i64,
    pub(crate) count: usize,
    pub(crate) start: i64,
    pub(crate) stop: i64,
}

/// # Safety
/// Spans describe contiguous i64 inputs. The exclusive output has space for
/// their combined length. A negative stop denotes a literal (no row lookup).
pub(crate) unsafe fn relocate_spans(
    spans: &[Span],
    mut output: *mut i64,
    output_len: usize,
) -> usize {
    if spans.is_empty() {
        return 0;
    }
    let mut written = 0usize;
    for (index, span) in spans.iter().enumerate() {
        if span.count > output_len - written
            || (span.count > 0 && (span.source.is_null() || output.is_null()))
        {
            return index + 1;
        }
        if span.stop < 0 {
            if span.count > 0 {
                ptr::copy_nonoverlapping(span.source.cast::<u8>(), output.cast(), span.count * 8);
            }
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
        written += span.count;
    }
    0
}
