//! Borrow published frames and actor layout. The model owns the resulting columns.
use super::{frame::Frame, rows::Rows, scene::Layout, session::Published};
use std::slice;

#[repr(C)]
pub(crate) struct Symbols {
    pub(crate) travel: u32,
    pub(crate) row: i32,
    pub(crate) col: i32,
    pub(crate) choice: u32,
}

// Index 0..4: row, scalar, position, preview. Native frames never emit categories.
type Groups = [Vec<[i64; 3]>; 4];

pub(crate) fn routes(
    frame: &Frame,
    layout: Option<&Layout>,
    symbols: &Symbols,
    ordinal: Option<usize>,
    choice: bool,
    output: &mut [i64],
) -> Option<()> {
    let (counts, data) = output.split_at_mut_checked(4)?;
    counts.fill(0);
    if choice {
        if ordinal.is_some_and(|n| n != 0) {
            return None;
        }
        *data.first_mut()? = symbols.choice.into();
        return Some(());
    }
    let operations = &frame.operations;
    let (ops, mut operands) = data.split_at_mut_checked(if ordinal.is_some() {
        1
    } else {
        operations.len()
    })?;
    if let Some(n) = ordinal {
        ops[0] = (*operations.get(n)?).into();
    } else {
        for (dst, op) in ops.iter_mut().zip(operations) {
            *dst = (*op).into();
        }
    }
    let mut groups = Groups::default();
    let mut travel = Vec::new();
    let mut records = frame.operands.iter().peekable();
    for (n, &op) in operations.iter().enumerate() {
        let rank = ordinal.is_none() && op == symbols.travel;
        let (mut row, mut col) = (None, None);
        while let Some(&[_, role, scalar, value]) =
            records.next_if(|record| record[0] as usize == n)
        {
            if ordinal.is_some_and(|selected| selected != n) {
                continue;
            }
            let owner = if ordinal.is_some() { 0 } else { n as i64 };
            let (group, value) = if scalar != 0 {
                if rank && role == symbols.col {
                    col = Some(value);
                    continue;
                }
                if rank && role == symbols.row {
                    row = Some(value);
                }
                (1, i64::from(value))
            } else if ordinal.is_some() {
                (0, groups[0].len() as i64)
            } else {
                let scene = layout?;
                let pos = *scene.positions.get(value as usize)?;
                if pos >= 0 {
                    (0, pos)
                } else {
                    let input = match &scene.actor_inputs {
                        Some(inputs) => inputs.binary_search(&i64::from(value)).ok()? as i64,
                        None => i64::from(value),
                    };
                    (3, input)
                }
            };
            groups[group].push([owner, role.into(), value]);
        }
        if rank {
            travel.push((row?, col?, n));
        }
    }
    if records.next().is_some() {
        return None;
    }
    travel.sort_unstable();
    let mut floor = None;
    let mut rank = 0;
    for (row, _, n) in travel {
        if floor != Some(row) {
            floor = Some(row);
            rank = 0;
        }
        groups[2].push([n as i64, symbols.col.into(), rank]);
        rank += 1;
    }
    for (count, group) in counts.iter_mut().zip(groups) {
        *count = group.len() as i64;
        for column in 0..3 {
            let (values, tail) = operands.split_at_mut_checked(group.len())?;
            for (dst, record) in values.iter_mut().zip(&group) {
                *dst = record[column];
            }
            operands = tail;
        }
    }
    Some(())
}

#[cfg(feature = "python")]
pub(crate) fn routes_vec(
    frame: &Frame,
    layout: Option<&Layout>,
    symbols: &Symbols,
    ordinal: Option<usize>,
    choice: bool,
) -> Option<Vec<i64>> {
    let count = if choice || ordinal.is_some() {
        1
    } else {
        frame.operations.len()
    };
    let capacity = if choice { 0 } else { frame.operands.len() };
    let mut out = vec![0i64; 4 + count + 3 * capacity];
    routes(frame, layout, symbols, ordinal, choice, &mut out)?;
    let used = 4 + count + 3 * (out[0] + out[1] + out[2] + out[3]) as usize;
    out.truncate(used);
    Some(out)
}

// Safety: caller keeps frame and layout alive and lends a unique output buffer.
#[no_mangle]
pub(super) unsafe extern "C" fn training_action_routes(
    frame: &Published,
    layout: *const Layout,
    symbols: &Symbols,
    ordinal: i64,
    choice: bool,
    output: *mut i64,
    size: usize,
) -> bool {
    routes(
        &frame.frame,
        layout.as_ref(),
        symbols,
        usize::try_from(ordinal).ok(),
        choice,
        slice::from_raw_parts_mut(output, size),
    )
    .is_some()
}

// A single allocation owns both spans: offsets, indices, then f32 coefficients.
// Compute the exact term count first so repeated picks never overrun the buffer.
pub(crate) fn compact(spans: [(&Rows, &[u32]); 2]) -> Option<Box<[u32]>> {
    let mut total = 0u32;
    for (rows, selected) in spans {
        for &index in selected {
            let i = index as usize;
            total = total.checked_add(rows.offsets.get(i + 1)? - rows.offsets[i])?;
        }
    }
    let offset_count = spans[0].1.len() + spans[1].1.len() + 1;
    let mut data = vec![0; offset_count + 2 * total as usize].into_boxed_slice();
    let (offsets, terms) = data.split_at_mut(offset_count);
    let (ids, weights) = terms.split_at_mut(total as usize);
    let mut ends = offsets[1..].iter_mut();
    let mut cursor = 0;
    for (rows, selected) in spans {
        for &index in selected {
            let i = index as usize;
            let source = rows.offsets[i] as usize..rows.offsets[i + 1] as usize;
            let end = cursor + source.len();
            ids[cursor..end].copy_from_slice(&rows.indices[source.clone()]);
            for (dst, weight) in weights[cursor..end].iter_mut().zip(&rows.weights[source]) {
                *dst = weight.to_bits();
            }
            *ends.next()? = end as u32;
            cursor = end;
        }
    }
    Some(data)
}

// Safety: the two published frames and both index slices live through this call.
#[no_mangle]
pub(super) unsafe extern "C" fn training_compact_history(
    before: &Published,
    old: *const u32,
    old_count: usize,
    after: &Published,
    new: *const u32,
    new_count: usize,
    size: &mut usize,
) -> *mut u32 {
    let Some(data) = compact([
        (&before.frame.rows, slice::from_raw_parts(old, old_count)),
        (&after.frame.rows, slice::from_raw_parts(new, new_count)),
    ]) else {
        return std::ptr::null_mut();
    };
    let Some((ptr, len)) = retain_csr(before, data) else {
        *size = 0;
        return std::ptr::null_mut();
    };
    *size = len;
    ptr as *mut u32
}

// All CSR views, including the two history slices, borrow one publication.
pub(crate) fn retain_csr(frame: &Published, data: Box<[u32]>) -> Option<(usize, usize)> {
    let view = (data.as_ptr() as usize, data.len());
    let bytes = std::mem::size_of_val(&*data);
    frame.retain(data, bytes)?;
    Some(view)
}

pub(crate) fn select_i64(rows: &Rows, selected: &[i64]) -> Option<Box<[u32]>> {
    let row_count = rows.offsets.len().checked_sub(1)?;
    let mut total = 0u32;
    for &index in selected {
        let i = usize::try_from(index).ok()?;
        if i >= row_count {
            return None;
        }
        total = total.checked_add(rows.offsets[i + 1] - rows.offsets[i])?;
    }
    let offset_count = selected.len() + 1;
    let mut data = vec![0u32; offset_count + 2 * total as usize].into_boxed_slice();
    let (offsets, terms) = data.split_at_mut(offset_count);
    let (ids, weights) = terms.split_at_mut(total as usize);
    let mut ends = offsets[1..].iter_mut();
    let mut cursor = 0usize;
    for &index in selected {
        let i = index as usize;
        let source = rows.offsets[i] as usize..rows.offsets[i + 1] as usize;
        let end = cursor + source.len();
        ids[cursor..end].copy_from_slice(&rows.indices[source.clone()]);
        for (dst, weight) in weights[cursor..end].iter_mut().zip(&rows.weights[source]) {
            *dst = weight.to_bits();
        }
        *ends.next()? = end as u32;
        cursor = end;
    }
    Some(data)
}

#[cfg(feature = "python")]
pub(crate) fn select_rows_raw(frame: &Published, selected: &[i64]) -> Option<(usize, usize)> {
    retain_csr(frame, select_i64(&frame.frame.rows, selected)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_preserves_order_repetitions_and_coefficient_bits() {
        let rows = Rows {
            offsets: vec![0, 1, 1, 3],
            indices: vec![5, 6, 7],
            weights: vec![-0., 1., -2.],
        };
        let data = compact([(&rows, &[2, 1, 2]), (&rows, &[0])]).unwrap();
        assert_eq!(&data[..10], &[0, 2, 2, 4, 5, 6, 7, 6, 7, 5]);
        assert_eq!(&data[10..], &[1f32, -2., 1., -2., -0.].map(f32::to_bits));
        assert!(compact([(&rows, &[]), (&rows, &[3])]).is_none());
        assert_eq!(&*compact([(&rows, &[]), (&rows, &[])]).unwrap(), &[0]);
    }

    #[test]
    fn settled_operands_and_choice_root() {
        let mut f = Frame::default();
        f.operations = vec![5, 6];
        f.operands = vec![[0, 1, 0, 3], [1, 2, 0, 7], [1, 3, 1, 9], [1, 4, 0, 2]];
        let s = Symbols {
            travel: 6,
            row: 3,
            col: 4,
            choice: 8,
        };
        let mut out = [0; 14];
        routes(&f, None, &s, Some(1), false, &mut out).unwrap();
        assert_eq!(out, [2, 1, 0, 0, 6, 0, 0, 2, 4, 0, 1, 0, 3, 9]);
        routes(&f, None, &s, Some(0), true, &mut out).unwrap();
        assert_eq!(&out[..5], &[0, 0, 0, 0, 8]);
        assert!(routes(&f, None, &s, Some(2), false, &mut out).is_none());
    }
}
