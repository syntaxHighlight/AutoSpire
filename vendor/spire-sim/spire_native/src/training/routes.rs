//! Borrow published frames and actor layout. The model owns the resulting columns.
use super::{frame::Frame, rows::Rows, scene::Layout, session::Published};
use std::slice;

#[repr(C)]
pub(crate) struct Symbols {
    pub(crate) travel: u32,
    pub(crate) row: i32,
    pub(crate) col: i32,
}

// Column order matches the static Actor and the eager operand encoder.
// Category has no native records, but keeps its slot in the common layout.
type Groups = [Vec<[i32; 3]>; 5];

pub(crate) fn routes(
    frame: &Frame,
    layout: Option<&Layout>,
    symbols: &Symbols,
    ordinal: Option<usize>,
    output: &mut [i32],
) -> Option<()> {
    let (counts, data) = output.split_at_mut_checked(5)?;
    counts.fill(0);
    let operations = &frame.operations;
    let (ops, mut operands) = data.split_at_mut_checked(if ordinal.is_some() {
        1
    } else {
        operations.len()
    })?;
    if let Some(n) = ordinal {
        ops[0] = i32::try_from(*operations.get(n)?).ok()?;
    } else {
        for (dst, op) in ops.iter_mut().zip(operations) {
            *dst = i32::try_from(*op).ok()?;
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
            let owner = if ordinal.is_some() { 0 } else { n as i32 };
            let (group, value) = if scalar != 0 {
                if rank && role == symbols.col {
                    col = Some(value);
                    continue;
                }
                if rank && role == symbols.row {
                    row = Some(value);
                }
                (2, value)
            } else if ordinal.is_some() {
                (0, groups[0].len() as i32)
            } else {
                let scene = layout?;
                let pos = *scene.positions.get(value as usize)?;
                if pos >= 0 {
                    (0, pos as i32)
                } else {
                    let input = match &scene.actor_inputs {
                        Some(inputs) => inputs.binary_search(&i64::from(value)).ok()? as i32,
                        None => value,
                    };
                    (1, input)
                }
            };
            groups[group].push([owner, role, value]);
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
        groups[4].push([n as i32, symbols.col, rank]);
        rank += 1;
    }
    for (count, group) in counts.iter_mut().zip(groups) {
        *count = group.len() as i32;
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

pub(crate) fn append_routes(
    frame: &Frame,
    layout: Option<&Layout>,
    symbols: &Symbols,
    ordinal: Option<usize>,
    out: &mut Vec<i32>,
) -> Option<()> {
    let count = if ordinal.is_some() {
        1
    } else {
        frame.operations.len()
    };
    let start = out.len();
    out.resize(start + 5 + count + 3 * frame.operands.len(), 0);
    routes(frame, layout, symbols, ordinal, &mut out[start..])?;
    let used = 5 + count + 3 * out[start..start + 5].iter().sum::<i32>() as usize;
    out.truncate(start + used);
    Some(())
}

pub(crate) type ActionKinds<'a> = [(&'a [i32], &'a [i32], &'a [i32]); 5];

/// Five counts precede operations and (owner, role, value) columns per kind.
/// Both the root and the settled action consume this buffer without copying.
#[cfg(feature = "python")]
pub(crate) fn action_columns(raw: &[i32]) -> Option<(&[i32], ActionKinds<'_>)> {
    let (counts, data) = raw.split_at_checked(5)?;
    let operands = counts.iter().map(|&n| i64::from(n)).sum::<i64>();
    let width = data
        .len()
        .checked_sub(usize::try_from(3 * operands).ok()?)?;
    let (operations, mut operands) = data.split_at(width);
    let mut kinds = [(&[][..], &[][..], &[][..]); 5];
    for (kind, &count) in kinds.iter_mut().zip(counts) {
        let n = usize::try_from(count).ok()?;
        *kind = (
            operands.split_off(..n)?,
            operands.split_off(..n)?,
            operands.split_off(..n)?,
        );
    }
    Some((operations, kinds))
}

// Safety: caller keeps frame and layout alive and lends a unique output buffer.
#[no_mangle]
pub(super) unsafe extern "C" fn training_action_routes(
    frame: &Published,
    layout: *const Layout,
    symbols: &Symbols,
    ordinal: i64,
    output: *mut i32,
    size: usize,
) -> bool {
    routes(
        &frame.frame,
        layout.as_ref(),
        symbols,
        usize::try_from(ordinal).ok(),
        slice::from_raw_parts_mut(output, size),
    )
    .is_some()
}

// A single allocation owns both spans: offsets, indices, then f32 coefficients.
// Compute the exact term count first so repeated rows never overrun the buffer.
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

pub(crate) fn select_indices<T: Copy + TryInto<usize>>(
    rows: &Rows,
    selected: &[T],
) -> Option<Box<[u32]>> {
    let mut data = Vec::new();
    append_indices(rows, selected, &mut data, std::convert::identity)?;
    Some(data.into_boxed_slice())
}

// Write straight into the destination column. The scene uses signed words,
// while standalone CSR allocations use u32. Preserve all coefficient bits.
pub(crate) fn append_indices<T: Copy + TryInto<usize>, Word: Copy>(
    rows: &Rows,
    selected: &[T],
    out: &mut Vec<Word>,
    word: impl Fn(u32) -> Word,
) -> Option<()> {
    let row_count = rows.offsets.len().checked_sub(1)?;
    let mut total = 0u32;
    for &index in selected {
        let i = index.try_into().ok()?;
        if i >= row_count {
            return None;
        }
        total = total.checked_add(rows.offsets[i + 1] - rows.offsets[i])?;
    }
    let offset_count = selected.len() + 1;
    let start = out.len();
    let words = offset_count + 2 * total as usize;
    out.reserve_exact(words);
    out.resize(start + words, word(0));
    let (offsets, terms) = out[start..].split_at_mut(offset_count);
    let (ids, weights) = terms.split_at_mut(total as usize);
    let mut ends = offsets[1..].iter_mut();
    let mut cursor = 0usize;
    for &index in selected {
        let i = index.try_into().ok()?;
        let source = rows.offsets[i] as usize..rows.offsets[i + 1] as usize;
        let end = cursor + source.len();
        for (dst, &id) in ids[cursor..end]
            .iter_mut()
            .zip(&rows.indices[source.clone()])
        {
            *dst = word(id);
        }
        for (dst, weight) in weights[cursor..end].iter_mut().zip(&rows.weights[source]) {
            *dst = word(weight.to_bits());
        }
        *ends.next()? = word(end as u32);
        cursor = end;
    }
    Some(())
}

#[cfg(feature = "python")]
pub(crate) fn select_rows_raw(frame: &Published, selected: &[i32]) -> Option<(usize, usize)> {
    retain_csr(frame, select_indices(&frame.frame.rows, selected)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actor_rows_append_after_routes_without_changing_coefficient_bits() {
        let rows = Rows {
            offsets: vec![0, 1, 1, 3],
            indices: vec![u32::MAX, 6, 7],
            weights: vec![-0., 1., -2.],
        };
        let mut data = vec![4, 5];
        append_indices(&rows, &[2, 1, 0, 0], &mut data, u32::cast_signed).unwrap();
        assert_eq!(&data[..11], &[4, 5, 0, 2, 2, 3, 4, 6, 7, -1, -1]);
        assert_eq!(
            &data[11..],
            &[1f32, -2., -0., -0.].map(|x| x.to_bits().cast_signed())
        );
        assert!(append_indices(&rows, &[-1], &mut data, u32::cast_signed).is_none());
    }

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
    fn settled_operands_follow_the_executed_ordinal() {
        let mut f = Frame::default();
        f.operations = vec![5, 6];
        f.operands = vec![[0, 1, 0, 3], [1, 2, 0, 7], [1, 3, 1, 9], [1, 4, 0, 2]];
        let s = Symbols {
            travel: 6,
            row: 3,
            col: 4,
        };
        let mut out = [0; 15];
        routes(&f, None, &s, Some(1), &mut out).unwrap();
        assert_eq!(out, [2, 0, 1, 0, 0, 6, 0, 0, 2, 4, 0, 1, 0, 3, 9]);
        routes(&f, None, &s, Some(0), &mut out).unwrap();
        assert_eq!(&out[..9], &[1, 0, 0, 0, 0, 5, 0, 1, 0]);
        assert!(routes(&f, None, &s, Some(2), &mut out).is_none());
    }
}
