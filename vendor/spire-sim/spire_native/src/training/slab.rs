//! Synchronous packing into caller-owned storage. The host allocator (including
//! the CUDA pinned allocator) and all stream lifetime decisions stay in PyTorch.
use std::ptr;

#[repr(C)]
pub struct Column {
    pub(crate) data: *const u8,
    pub(crate) len: usize,
    // Integer widths are signed for signed inputs. Zero denotes FP32.
    pub(crate) kind: i64,
}

/// # Safety
/// Each descriptor references len readable contiguous native-endian elements
/// of the declared type. The aligned output is exclusive for capacity bytes
/// and disjoint from the descriptors and their sources. No pointers escape.
pub(crate) unsafe fn pack_slab(
    columns: &[Column],
    output: *mut u8,
    capacity: usize,
) -> usize {
    if columns.is_empty() {
        return 0;
    }
    let mut cursor = 0;
    let mut floats = false;
    for (index, col) in columns.iter().enumerate() {
        let width = if col.kind == 0 { 4 } else { 8 };
        if col.len > (capacity - cursor) / width
            || (floats && col.kind != 0)
            || (col.len > 0 && (col.data.is_null() || output.is_null()))
        {
            return index + 1;
        }
        if col.len == 0 {
            if !matches!(col.kind, 0 | -8 | 1 | 2 | 4 | -1 | -2 | -4) {
                return index + 1;
            }
            floats |= col.kind == 0;
            continue;
        }
        let dest = output.add(cursor);
        let bytes = col.len * width;
        match col.kind {
            0 | -8 => {
                floats |= col.kind == 0;
                ptr::copy_nonoverlapping(col.data, dest, bytes);
            }
            1 => widen::<u8>(col, dest),
            2 => widen::<u16>(col, dest),
            4 => widen::<u32>(col, dest),
            -1 => widen::<i8>(col, dest),
            -2 => widen::<i16>(col, dest),
            -4 => widen::<i32>(col, dest),
            _ => return index + 1,
        }
        cursor += bytes;
    }
    0
}

unsafe fn widen<T: Into<i64>>(col: &Column, dest: *mut u8) {
    let src = col.data.cast::<T>();
    for i in 0..col.len {
        dest.cast::<i64>()
            .add(i)
            .write_unaligned(src.add(i).read_unaligned().into());
    }
}

/// # Safety
/// Same contract as spire_pack_csr, with i64 offsets and indices in the
/// caller's slab. Weights follow the last integer column of the entire slab.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn pack_slab_csr(
    parts: &[super::batch::Part],
    offsets: *mut i64,
    offsets_len: usize,
    indices: *mut i64,
    indices_len: usize,
    weights: *mut f32,
    weights_len: usize,
) -> usize {
    super::batch::pack_csr(
        parts,
        offsets,
        offsets_len,
        indices,
        indices_len,
        weights,
        weights_len,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_columns_respect_bounds_and_alignment() {
        let signed = [-7i32, 11];
        let values = [0.5f32];
        let columns = [
            Column {
                data: signed.as_ptr().cast(),
                len: 2,
                kind: -4,
            },
            Column {
                data: values.as_ptr().cast(),
                len: 1,
                kind: 0,
            },
        ];
        let mut out = [0i64; 3];
        unsafe {
            let dst = out.as_mut_ptr().cast();
            assert_eq!(pack_slab(&columns, dst, 19), 2);
            assert_eq!(out, [-7, 11, 0]);
            assert_eq!(pack_slab(&columns, dst, 20), 0);
            assert_eq!(dst.add(16).cast::<f32>().read(), 0.5);
        }
    }
}
