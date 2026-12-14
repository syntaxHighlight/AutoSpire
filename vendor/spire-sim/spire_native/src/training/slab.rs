//! Synchronous packing into caller-owned storage. The host allocator (including
//! the CUDA pinned allocator) and all stream lifetime decisions stay in PyTorch.
use std::{ptr, slice};

#[repr(C)]
pub struct Column {
    data: *const u8,
    len: usize,
    // Integer widths are signed for signed inputs. Zero denotes FP32.
    kind: i64,
}

/// # Safety
/// Each descriptor references len readable contiguous native-endian elements
/// of the declared type. The aligned output is exclusive for capacity bytes
/// and disjoint from the descriptors and their sources. No pointers escape.
#[no_mangle]
pub unsafe extern "C" fn spire_pack_slab(
    columns: *const Column,
    count: usize,
    output: *mut u8,
    capacity: usize,
) -> usize {
    let mut cursor = 0;
    let mut floats = false;
    for (index, col) in slice::from_raw_parts(columns, count).iter().enumerate() {
        let width = if col.kind == 0 { 4 } else { 8 };
        if col.len > (capacity - cursor) / width || (floats && col.kind != 0) {
            return index + 1;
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
            .write(src.add(i).read_unaligned().into());
    }
}

/// # Safety
/// Same contract as spire_pack_csr, with i64 offsets and indices in the
/// caller's slab. Weights follow the last integer column of the entire slab.
#[no_mangle]
pub unsafe extern "C" fn spire_pack_slab_csr(
    parts: *const super::batch::Part,
    count: usize,
    offsets: *mut i64,
    indices: *mut i64,
    weights: *mut f32,
) -> usize {
    super::batch::pack_csr(
        slice::from_raw_parts(parts, count),
        offsets,
        indices,
        weights,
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
            assert_eq!(spire_pack_slab(columns.as_ptr(), 2, dst, 19), 2);
            assert_eq!(out, [-7, 11, 0]);
            assert_eq!(spire_pack_slab(columns.as_ptr(), 2, dst, 20), 0);
            assert_eq!(dst.add(16).cast::<f32>().read(), 0.5);
        }
    }
}
