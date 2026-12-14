//! Single event-loop owner. Only opaque request IDs cross the ABI.
use std::collections::VecDeque;

pub struct Ready(VecDeque<(usize, usize, f64)>);

#[no_mangle]
pub extern "C" fn training_ready_new() -> *mut Ready {
    Box::into_raw(Box::new(Ready(VecDeque::new())))
}

#[no_mangle]
pub unsafe extern "C" fn training_ready_drop(queue: *mut Ready) {
    drop(Box::from_raw(queue))
}

#[no_mangle]
pub unsafe extern "C" fn training_ready_push(
    queue: &mut Ready,
    key: usize,
    work: usize,
    time: f64,
) {
    queue.0.push_back((key, work, time));
}

// A head larger than the budget must progress by itself. Later requests never overtake it.
#[no_mangle]
pub unsafe extern "C" fn training_ready_take(
    queue: &mut Ready,
    width: usize,
    budget: usize,
    cutoff: f64,
    out: *mut usize,
) -> usize {
    let Some(&(_, _, oldest)) = queue.0.front() else {
        return 0;
    };
    let mut used = 0usize;
    let mut count = 0;
    let mut full = false;
    for &(_, work, _) in queue.0.iter().take(width) {
        if count > 0 && work > budget - used {
            full = true;
            break;
        }
        used += work;
        count += 1;
        if used >= budget {
            full = true;
            break;
        }
    }
    if !full && count < width && oldest > cutoff {
        return 0;
    }
    for (i, (id, _, _)) in queue.0.drain(..count).enumerate() {
        out.add(i).write(id);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capacity_work_and_tail() {
        let mut q = Ready(VecDeque::from([
            (2, 3, 1.),
            (1, 4, 2.),
            (4, 9, 3.),
            (5, 1, 4.),
        ]));
        let mut ids = [0; 4];
        unsafe {
            assert_eq!(training_ready_take(&mut q, 4, 6, 0., ids.as_mut_ptr()), 1);
            assert_eq!(ids[0], 2);
            assert_eq!(training_ready_take(&mut q, 1, 8, 0., ids.as_mut_ptr()), 1);
            assert_eq!(ids[0], 1);
            assert_eq!(training_ready_take(&mut q, 4, 8, 0., ids.as_mut_ptr()), 1);
            assert_eq!(ids[0], 4);
            assert_eq!(training_ready_take(&mut q, 4, 8, 3., ids.as_mut_ptr()), 0);
            assert_eq!(training_ready_take(&mut q, 4, 8, 4., ids.as_mut_ptr()), 1);
            assert_eq!(ids[0], 5);
            assert!(q.0.is_empty());
        }
    }
}
