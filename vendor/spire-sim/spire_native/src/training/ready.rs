//! Single event-loop owner. Only opaque request IDs cross the ABI.
use std::collections::VecDeque;

#[derive(Default)]
pub struct Ready(VecDeque<(usize, usize, f64)>);

impl Ready {
    pub(crate) fn new() -> Self {
        Self(VecDeque::new())
    }

    pub(crate) fn push(&mut self, key: usize, work: usize, time: f64) {
        self.0.push_back((key, work, time));
    }

    // A head larger than the budget must progress by itself. Later requests never overtake it.
    pub(crate) fn take(&mut self, width: usize, budget: usize, cutoff: f64) -> Vec<usize> {
        let Some(&(_, _, oldest)) = self.0.front() else {
            return Vec::new();
        };
        let mut used = 0usize;
        let mut count = 0;
        let mut full = false;
        for &(_, work, _) in self.0.iter().take(width) {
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
            return Vec::new();
        }
        self.0.drain(..count).map(|(id, _, _)| id).collect()
    }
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
        assert_eq!(q.take(4, 6, 0.), vec![2]);
        assert_eq!(q.take(1, 8, 0.), vec![1]);
        assert_eq!(q.take(4, 8, 0.), vec![4]);
        assert!(q.take(4, 8, 3.).is_empty());
        assert_eq!(q.take(4, 8, 4.), vec![5]);
        assert!(q.0.is_empty());
    }
}
