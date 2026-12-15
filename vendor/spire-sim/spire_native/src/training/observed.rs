//! Differences compare published CSR rows by section position, independent of
//! stable entity continuity and the intervening forced simulator commands.
use super::{frame::Frame, rows::Rows};

#[derive(Default)]
pub(crate) struct Observed {
    // [absolute row, transition-local section slot, position within section]
    pub before: Vec<[u32; 3]>,
    pub after: Vec<[u32; 3]>,
}

fn terms(rows: &Rows, row: u32) -> (&[u32], &[f32]) {
    let row = row as usize;
    let span = rows.offsets[row] as usize..rows.offsets[row + 1] as usize;
    (&rows.indices[span.clone()], &rows.weights[span])
}

impl Observed {
    pub fn between(before: &Frame, after: &Frame) -> Self {
        // First appearance in the old frame fixes a slot, even if the section
        // disappears. New sections follow in their published order.
        let mut sections = Vec::with_capacity(before.sections.len());
        let mut offset = 0;
        for &[id, count] in &before.sections {
            sections.push((id, offset..offset + count, 0..0));
            offset += count;
        }
        offset = 0;
        for &[id, count] in &after.sections {
            let span = offset..offset + count;
            if let Some((_, _, new)) = sections.iter_mut().find(|s| s.0 == id) {
                *new = span;
            } else {
                sections.push((id, 0..0, span));
            }
            offset += count;
        }

        let mut out = Self::default();
        for (slot, (_, old, new)) in sections.into_iter().enumerate() {
            let slot = slot as u32;
            let shared = old.len().min(new.len()) as u32;
            for i in 0..shared {
                if terms(&before.rows, old.start + i) != terms(&after.rows, new.start + i) {
                    out.before.push([old.start + i, slot, i]);
                    out.after.push([new.start + i, slot, i]);
                }
            }
            for row in old.start + shared..old.end {
                out.before.push([row, slot, row - old.start]);
            }
            for row in new.start + shared..new.end {
                out.after.push([row, slot, row - new.start]);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_terms_at_local_positions_in_first_seen_section_order() {
        let mut before = Frame::default();
        before.sections = vec![[8, 4], [4, 1], [3, 1]];
        before.rows = Rows {
            offsets: vec![0, 1, 3, 4, 5, 6, 7],
            indices: vec![1, 2, 3, 4, 5, 6, 7],
            weights: vec![1.0; 7],
        };
        let mut after = Frame::default();
        after.sections = vec![[9, 1], [3, 2], [8, 3]];
        after.rows = Rows {
            offsets: vec![0, 1, 2, 3, 4, 5, 6],
            indices: vec![10, 8, 9, 1, 2, 4],
            weights: vec![1.0, 1.0, 1.0, 1.0, 1.0, 2.0],
        };
        let diff = Observed::between(&before, &after);
        assert_eq!(
            diff.before,
            [[1, 0, 1], [2, 0, 2], [3, 0, 3], [4, 1, 0], [5, 2, 0]]
        );
        assert_eq!(
            diff.after,
            [[4, 0, 1], [5, 0, 2], [1, 2, 0], [2, 2, 1], [0, 3, 0]]
        );
        let unchanged = Observed::between(&before, &before);
        assert!(unchanged.before.is_empty() && unchanged.after.is_empty());
        let terminal = Observed::between(&after, &Frame::default());
        assert_eq!(terminal.before.len(), 6);
        assert!(terminal.after.is_empty());
    }
}
