//! Borrow published frames and actor layout. The model owns the resulting columns.
use super::{
    frame::{ActionSubtype, Frame},
    rows::Rows,
    scene::Layout,
    schema::Operation,
    session::Published,
};

#[repr(C)]
pub(crate) struct Symbols {
    pub(crate) travel: u32,
    pub(crate) row: i32,
    pub(crate) col: i32,
}

// Column order matches the static Actor and the eager operand encoder:
// visible rows, previews, scalars, and map positions.
pub(crate) const ACTION_KINDS: usize = 4;

#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub(crate) struct OperandColumns {
    pub(crate) owners: Vec<i32>,
    pub(crate) roles: Vec<i32>,
    pub(crate) values: Vec<i32>,
}

impl OperandColumns {
    pub(crate) fn push(&mut self, owner: i32, role: i32, value: i32) {
        self.owners.push(owner);
        self.roles.push(role);
        self.values.push(value);
    }

    pub(crate) fn len(&self) -> usize {
        self.owners.len()
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        (self.owners.capacity() + self.roles.capacity() + self.values.capacity()) * size_of::<i32>()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ActionRoutesData {
    pub(crate) operations: Vec<i32>,
    pub(crate) group_ids: Vec<i32>,
    pub(crate) groups: [OperandColumns; ACTION_KINDS],
}

impl ActionRoutesData {
    pub(crate) fn is_empty(&self) -> bool {
        self.operations.is_empty()
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        (self.operations.capacity() + self.group_ids.capacity()) * size_of::<i32>()
            + self
                .groups
                .iter()
                .map(OperandColumns::heap_bytes)
                .sum::<usize>()
    }

    #[cfg(feature = "python")]
    pub(crate) fn as_kinds(&self) -> ActionKinds<'_> {
        [
            (
                &self.groups[0].owners,
                &self.groups[0].roles,
                &self.groups[0].values,
            ),
            (
                &self.groups[1].owners,
                &self.groups[1].roles,
                &self.groups[1].values,
            ),
            (
                &self.groups[2].owners,
                &self.groups[2].roles,
                &self.groups[2].values,
            ),
            (
                &self.groups[3].owners,
                &self.groups[3].roles,
                &self.groups[3].values,
            ),
        ]
    }
}

/// Dense decision-local IDs in first-occurrence order, with no ordinal permutation.
fn action_groups(frame: &Frame) -> Vec<i32> {
    let hierarchical = frame.in_combat || frame.operations.iter().any(|&op| {
        matches!(
            Operation::ALL.get(op as usize),
            Some(
                Operation::PlayCard
                    | Operation::EndTurn
                    | Operation::TakeCardReward
                    | Operation::TakeReward
                    | Operation::ChooseRewardAlternative
                    | Operation::LeaveRewards
                    | Operation::TakeTreasureRelic
                    | Operation::Travel
                    | Operation::BuyItem
            )
        )
    });
    if !hierarchical {
        return vec![0; frame.operations.len()];
    }
    let mut keys = Vec::new();
    frame.operations.iter().enumerate().map(|(i, &op)| {
        let subtype = frame.action_subtypes.get(i).copied().unwrap_or(ActionSubtype::Other);
        let key = (op, subtype);
        let group = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
            keys.push(key);
            keys.len() - 1
        });
        group as i32
    }).collect()
}

pub(crate) fn build_routes(
    frame: &Frame,
    layout: Option<&Layout>,
    symbols: &Symbols,
    ordinal: Option<usize>,
) -> Option<ActionRoutesData> {
    let operations = if let Some(n) = ordinal {
        vec![i32::try_from(*frame.operations.get(n)?).ok()?]
    } else {
        frame
            .operations
            .iter()
            .map(|&op| i32::try_from(op).ok())
            .collect::<Option<Vec<_>>>()?
    };
    let mut groups: [OperandColumns; ACTION_KINDS] = Default::default();
    let mut travel = Vec::new();
    let mut records = frame.operands.iter().peekable();
    for (n, &op) in frame.operations.iter().enumerate() {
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
            groups[group].push(owner, role, value);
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
        groups[3].push(n as i32, symbols.col, rank);
        rank += 1;
    }
    let group_ids = if ordinal.is_some() { vec![0] } else { action_groups(frame) };
    Some(ActionRoutesData { operations, group_ids, groups })
}

pub(crate) type ActionKinds<'a> = [(&'a [i32], &'a [i32], &'a [i32]); ACTION_KINDS];

// All CSR views borrow one publication.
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
    fn settled_operands_follow_the_executed_ordinal() {
        let mut f = Frame::default();
        f.operations = vec![5, 6];
        f.operands = vec![[0, 1, 0, 3], [1, 2, 0, 7], [1, 3, 1, 9], [1, 4, 0, 2]];
        let s = Symbols {
            travel: 6,
            row: 3,
            col: 4,
        };
        let r1 = build_routes(&f, None, &s, Some(1)).unwrap();
        assert_eq!(r1.operations, vec![6]);
        assert_eq!(r1.groups[0].owners, vec![0, 0]);
        assert_eq!(r1.groups[0].roles, vec![2, 4]);
        assert_eq!(r1.groups[0].values, vec![0, 1]);
        assert_eq!(r1.groups[1].len(), 0);
        assert_eq!(r1.groups[2].owners, vec![0]);
        assert_eq!(r1.groups[2].roles, vec![3]);
        assert_eq!(r1.groups[2].values, vec![9]);
        assert_eq!(r1.groups[3].len(), 0);

        let r0 = build_routes(&f, None, &s, Some(0)).unwrap();
        assert_eq!(r0.operations, vec![5]);
        assert_eq!(r0.groups[0].owners, vec![0]);
        assert_eq!(r0.groups[0].roles, vec![1]);
        assert_eq!(r0.groups[0].values, vec![0]);
        assert_eq!(r0.groups[1].len(), 0);
        assert_eq!(r0.groups[2].len(), 0);
        assert_eq!(r0.groups[3].len(), 0);

        assert!(build_routes(&f, None, &s, Some(2)).is_none());
    }
}
