//! Scene planning operates on immutable frame rows. All output addresses except
//! positions and action rows are local to the corresponding encoding.
pub(crate) mod ffi;
use super::frame::Frame;
use std::{collections::VecDeque, ops::Range};

#[repr(C)]
pub(crate) struct Symbols {
    combat: u32,
    deck: u32,
    map_nodes: u32,
    pub(crate) preview: i32,
    origin: i32,
    child: i32,
    preview_target: i32,
    damage: i32,
    highlight: i32,
    owners: [i32; 5],
    folds: [i32; 11],
    routes: super::routes::Symbols,
}

type Edge = [i32; 4];
type Pair = [i64; 2];

#[derive(Default)]
pub(crate) struct Graph {
    pub(crate) folds: Vec<Vec<Edge>>,
    pub(crate) relations: Vec<Edge>,
    pub(crate) tags: Vec<Pair>,
    pub(crate) map: Vec<Pair>,
    pub(crate) hops: usize,
}

pub(crate) struct Layout {
    pub(crate) positions: Vec<i64>,
    pub(crate) actor_inputs: Option<Vec<i64>>,
    pub(crate) retained: Option<Vec<i64>>,
    pub(crate) actions: Vec<i64>,
    pub(crate) graph: Graph,
    pub(crate) fold_ids: [i32; 11],
}

pub(crate) struct Encoding {
    pub(crate) inputs: Option<Vec<i64>>,
    pub(crate) outputs: Option<Vec<i64>>,
    pub(crate) graph: Graph,
}

fn selected(mask: &[bool]) -> Vec<i64> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &yes)| yes.then_some(i as i64))
        .collect()
}

fn positions(count: usize, rows: &[i64]) -> Vec<i64> {
    let mut result = vec![-1; count];
    for (i, &row) in rows.iter().enumerate() {
        result[row as usize] = i as i64;
    }
    result
}

fn visible_map(
    nodes: Range<usize>,
    origin: Option<usize>,
    operands: &[bool],
    edges: &[Pair],
    depth: usize,
    hidden: &mut [bool],
) -> (Vec<Pair>, usize) {
    let travel = nodes.clone().any(|i| operands[i]);
    let mut children = vec![vec![]; nodes.end];
    let mut parent = vec![false; nodes.end];
    for &[a, b] in edges {
        if nodes.contains(&(a as usize)) && nodes.contains(&(b as usize)) {
            children[a as usize].push(b as usize);
            parent[b as usize] = true;
        }
    }
    hidden[nodes.clone()].fill(true);
    let mut queue = VecDeque::new();
    if let Some(row) = origin.filter(|r| nodes.contains(r)) {
        queue.push_back((row, 0));
    } else {
        queue.extend(nodes.clone().filter(|&r| !parent[r]).map(|r| (r, 1)));
        if queue.is_empty() {
            queue.extend(nodes.clone().map(|r| (r, 1)));
        }
    }
    while let Some((row, d)) = queue.pop_front() {
        if !hidden[row] || (!travel && (depth == 0 || d > depth)) {
            continue;
        }
        hidden[row] = false;
        queue.extend(children[row].iter().map(|&r| (r, d + 1)));
    }
    for i in nodes.clone() {
        if operands[i] {
            hidden[i] = false;
        }
    }
    let visible = |i| nodes.contains(&i) && !hidden[i];
    let map: Vec<_> = edges
        .iter()
        .copied()
        .filter(|&[a, b]| visible(a as usize) && visible(b as usize))
        .collect();
    let hops = if map.is_empty() {
        0
    } else if travel {
        3
    } else {
        depth.clamp(1, 2)
    };
    (map, hops)
}

impl Layout {
    pub(super) fn new(frame: &Frame, symbols: &Symbols, depth: usize) -> Self {
        let n = frame.rows.offsets.len() - 1;
        let mut combat = false;
        let (mut nodes, mut deck) = (0..0, 0..0);
        let mut start = 0;
        for &[kind, count] in &frame.sections {
            let end = start + count as usize;
            if kind == symbols.combat {
                combat = true;
            }
            if kind == symbols.deck {
                deck = start..end;
            }
            if kind == symbols.map_nodes {
                nodes = start..end;
            }
            start = end;
        }
        let mut operands = vec![false; n];
        let mut preview = vec![false; n];
        for &[_, role, scalar, row] in &frame.operands {
            if scalar == 0 {
                if role == symbols.preview {
                    preview[row as usize] = true;
                } else {
                    operands[row as usize] = true;
                }
            }
        }
        let mut hidden = vec![false; n];
        if combat {
            for i in nodes.clone().chain(deck) {
                hidden[i] = !operands[i];
            }
            for i in 0..n {
                hidden[i] |= preview[i];
            }
        }
        let mut origin = None;
        let mut map_edges = vec![];
        let mut relations = Vec::with_capacity(frame.edges.len());
        let mut incoming = vec![0usize; n];
        for &edge @ [a, b, k, _] in &frame.edges {
            if k == symbols.origin {
                origin = Some(b as usize);
            } else if k == symbols.child {
                map_edges.push([a as i64, b as i64]);
            } else if combat && k == symbols.preview_target {
                hidden[a as usize] = true;
            } else if combat && k == symbols.damage {
                hidden[b as usize] = true;
            } else if !(combat && k == symbols.highlight) {
                incoming[b as usize] += 1;
                relations.push(edge);
            }
        }
        let (map, hops) = if !combat && !nodes.is_empty() {
            visible_map(nodes, origin, &operands, &map_edges, depth, &mut hidden)
        } else {
            (vec![], 0)
        };

        // A row dies only when every incoming owner is dead. Preview operands
        // remain live inputs even though the scene never emits them.
        if hidden.contains(&true) {
            let mut live = vec![false; n];
            loop {
                live.fill(false);
                for &[a, b, _, _] in &relations {
                    live[b as usize] |= !hidden[a as usize] || preview[a as usize];
                }
                let mut changed = false;
                for i in 0..n {
                    if incoming[i] > 0 && !live[i] && !hidden[i] && !operands[i] {
                        hidden[i] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let folded: Vec<_> = relations
            .iter()
            .copied()
            .filter(|&[a, b, k, _]| {
                let (a, b) = (a as usize, b as usize);
                incoming[b] == 1
                    && !hidden[b]
                    && !operands[b]
                    && (!hidden[a] || preview[a])
                    && symbols.folds.contains(&k)
            })
            .collect();
        // Process leaves first, preserving frame order within every level.
        let mut pending = vec![0usize; n];
        for &[a, b, _, _] in &folded {
            pending[a as usize] += 1;
            hidden[b as usize] = true;
        }
        let mut folds = vec![];
        let mut left = folded.len();
        while left > 0 {
            let level: Vec<_> = folded
                .iter()
                .copied()
                .filter(|e| pending[e[1] as usize] == 0)
                .collect();
            if level.is_empty() {
                break;
            } // A malformed cycle has no leaf.
            for &[a, b, _, _] in &level {
                pending[a as usize] -= 1;
                pending[b as usize] = usize::MAX;
            }
            left -= level.len();
            folds.push(level);
        }
        relations.retain(|e| !hidden[e[0] as usize] && !hidden[e[1] as usize]);
        relations.sort_by_key(|e| (e[0], e[1]));
        let mut tags = vec![];
        let mut last = None;
        let mut tag = -1;
        for &[a, b, k, _] in &relations {
            if symbols.owners.contains(&k) {
                if last != Some(a) {
                    last = Some(a);
                    tag += 1;
                    tags.push([a as i64, tag]);
                }
                tags.push([b as i64, tag]);
            }
        }
        tags.sort_unstable();
        tags.dedup();
        let retained = (hidden.contains(&true) || !map.is_empty()).then(|| {
            (0..n)
                .filter(|&i| !hidden[i])
                .map(|i| i as i64)
                .collect::<Vec<_>>()
        });
        let positions = retained
            .as_ref()
            .map_or_else(|| (0..n as i64).collect(), |rows| positions(n, rows));
        for i in 0..n {
            operands[i] |= preview[i];
        }
        let actions = selected(&operands);
        let graph = Graph {
            folds,
            relations,
            tags,
            map,
            hops,
        };
        let mut layout = Self {
            retained,
            positions,
            actions,
            graph,
            actor_inputs: None,
            fold_ids: symbols.folds,
        };
        if let Some(rows) = &layout.retained {
            let inputs = layout.dependencies(rows, &layout.actions);
            layout.actor_inputs = inputs.contains(&false).then(|| selected(&inputs));
        }
        layout
    }

    fn dependencies(&self, rows: &[i64], actions: &[i64]) -> Vec<bool> {
        let mut needed = vec![false; self.positions.len()];
        for &r in rows.iter().chain(actions) {
            needed[r as usize] = true;
        }
        // Exactly one relation hop, followed by the complete active map, then
        // every fold feeding those rows in reverse topological order.
        if actions.is_empty() {
            let readouts = needed.clone();
            for &[a, b, _, _] in &self.graph.relations {
                if readouts[a as usize] || readouts[b as usize] {
                    needed[a as usize] = true;
                    needed[b as usize] = true;
                }
            }
            if self.graph.map.iter().flatten().any(|&r| needed[r as usize]) {
                for &r in self.graph.map.iter().flatten() {
                    needed[r as usize] = true;
                }
            }
        }
        for level in self.graph.folds.iter().rev() {
            for &[a, b, _, _] in level {
                if needed[a as usize] {
                    needed[b as usize] = true;
                }
            }
        }
        needed
    }

    pub(super) fn actor(&self) -> Encoding {
        self.encode(self.retained.as_deref(), self.actor_inputs.clone(), true)
    }

    pub(super) fn target(&self, rows: &[i64]) -> Encoding {
        let inputs = self.dependencies(rows, &[]);
        self.encode(
            Some(rows),
            inputs.contains(&false).then(|| selected(&inputs)),
            false,
        )
    }

    fn encode(&self, rows: Option<&[i64]>, inputs: Option<Vec<i64>>, actor: bool) -> Encoding {
        let n = self.positions.len();
        let positions = inputs.as_ref().map(|r| positions(n, r));
        let pos = |r: i64| positions.as_ref().map_or(r, |p| p[r as usize]);
        let remap = |[a, b, k, p]: Edge| [pos(a as i64) as i32, pos(b as i64) as i32, k, p];
        let mut readouts = vec![actor; n];
        for &row in rows.unwrap_or_default() {
            readouts[row as usize] = true;
        }
        let relations = self
            .graph
            .relations
            .iter()
            .copied()
            .filter(|e| readouts[e[0] as usize] || readouts[e[1] as usize])
            .map(remap)
            .collect();
        let folds = self
            .graph
            .folds
            .iter()
            .map(|level| {
                level
                    .iter()
                    .copied()
                    .filter(|e| pos(e[0] as i64) >= 0)
                    .map(remap)
                    .collect::<Vec<_>>()
            })
            .filter(|level| !level.is_empty())
            .collect();
        let tags = self
            .graph
            .tags
            .iter()
            .filter_map(|&[r, t]| (pos(r) >= 0).then_some([pos(r), t]))
            .collect();
        let map: Vec<_> = self
            .graph
            .map
            .iter()
            .filter_map(|&[a, b]| (pos(a) >= 0 && pos(b) >= 0).then_some([pos(a), pos(b)]))
            .collect();
        let hops = if map.is_empty() { 0 } else { self.graph.hops };
        let outputs = rows.map(|r| r.iter().copied().map(pos).collect());
        Encoding {
            inputs,
            outputs,
            graph: Graph {
                folds,
                relations,
                tags,
                map,
                hops,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYMBOLS: Symbols = Symbols {
        combat: 1,
        deck: 2,
        map_nodes: 3,
        preview: 4,
        origin: 5,
        child: 6,
        preview_target: 7,
        damage: 8,
        highlight: 9,
        owners: [10, 11, 12, 13, 14],
        folds: [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
        routes: crate::training::routes::Symbols {
            travel: 26,
            row: 27,
            col: 28,
        },
    };

    #[test]
    fn combat_prunes_dead_details_but_folds_hidden_preview() {
        let mut frame = Frame::default();
        frame.rows.offsets.resize(11, 0);
        frame.sections = vec![[1, 1], [2, 1], [0, 8]];
        frame.edges = vec![
            [1, 2, 15, -1],
            [2, 3, 16, -1],
            [0, 4, 10, -1],
            [4, 5, 11, -1],
            [4, 6, 15, 0],
            [6, 7, 16, 1],
            [8, 4, 7, -1],
            [8, 9, 15, -1],
        ];
        frame.operands = vec![[0, 4, 0, 8]];
        let layout = Layout::new(&frame, &SYMBOLS, 2);
        assert_eq!(layout.positions, [0, -1, -1, -1, 1, 2, -1, -1, -1, -1]);
        assert_eq!(layout.graph.tags, [[0, 0], [4, 0], [4, 1], [5, 1]]);
        let actor = layout.actor();
        assert_eq!(actor.inputs.unwrap(), [0, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            actor.graph.folds,
            [vec![[3, 4, 16, 1], [5, 6, 15, -1]], vec![[1, 3, 15, 0]]]
        );
        let target = layout.target(&[5]);
        assert_eq!(target.inputs.unwrap(), [4, 5, 6, 7]);
        assert_eq!(target.outputs.unwrap(), [1]);
        assert_eq!(target.graph.relations, [[0, 1, 11, -1]]);
        assert_eq!(target.graph.tags, [[0, 0], [0, 1], [1, 1]]);
    }

    #[test]
    fn map_depth_starts_before_floor_one_until_origin_is_known() {
        let mut frame = Frame::default();
        frame.rows.offsets.resize(7, 0);
        frame.sections = vec![[0, 1], [3, 5]];
        frame.edges = vec![[1, 2, 6, -1], [2, 3, 6, -1], [3, 4, 6, -1], [4, 5, 6, -1]];
        assert_eq!(Layout::new(&frame, &SYMBOLS, 0).retained.unwrap(), [0]);
        assert_eq!(
            Layout::new(&frame, &SYMBOLS, 2).retained.unwrap(),
            [0, 1, 2]
        );
        frame.edges.push([0, 2, 5, -1]);
        let layout = Layout::new(&frame, &SYMBOLS, 2);
        assert_eq!(layout.retained.unwrap(), [0, 2, 3, 4]);
        frame.operands.push([0, 0, 0, 3]);
        let travel = Layout::new(&frame, &SYMBOLS, 0);
        assert_eq!(travel.graph.hops, 3);
        assert_eq!(travel.target(&[0]).graph.hops, 0);
        let map = travel.target(&[5, 2, 5]);
        assert_eq!(map.inputs.unwrap(), [2, 3, 4, 5]);
        assert_eq!(map.outputs.unwrap(), [3, 0, 3]);
        assert_eq!(map.graph.map, [[0, 1], [1, 2], [2, 3]]);
    }
}
