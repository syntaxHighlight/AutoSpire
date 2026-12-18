//! Scene layouts and encoded columns live in their published frame.
//! Store raw metadata for diagnostics alongside contiguous training columns.
use super::{Edge, Graph, Layout, Symbols};
use crate::training::session::Published;
use std::{ptr, slice};

#[repr(C)]
pub struct View {
    pub(crate) layout: *const Layout,
    pub(crate) data: *const i32,
    pub(crate) len: usize,
    pub(crate) modulation: *const f32,
    pub(crate) count: usize,
}

#[derive(Default)]
pub struct Storage {
    pub(crate) layout: Option<Layout>,
    pub(crate) data: Vec<i32>,
    pub(crate) modulation: Vec<f32>,
}

impl Storage {
    pub(crate) fn rows(&mut self, rows: Option<&[i64]>) {
        self.data.push(rows.map_or(-1, |r| r.len() as i32));
        self.data
            .extend(rows.unwrap_or_default().iter().map(|&row| row as i32));
    }

    fn edges(&mut self, edges: &[Edge], folds: Option<&[i32; 11]>, compile: bool) {
        self.data.push(edges.len() as i32);
        for i in 0..4 {
            self.data.extend(edges.iter().map(|e| e[i]));
        }
        if compile {
            if let Some(ids) = folds {
                self.data.extend(
                    edges
                        .iter()
                        .map(|e| ids.iter().position(|&id| id == e[2]).unwrap() as i32),
                );
            }
            self.modulation.extend(edges.iter().map(|e| {
                let p = (i64::from(e[3]) + 1) as f32;
                p / (1.0 + p)
            }));
        }
    }

    pub(crate) fn graph(&mut self, graph: &Graph, compile: Option<&[i32; 11]>) {
        self.data.push(graph.folds.len() as i32);
        for level in &graph.folds {
            self.edges(level, compile, compile.is_some());
        }
        self.edges(&graph.relations, None, compile.is_some());
        self.data
            .push(graph.tags.iter().map(|t| t[1] as i32).max().unwrap_or(-1));
        self.data.push(graph.hops as i32);
        for pairs in [&graph.tags, &graph.map] {
            self.data.push(pairs.len() as i32);
            self.data.extend(pairs.iter().map(|pair| pair[0] as i32));
            self.data.extend(pairs.iter().map(|pair| pair[1] as i32));
        }
    }

    fn heap_bytes(&self) -> usize {
        fn bytes<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>()
        }
        let columns = bytes(&self.data) + bytes(&self.modulation);
        let Some(layout) = &self.layout else {
            return columns;
        };
        let graph = &layout.graph;
        columns
            + bytes(&layout.positions)
            + bytes(&layout.actions)
            + layout.actor_inputs.as_ref().map_or(0, bytes)
            + layout.retained.as_ref().map_or(0, bytes)
            + bytes(&graph.folds)
            + graph.folds.iter().map(bytes).sum::<usize>()
            + bytes(&graph.relations)
            + bytes(&graph.tags)
            + bytes(&graph.map)
    }

    pub(crate) fn publish(self, frame: &Published) -> Option<View> {
        let size = self.heap_bytes();
        // SAFETY: retained storage stays boxed for the lifetime of frame.
        let storage = unsafe { &*frame.retain(self, size)? };
        Some(View {
            layout: storage.layout.as_ref().map_or(ptr::null(), ptr::from_ref),
            data: storage.data.as_ptr(),
            len: storage.data.len(),
            modulation: storage.modulation.as_ptr(),
            count: storage.modulation.len(),
        })
    }

    fn export(self, frame: &Published, out: &mut View) -> bool {
        let Some(view) = self.publish(frame) else {
            crate::training::fail("Native frame budget exceeded by scene allocation".into());
            return false;
        };
        *out = view;
        true
    }
}

// The caller retains the frame through the last exported array.
#[no_mangle]
pub extern "C" fn training_scene(
    frame: &Published,
    symbols: &Symbols,
    depth: usize,
    out: &mut View,
) -> bool {
    let layout = Layout::new(&frame.frame, symbols, depth);
    let actor = layout.actor();
    let mut storage = Storage::default();
    storage.rows(layout.retained.as_deref());
    storage.rows(Some(&layout.positions));
    storage.rows(Some(&layout.actions));
    storage.graph(&layout.graph, None);
    storage.rows(actor.inputs.as_deref());
    storage.rows(actor.outputs.as_deref());
    storage.graph(&actor.graph, Some(&layout.fold_ids));
    storage.layout = Some(layout);
    storage.export(frame, out)
}

// Null rows requests the actor. A non-null empty slice is a valid target.
#[no_mangle]
pub unsafe extern "C" fn training_scene_encode(
    frame: &Published,
    layout: &Layout,
    rows: *const i64,
    count: usize,
    out: &mut View,
) -> bool {
    let encoding = if rows.is_null() {
        layout.actor()
    } else {
        let targets = slice::from_raw_parts(rows, count);
        if targets
            .iter()
            .any(|&r| !matches!(layout.positions.get(r as usize),Some(&p) if p >= 0))
        {
            crate::training::fail("Scene target must be visible".into());
            return false;
        }
        layout.target(targets)
    };
    let mut storage = Storage::default();
    storage.rows(encoding.inputs.as_deref());
    storage.rows(encoding.outputs.as_deref());
    storage.graph(&encoding.graph, Some(&layout.fold_ids));
    storage.export(frame, out)
}
