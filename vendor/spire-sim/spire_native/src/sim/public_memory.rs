use crate::sim::typed::{TypedEntity, TypedKnownDrawPosition, TypedRelation};
use std::collections::HashMap;

pub struct TypedMemoryView {
    pub memory: Vec<TypedEntity>,
    pub relations: Vec<TypedRelation>,
}

pub(super) fn project_typed(
    mut memory: Vec<TypedEntity>,
    known: Vec<(u64, usize, usize)>,
    uid_refs: &HashMap<u64, String>,
) -> TypedMemoryView {
    let mut relations = Vec::new();
    let mut previous: Option<String> = None;
    let mut order = 0usize;
    for (uid, lo, hi) in known {
        let Some(reference) = uid_refs.get(&uid) else {
            continue;
        };
        memory.push(TypedEntity::KnownDrawPosition(TypedKnownDrawPosition {
            owner_ref: reference.clone(),
            min_position: lo,
            max_position: hi,
            draw_order: order,
            known: true,
            position: (lo == hi).then_some(lo),
        }));
        if let Some(prev) = &previous {
            relations.push(TypedRelation::new(
                prev.clone(),
                reference.clone(),
                "known_draw_before",
            ));
        }
        previous = Some(reference.clone());
        order += 1;
    }
    TypedMemoryView { memory, relations }
}
