//! Single Source of Truth (SSOT) for AutoSpire Scene & Vocabulary schema.
//!
//! All scene sections, roles, relations, operations, native verbs, entity kinds,
//! flags, enum categories, numeric transform policies, and default `ScenePolicy`
//! constants are defined declaratively here and exported to Python via PyO3.

pub(crate) mod symbols;
mod vocab_builder;

pub(crate) use symbols::*;
#[cfg_attr(not(feature = "python"), allow(unused_imports))]
pub(crate) use vocab_builder::build_default_vocabulary;

use super::scene::ScenePolicyJson;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

// ============================================================================
// Self-contained SHA-256 (FIPS 180-4)
// ============================================================================

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut digest = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

// ============================================================================
// Schema Metadata Export (PyO3 SSOT)
// ============================================================================

fn canonical_scene_schema_mapping() -> Value {
    json!({
        "version": SCHEMA_VERSION,
        "sections": Section::NAMES,
        "roles": Role::NAMES,
        "relations": Relation::NAMES,
        "leaf_fold_kinds": LEAF_FOLD_KINDS.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "owner_bind_kinds": OWNER_BIND_KINDS.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "preview_source_edges": PREVIEW_SOURCE_EDGES.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "preview_target_edges": PREVIEW_TARGET_EDGES.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
        "combat_section": COMBAT_SECTION.as_str(),
        "map_nodes_section": MAP_NODES_SECTION.as_str(),
        "combat_hidden_sections": COMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        "noncombat_hidden_sections": NONCOMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        "map_origin_relation": MAP_ORIGIN_RELATION.as_str(),
        "map_child_relation": MAP_CHILD_RELATION.as_str(),
        "target_preview_role": TARGET_PREVIEW_ROLE.as_str(),
        "count_fold_sections": COUNT_FOLD_SECTIONS.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
    })
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn schema_metadata_json() -> &'static str {
    static META: OnceLock<String> = OnceLock::new();
    META.get_or_init(|| {
        let mut mapping = canonical_scene_schema_mapping();
        let canonical_str = serde_json::to_string(&mapping).expect("canonical schema serialization");
        let digest = sha256_hex(canonical_str.as_bytes());
        let native_verbs: Vec<&str> = NATIVE_VERBS.iter().map(|(v, _)| *v).collect();
        let native_operations: BTreeMap<&str, &str> = NATIVE_VERBS
            .iter()
            .map(|(v, op)| (*v, op.as_str()))
            .collect();
        let obj = mapping.as_object_mut().expect("schema object");
        obj.insert("operations".into(), json!(Operation::NAMES));
        obj.insert("scene_kinds".into(), json!(SceneKind::NAMES));
        obj.insert("native_verbs".into(), json!(native_verbs));
        obj.insert("native_operations".into(), json!(native_operations));
        obj.insert("v8_cat_slots".into(), json!(super::v8_pack::V8_CAT_SLOTS));
        obj.insert("v8_num_slots".into(), json!(super::v8_pack::V8_NUM_SLOTS));
        obj.insert("v8_tag_slots".into(), json!(super::v8_pack::V8_TAG_SLOTS));
        obj.insert("v8_action_ref_slots".into(), json!(super::v8_pack::V8_ACTION_REF_SLOTS));
        obj.insert("v8_action_scalar_dim".into(), json!(super::v8_pack::V8_ACTION_SCALAR_DIM));
        obj.insert("v8_action_max_groups".into(), json!(super::v8_pack::V8_ACTION_MAX_GROUPS));
        obj.insert("digest".into(), json!(digest));
        serde_json::to_string(&mapping).expect("schema metadata serialization")
    })
    .as_str()
}

pub(crate) fn default_scene_policy_json() -> ScenePolicyJson {
    ScenePolicyJson {
        version: SCHEMA_VERSION,
        combat_section: COMBAT_SECTION.as_u32(),
        map_nodes_section: MAP_NODES_SECTION.as_u32(),
        combat_hidden_sections: COMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_u32()).collect(),
        noncombat_hidden_sections: NONCOMBAT_HIDDEN_SECTIONS.iter().map(|s| s.as_u32()).collect(),
        map_origin_relation: MAP_ORIGIN_RELATION.as_i32(),
        map_child_relation: MAP_CHILD_RELATION.as_i32(),
        target_preview_role: TARGET_PREVIEW_ROLE.as_i32(),
        leaf_fold_kinds: LEAF_FOLD_KINDS.iter().map(|r| r.as_i32()).collect(),
        owner_bind_kinds: OWNER_BIND_KINDS.iter().map(|r| r.as_i32()).collect(),
        preview_source_edges: PREVIEW_SOURCE_EDGES.iter().map(|r| r.as_i32()).collect(),
        preview_target_edges: PREVIEW_TARGET_EDGES.iter().map(|r| r.as_i32()).collect(),
        count_fold_sections: COUNT_FOLD_SECTIONS.iter().map(|s| s.as_u32()).collect(),
        travel_operation: Operation::Travel.as_u32(),
        row_role: Role::Row.as_i32(),
        col_role: Role::Col.as_i32(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::Path;

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn schema_metadata_is_valid_and_deterministic() {
        let raw = schema_metadata_json();
        let val: Value = serde_json::from_str(raw).expect("valid json");
        assert_eq!(val["version"], 1);
        assert_eq!(val["sections"].as_array().unwrap().len(), 31);
        assert_eq!(val["roles"].as_array().unwrap().len(), 19);
        assert_eq!(val["scene_kinds"].as_array().unwrap().len(), 4);
        assert_eq!(val["relations"].as_array().unwrap().len(), 19);
        assert_eq!(val["operations"].as_array().unwrap().len(), 19);
        assert_eq!(val["native_verbs"].as_array().unwrap().len(), 19);
        assert_eq!(val["digest"].as_str().unwrap().len(), 64);
    }

    #[test]
    fn rows_emitted_fields_exist_in_default_vocabulary() {
        let fork_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
            .expect("spire-sim root containing campaign/ and versions/");
        let (vocab, _summary) =
            build_default_vocabulary(fork_dir, None, None).expect("default vocabulary");
        let rows_src = include_str!("../rows.rs");

        let extract_field_literals = |needle: &str| -> BTreeSet<String> {
            let mut fields = BTreeSet::new();
            let mut rest = rows_src;
            while let Some(pos) = rest.find(needle) {
                rest = &rest[pos + needle.len()..];
                let trimmed = rest.trim_start();
                if let Some(after_q1) = trimmed.strip_prefix('"') {
                    if let Some(q2) = after_q1.find('"') {
                        let field = &after_q1[..q2];
                        if !field.is_empty() {
                            fields.insert(field.to_string());
                        }
                        rest = &after_q1[q2 + 1..];
                    }
                }
            }
            fields
        };

        let num_fields = extract_field_literals("self.emit_num(p, ");
        let cat_fields = extract_field_literals("self.emit_cat(v, p, ");
        let bool_fields = extract_field_literals("self.emit_bool(v, p, ");

        assert!(!num_fields.is_empty());
        assert!(!cat_fields.is_empty());
        assert!(!bool_fields.is_empty());

        let missing_num: Vec<_> = num_fields
            .iter()
            .filter(|f| !vocab.transforms.contains_key(f.as_str()))
            .cloned()
            .collect();
        let missing_cat: Vec<_> = cat_fields
            .iter()
            .filter(|f| !vocab.categories.contains(f.as_str()))
            .cloned()
            .collect();
        let missing_bool: Vec<_> = bool_fields
            .iter()
            .filter(|f| !vocab.categories.contains(f.as_str()))
            .cloned()
            .collect();

        assert!(
            missing_num.is_empty(),
            "rows.rs emit_num fields missing from default vocabulary: {missing_num:?}"
        );
        assert!(
            missing_cat.is_empty(),
            "rows.rs emit_cat fields missing from default vocabulary: {missing_cat:?}"
        );
        assert!(
            missing_bool.is_empty(),
            "rows.rs emit_bool fields missing from default vocabulary: {missing_bool:?}"
        );
    }
}
