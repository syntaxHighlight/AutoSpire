use crate::enc::vocab::EncAssets;
use serde_json::Value;

fn kind_id(k: &str) -> i32 {
    match k {
        "draw" => 1,
        "selected_move" => 2,
        "normal" => 3,
        "elite" => 4,
        "event" | "ancient" => 5,
        "boss" => 6,
        "stun_followup" | "next_roll" => 7,
        _ => 0,
    }
}

/// Exact port of `main/network/critic.py:encode_private` returning flat `[N, 4]` `i32` rows.
pub fn encode_private(assets: &EncAssets, rows: &[Value]) -> Vec<[i32; 4]> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let sym = row["symbol"].as_str().unwrap_or("");
        let k = kind_id(row["kind"].as_str().unwrap_or(""));
        let order = row["order"].as_i64().unwrap_or(0) as i32 + 1;
        let act = row["act"].as_i64().unwrap_or(0) as i32 + 1;
        if let Some(&tok) = assets.private_symbols.get(sym) {
            out.push([tok, k, order, act]);
        } else {
            out.push([1, k, order, act]);
            for (j, &b) in sym.as_bytes().iter().enumerate() {
                out.push([(b as i32) + 2, k, order + (j as i32) + 1, act]);
            }
        }
    }
    out
}
