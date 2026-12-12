//! Global rolling half-buffer EncoderTables row allocator shared across all Rust workers.
//!
//! Because all workers live in-process, every worker deduplicates against the SAME
//! `EncoderTables` (read-only SharedBank prefix + 2 rolling dynamic halves), cutting
//! GPU SharedEncoder work by 5-10x compared to per-process tables.

use ahash::AHashMap;

pub const DYNAMIC_TOKEN_HALF: usize = 65536;
pub const DYNAMIC_PROGRAM_HALF: usize = 16384;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProgKey {
    /// Unbound non-route program: eligible to hit read-only SharedBank prefix.
    Unbound([u8; 16]),
    /// Route-summary program: never hits SharedBank; writes 4 route slots into `tbl.route_vectors`.
    Route([u8; 16]),
    /// Bound program: identified by effect digest + bound entity digests and binding role field IDs.
    Bound([u8; 16], Vec<(usize, [u8; 16], i16)>),
}

pub struct GlobalTables {
    /// Shared read-only token prefix: digest -> row index in `[0..shared_tok_len)`.
    shared_tokens: AHashMap<[u8; 16], i64>,
    /// Shared read-only unbound non-route program prefix: digest -> row index in `[0..shared_prog_len)`.
    shared_programs: AHashMap<[u8; 16], i64>,
    shared_tok_len: usize,
    shared_prog_len: usize,
    /// Dynamic half-buffered token table: half 0 is `[base..base+H)`, half 1 is `[base+H..base+2H)`.
    tok_side: usize,
    tok_rows: AHashMap<[u8; 16], i64>,
    /// Dynamic half-buffered program table.
    prog_side: usize,
    prog_rows: AHashMap<ProgKey, i64>,
    /// Route slot count (`0` or `1..=4`) for every token row index (mirrors `tables.host_counts`).
    pub token_route_slots: Vec<i64>,
    pub stats_tok_total: u64,
    pub stats_tok_new: u64,
    pub stats_tok_flips: u64,
    pub stats_prog_total: u64,
    pub stats_prog_new: u64,
    pub stats_prog_flips: u64,
}

impl GlobalTables {
    pub fn new() -> Self {
        Self {
            shared_tokens: AHashMap::new(),
            shared_programs: AHashMap::new(),
            shared_tok_len: 0,
            shared_prog_len: 0,
            tok_side: 0,
            tok_rows: AHashMap::with_capacity(DYNAMIC_TOKEN_HALF),
            prog_side: 0,
            prog_rows: AHashMap::with_capacity(DYNAMIC_PROGRAM_HALF),
            token_route_slots: vec![0; 2 * DYNAMIC_TOKEN_HALF],
            stats_tok_total: 0,
            stats_tok_new: 0,
            stats_tok_flips: 0,
            stats_prog_total: 0,
            stats_prog_new: 0,
            stats_prog_flips: 0,
        }
    }

    pub fn reset_stats(&mut self) {
        self.stats_tok_total = 0;
        self.stats_tok_new = 0;
        self.stats_tok_flips = 0;
        self.stats_prog_total = 0;
        self.stats_prog_new = 0;
        self.stats_prog_flips = 0;
    }

    pub fn total_token_capacity(&self) -> usize {
        self.shared_tok_len + 2 * DYNAMIC_TOKEN_HALF
    }

    pub fn total_program_capacity(&self) -> usize {
        self.shared_prog_len + 2 * DYNAMIC_PROGRAM_HALF
    }

    pub fn reset_dynamic(&mut self) {
        self.tok_side = 0;
        self.tok_rows.clear();
        self.prog_side = 0;
        self.prog_rows.clear();
        let cap = self.total_token_capacity();
        self.token_route_slots.resize(cap, 0);
        for v in &mut self.token_route_slots[self.shared_tok_len..] {
            *v = 0;
        }
    }

    pub fn set_shared_bank(
        &mut self,
        tok_digests: &[[u8; 16]],
        tok_route_slots: &[i64],
        prog_digests: &[[u8; 16]],
    ) {
        self.shared_tokens.clear();
        self.shared_tokens.reserve(tok_digests.len());
        for (i, &d) in tok_digests.iter().enumerate() {
            self.shared_tokens.insert(d, i as i64);
        }
        self.shared_tok_len = tok_digests.len();

        self.shared_programs.clear();
        self.shared_programs.reserve(prog_digests.len());
        for (i, &d) in prog_digests.iter().enumerate() {
            self.shared_programs.insert(d, i as i64);
        }
        self.shared_prog_len = prog_digests.len();

        let cap = self.total_token_capacity();
        self.token_route_slots.clear();
        self.token_route_slots.resize(cap, 0);
        for (i, &rs) in tok_route_slots.iter().enumerate().take(self.shared_tok_len) {
            self.token_route_slots[i] = rs;
        }
        self.tok_side = 0;
        self.tok_rows.clear();
        self.prog_side = 0;
        self.prog_rows.clear();
    }

    /// Single-pass token placement into `EncoderTables`: only runs the conservative miss-count
    /// check when `tok_rows.len() + digests.len() > DYNAMIC_TOKEN_HALF` (avoids 2x hash lookups on 99.9% of batches!).
    pub fn place_tokens_fast(
        &mut self,
        digests: &[[u8; 16]],
        route_slots: &[i32],
    ) -> (Vec<i64>, Vec<(usize, i64)>) {
        if self.tok_rows.len() + digests.len() > DYNAMIC_TOKEN_HALF {
            let misses = digests
                .iter()
                .filter(|d| !self.shared_tokens.contains_key(*d) && !self.tok_rows.contains_key(*d))
                .count();
            if self.tok_rows.len() + misses > DYNAMIC_TOKEN_HALF {
                self.tok_side = 1 - self.tok_side;
                self.tok_rows.clear();
                self.stats_tok_flips += 1;
            }
        }
        self.stats_tok_total += digests.len() as u64;
        let start = (self.shared_tok_len + self.tok_side * DYNAMIC_TOKEN_HALF) as i64;
        let mut rows = Vec::with_capacity(digests.len());
        let mut new_items: Vec<(usize, i64)> = Vec::new();
        for (i, (&d, &rs)) in digests.iter().zip(route_slots.iter()).enumerate() {
            if let Some(&r) = self.shared_tokens.get(&d) {
                rows.push(r);
            } else if let Some(&r) = self.tok_rows.get(&d) {
                rows.push(r);
            } else {
                let r = start + self.tok_rows.len() as i64;
                self.tok_rows.insert(d, r);
                self.token_route_slots[r as usize] = rs as i64;
                rows.push(r);
                new_items.push((i, r));
                self.stats_tok_new += 1;
            }
        }
        (rows, new_items)
    }

    /// Single-pass program placement into `EncoderTables`.
    pub fn place_programs(&mut self, keys: &[ProgKey]) -> (Vec<i64>, Vec<bool>) {
        if self.prog_rows.len() + keys.len() > DYNAMIC_PROGRAM_HALF {
            let misses = keys
                .iter()
                .filter(|k| {
                    let in_shared = match k {
                        ProgKey::Unbound(d) => self.shared_programs.contains_key(d),
                        _ => false,
                    };
                    !in_shared && !self.prog_rows.contains_key(*k)
                })
                .count();
            if self.prog_rows.len() + misses > DYNAMIC_PROGRAM_HALF {
                self.prog_side = 1 - self.prog_side;
                self.prog_rows.clear();
                self.stats_prog_flips += 1;
            }
        }
        self.stats_prog_total += keys.len() as u64;
        let start = (self.shared_prog_len + self.prog_side * DYNAMIC_PROGRAM_HALF) as i64;
        let mut rows = Vec::with_capacity(keys.len());
        let mut is_new = Vec::with_capacity(keys.len());
        for k in keys {
            if let ProgKey::Unbound(d) = k {
                if let Some(&r) = self.shared_programs.get(d) {
                    rows.push(r);
                    is_new.push(false);
                    continue;
                }
            }
            if let Some(&r) = self.prog_rows.get(k) {
                rows.push(r);
                is_new.push(false);
            } else {
                let r = start + self.prog_rows.len() as i64;
                self.prog_rows.insert(k.clone(), r);
                rows.push(r);
                is_new.push(true);
                self.stats_prog_new += 1;
            }
        }
        (rows, is_new)
    }
}
