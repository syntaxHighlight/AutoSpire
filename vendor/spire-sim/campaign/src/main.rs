use serde_json::json;
use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    spire_campaign::init_registries();
    let mut current = None;
    let mut slots = std::collections::HashMap::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            serde_json::from_str(&line)
                .map_err(|e| e.to_string())
                .and_then(|v| spire_campaign::handle(&mut current, &mut slots, &v))
        }))
        .unwrap_or_else(|_| {
            current = None;
            Err("Rule engine panicked; restore the last verified snapshot".into())
        });
        writeln!(out, "{}", result.unwrap_or_else(|e| json!({"error":e})))?;
        out.flush()?;
    }
    Ok(())
}
