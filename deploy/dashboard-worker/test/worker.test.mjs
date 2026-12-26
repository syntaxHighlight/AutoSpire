import assert from "node:assert/strict";
import test from "node:test";

import worker from "../src/index.mjs";

test("/api/checkpoints classifies complete (all 3 files), inference-ready, and incomplete rounds", async () => {
  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    ALLOW_UNAUTHENTICATED_CHECKPOINT_DOWNLOAD: "true",
    AUTOSPIRE_BUCKET: {
      async list({ prefix }) {
        if (prefix === "experiments/R1/runs/") {
          return { objects: [] };
        }
        assert.equal(prefix, "experiments/R1/checkpoints/");
        return {
          objects: [
            { key: "experiments/R1/checkpoints/model.json", size: 100 },
            { key: "experiments/R1/checkpoints/training.json", size: 200 },
            // R192: only optimizer.pt (uncommitted / partial)
            { key: "experiments/R1/checkpoints/round-192/optimizer.pt", size: 2048 },
            // R128: missing optimizer.pt (inference-ready but not complete)
            { key: "experiments/R1/checkpoints/round-128/checkpoint.json", size: 300 },
            { key: "experiments/R1/checkpoints/round-128/model.pt", size: 1024 },
            // R64: all 3 required files present (complete)
            { key: "experiments/R1/checkpoints/round-64/checkpoint.json", size: 300 },
            { key: "experiments/R1/checkpoints/round-64/model.pt", size: 1024 },
            { key: "experiments/R1/checkpoints/round-64/optimizer.pt", size: 2048 },
          ],
        };
      },
    },
  };

  const res = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoints?exp=R1"), env);
  assert.equal(res.status, 200);
  const data = await res.json();
  const byRound = Object.fromEntries(data.rounds.map((r) => [r.round, r]));

  assert.equal(byRound[64].complete, true);
  assert.equal(byRound[64].inference_ready, true);
  assert.deepEqual(byRound[64].missing_files, []);

  assert.equal(byRound[128].complete, false);
  assert.equal(byRound[128].inference_ready, true);
  assert.deepEqual(byRound[128].missing_files, ["optimizer.pt"]);

  assert.equal(byRound[192].complete, false);
  assert.equal(byRound[192].inference_ready, false);
  assert.deepEqual(byRound[192].missing_files, ["checkpoint.json", "model.pt"]);
});
