import assert from "node:assert/strict";
import test from "node:test";
import { gzipSync } from "node:zlib";

import worker from "../../worker/index.mjs";
import { sampleSeries } from "../../worker/series.mjs";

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
            // R64: all 3 required files + optional ema_model.pt present (complete)
            { key: "experiments/R1/checkpoints/round-64/checkpoint.json", size: 300 },
            { key: "experiments/R1/checkpoints/round-64/model.pt", size: 1024 },
            { key: "experiments/R1/checkpoints/round-64/ema_model.pt", size: 1024 },
            { key: "experiments/R1/checkpoints/round-64/optimizer.pt", size: 2048 },
          ],
        };
      },
      async get(key) {
        if (key === "experiments/R1/checkpoints/round-64/ema_model.pt") {
          return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
        }
        return null;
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
  assert.ok(byRound[64].files.some((f) => f.name === "ema_model.pt"));

  const emaRes = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=round-64/ema_model.pt"),
    env,
  );
  assert.equal(emaRes.status, 200);

  assert.equal(byRound[128].complete, false);
  assert.equal(byRound[128].inference_ready, true);
  assert.deepEqual(byRound[128].missing_files, ["optimizer.pt"]);

  assert.equal(byRound[192].complete, false);
  assert.equal(byRound[192].inference_ready, false);
  assert.deepEqual(byRound[192].missing_files, ["checkpoint.json", "model.pt"]);
});

test("/api/series preserves sparse Critic first/last valid points under desktop (1200) and mobile (480) budgets", async () => {
  // Same 4,096-round sparse fixture as tests/autospire/test_dashboard.py.
  const totalRounds = 4096;
  const roundSteps = Array.from({ length: totalRounds }, (_, i) => i + 1);
  const meanFloors = Array(totalRounds).fill(22.0);
  const brier = Array(totalRounds).fill(null);
  brier[4094] = 0.25; // R4095
  const ev = Array(totalRounds).fill(null);
  ev[3499] = 0.15; // R3500
  ev[4094] = 0.35; // R4095

  const gzipped = gzipSync(JSON.stringify({
    round_steps: roundSteps,
    round_metrics: {
      "core/mean_floors": meanFloors,
      "critic/brier_score": brier,
      "critic/explained_variance": ev,
    },
  }));
  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    AUTOSPIRE_BUCKET: {
      async get(key) {
        return key === "dashboard/runs/R_SPARSE.json.gz" ? new Response(gzipped) : null;
      },
    },
  };

  for (const budget of [1200, 480]) {
    const res = await worker.fetch(
      new Request(`https://dashboard.invalid/api/series?runs=R_SPARSE&max_points=${budget}`),
      env,
    );
    assert.equal(res.status, 200);
    const series = (await res.json()).series.R_SPARSE;
    const steps = series.round_steps;
    assert.ok(steps.length <= budget, `Expected <= ${budget} points, got ${steps.length}`);
    for (let i = 1; i < steps.length; i += 1) {
      assert.ok(steps[i] > steps[i - 1], "round_steps must stay strictly increasing");
    }
    assert.equal(steps[0], 1);
    assert.equal(steps.at(-1), totalRounds);

    const r4095Pos = steps.indexOf(4095);
    assert.notEqual(r4095Pos, -1, `R4095 must be retained under max_points=${budget}`);
    const brierVals = series.round_metrics["critic/brier_score"];
    assert.equal(brierVals.length, steps.length);
    assert.equal(brierVals[r4095Pos], 0.25);
    for (let i = 0; i < brierVals.length; i += 1) {
      if (i !== r4095Pos) assert.equal(brierVals[i], null);
    }

    const r3500Pos = steps.indexOf(3500);
    assert.notEqual(r3500Pos, -1, `R3500 must be retained under max_points=${budget}`);
    const evVals = series.round_metrics["critic/explained_variance"];
    assert.equal(evVals.length, steps.length);
    assert.equal(evVals[r3500Pos], 0.15);
    assert.equal(evVals[r4095Pos], 0.35);
    for (let i = 0; i < evVals.length; i += 1) {
      if (i !== r3500Pos && i !== r4095Pos) assert.equal(evVals[i], null);
    }
  }

  // Over-budget deterministic priority matches Python _downsample_round_indices.
  const payload = {
    round_steps: Array.from({ length: 100 }, (_, i) => i),
    round_metrics: { "core/mean_floors": Array(100).fill(10.0) },
  };
  for (let k = 0; k < 8; k += 1) {
    const col = Array(100).fill(null);
    col[10 + k * 5] = k + 1;
    if (k >= 4) col[11 + k * 5] = k + 10;
    payload.round_metrics[`sparse/m${k}`] = col;
  }
  sampleSeries(payload, 6);
  assert.deepEqual(payload.round_steps, [0, 10, 15, 20, 25, 99]);
});

test("/api/runs respects explicit completed=false even when latest_round reaches target_rounds", async () => {
  const now = Date.now() / 1000;
  const metaByKey = new Map([
    ["dashboard/meta/R_EVAL_ERR.json", {
      id: "R_EVAL_ERR", latest_round: 128, target_rounds: 128, completed: false, updated_at: now - 10,
    }],
    ["dashboard/meta/R_STOPPED.json", {
      id: "R_STOPPED", latest_round: 128, target_rounds: 128, completed: false, updated_at: now - 5000,
    }],
    ["dashboard/meta/R_DONE.json", {
      id: "R_DONE", latest_round: 128, target_rounds: 128, completed: true, completed_round: 128, updated_at: now - 10,
    }],
    ["dashboard/meta/bench--trial.json", {
      id: "bench--trial", benchmark: { measured_rounds: 4 }, completed: true, updated_at: now - 10,
    }],
  ]);
  const env = {
    AUTOSPIRE_STORAGE: "s3://explicit-bucket",
    AUTOSPIRE_BUCKET: {
      async list() {
        return { objects: Array.from(metaByKey.keys(), (key) => ({ key })) };
      },
      async get(key) {
        return Response.json(metaByKey.get(key));
      },
    },
  };

  const res = await worker.fetch(new Request("https://dashboard.invalid/api/runs"), env);
  assert.equal(res.status, 200);
  const byId = Object.fromEntries((await res.json()).runs.map((r) => [r.id, r]));

  assert.equal(byId.R_EVAL_ERR.completed, false);
  assert.equal(byId.R_EVAL_ERR.active, true);

  assert.equal(byId.R_STOPPED.completed, false);
  assert.equal(byId.R_STOPPED.active, false);

  assert.equal(byId.R_DONE.completed, true);
  assert.equal(byId.R_DONE.active, false);

  assert.equal(byId["bench--trial"].completed, false);
  assert.equal(byId["bench--trial"].active, false);
});

test("/api/checkpoint-auth redirects experiment names sharing benchmark prefix without alteration", async () => {
  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    ALLOW_UNAUTHENTICATED_CHECKPOINT_DOWNLOAD: "true",
    AUTOSPIRE_BUCKET: {},
  };
  const res = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoint-auth?exp=bench--trial"),
    env,
  );
  assert.equal(res.status, 302);
  assert.equal(res.headers.get("location"), "/?open_checkpoints=bench--trial");
});
