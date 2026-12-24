import assert from "node:assert/strict";
import test from "node:test";
import { gzipSync } from "node:zlib";

import worker from "../src/index.mjs";

for (const [prefix, displayed] of [
  ["", ""], ["team/a/", "/team/a"], ["team a/", "/team a"], ["team /", "/team /"], [" /", "/ /"],
]) {
  test(`reads metadata and series only under s3://demo-bucket/${prefix}`, async () => {
    const root = `s3://demo-bucket/${prefix}`;
    const keys = [];
    const env = {
      AUTOSPIRE_STORAGE: root,
      AUTOSPIRE_BUCKET: {
        async list(options) {
          assert.equal(options.prefix, `${prefix}dashboard/meta/`);
          return { objects: [{ key: options.prefix + "R1.json" }] };
        },
        async get(key) {
          keys.push(key);
          if (key.endsWith("/R1.json.gz")) return new Response(gzipSync('{"rounds":[1]}'));
          if (key.endsWith("/R2.json.gz")) return null;
          return Response.json({ id: key.endsWith("/R2.json") ? "R2" : "R1" });
        },
      },
    };
    const get = async (path) => (await worker.fetch(new Request("https://dashboard.invalid" + path), env)).json();
    const runs = await get("/api/runs");
    assert.equal(runs.root, `s3://demo-bucket${displayed}`);
    assert.deepEqual(runs.runs, [{ id: "R1", completed: false, active: false }]);
    const data = await get("/api/series?runs=R1,R2,../other");
    assert.deepEqual(data.series, { R1: { rounds: [1] } });
    assert.deepEqual(keys, [
      `${prefix}dashboard/meta/R1.json`,
      `${prefix}dashboard/runs/R1.json.gz`,
      `${prefix}dashboard/runs/R2.json.gz`,
    ]);
  });
}

test("invalid storage cannot fall through to the bucket root", async () => {
  for (const storage of [undefined, "/local", "s3:///prefix"]) {
    const env = { AUTOSPIRE_STORAGE: storage };
    const response = await worker.fetch(new Request("https://dashboard.invalid/api/runs"), env);
    assert.equal(response.status, 500);
  }
});

test("deduplicates runIds, rejects .., skips corrupt gzip, and rejects POST with 405", async () => {
  const keys = [];
  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    AUTOSPIRE_BUCKET: {
      async get(key) {
        keys.push(key);
        if (key === "dashboard/runs/R1.json.gz") {
          return new Response(new Uint8Array([0x1f, 0x8b, 0x00, 0xff])); // corrupt gzip
        }
        return null;
      },
    },
  };
  const postRes = await worker.fetch(new Request("https://dashboard.invalid/api/runs", { method: "POST" }), env);
  assert.equal(postRes.status, 405);

  const res = await worker.fetch(new Request("https://dashboard.invalid/api/series?runs=R1,R1,..,a..b,.hidden"), env);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.deepEqual(data.series, {});
  assert.deepEqual(keys, ["dashboard/runs/R1.json.gz"]);
});

test("computes dynamic active window and completed status", async () => {
  const now = Date.now() / 1000;
  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    AUTOSPIRE_BUCKET: {
      async list() {
        return { objects: [{ key: "dashboard/meta/R_LIVE.json" }, { key: "dashboard/meta/R_DONE.json" }] };
      },
      async get(key) {
        if (key.endsWith("R_LIVE.json")) {
          // 5 minutes ago (> 120s old window, <= 600s dynamic window) -> still active!
          return Response.json({
            id: "R_LIVE", latest_round: 100, target_rounds: 4096, updated_at: now - 300,
            dashboard_every_rounds: 16, kpi: { round_interval_s: 20 },
          });
        }
        return Response.json({
          id: "R_DONE", latest_round: 4096, target_rounds: 4096, updated_at: now - 10,
        });
      },
    },
  };
  const res = await worker.fetch(new Request("https://dashboard.invalid/api/runs"), env);
  const data = await res.json();
  const byId = Object.fromEntries(data.runs.map((r) => [r.id, r]));
  assert.equal(byId.R_LIVE.active, true);
  assert.equal(byId.R_LIVE.completed, false);
  assert.equal(byId.R_DONE.completed, true);
  assert.equal(byId.R_DONE.active, false);
});

test("serves public model preview and protects checkpoint endpoints fail-closed", async () => {
  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    AUTOSPIRE_BUCKET: {
      async head(key) {
        return key === "dashboard/models/R1.json" ? { size: 12 } : null;
      },
      async list({ prefix }) {
        if (prefix === "experiments/R1/runs/") {
          return { objects: [{ key: "experiments/R1/runs/train-01/events.jsonl.gz", size: 512 }] };
        }
        assert.equal(prefix, "experiments/R1/checkpoints/");
        return {
          objects: [
            { key: "experiments/R1/checkpoints/model.json", size: 120 },
            { key: "experiments/R1/checkpoints/round-64/checkpoint.json", size: 400 },
            { key: "experiments/R1/checkpoints/round-64/model.pt", size: 1024 },
            { key: "experiments/R1/checkpoints/round-64/optimizer.pt", size: 2048 },
          ],
        };
      },
      async get(key) {
        if (key === "dashboard/models/R1.json") return new Response('{"modules":[]}', { status: 200 });
        if (key === "experiments/R1/checkpoints/round-64/model.pt") return { body: new Uint8Array([1, 2, 3]), size: 3 };
        return null;
      },
    },
  };
  const preview = await worker.fetch(new Request("https://dashboard.invalid/api/model-preview/R1.json"), env);
  assert.equal(preview.status, 200);
  assert.equal(await preview.text(), '{"modules":[]}');

  // Unauthenticated checkpoint access -> 401 fail-closed
  const denied = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoints?exp=R1"), env);
  assert.equal(denied.status, 401);

  // Authenticated via Cloudflare Access header -> 200
  const authedHeaders = { "cf-access-authenticated-user-email": "user@example.com" };
  const listRes = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoints?exp=R1", { headers: authedHeaders }), env);
  assert.equal(listRes.status, 200);
  const listJson = await listRes.json();
  assert.equal(listJson.rounds[0].round, 64);
  assert.equal(listJson.rounds[0].files.find((f) => f.name === "model.pt").role, "inference");
  assert.equal(listJson.rounds[0].files.find((f) => f.name === "optimizer.pt").role, "resume");
  assert.equal(listJson.archived_logs.length, 1);
  assert.equal(listJson.archived_logs[0].path, "runs/train-01/events.jsonl.gz");

  // Path traversal rejected -> 400
  const bad = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=../secret", { headers: authedHeaders }), env);
  assert.equal(bad.status, 400);

  // Authenticated /api/checkpoint-auth redirects back to main dashboard cleanly
  const authRes = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-auth?exp=R1", { headers: authedHeaders }), env);
  assert.equal(authRes.status, 302);
  assert.equal(authRes.headers.get("location"), "/?open_checkpoints=R1");

  // Valid file download -> 200 attachment
  const dl = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=round-64/model.pt", { headers: authedHeaders }), env);
  assert.equal(dl.status, 200);
  assert.match(dl.headers.get("content-disposition"), /R1-round-64-model\.pt/);
});
