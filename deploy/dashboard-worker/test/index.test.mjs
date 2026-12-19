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
    assert.deepEqual(runs.runs, [{ id: "R1", active: false }]);
    const data = await get("/api/series?runs=R1,R2,../other");
    assert.deepEqual(data.series, { R1: { rounds: [1] }, R2: { id: "R2" } });
    assert.deepEqual(keys, [
      `${prefix}dashboard/meta/R1.json`,
      `${prefix}dashboard/runs/R1.json.gz`,
      `${prefix}dashboard/runs/R2.json.gz`,
      `${prefix}dashboard/runs/R2.json`,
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
