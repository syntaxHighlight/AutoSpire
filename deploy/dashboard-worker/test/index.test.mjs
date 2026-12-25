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
    assert.deepEqual(data.series, { R1: { rounds: [1], adjustments_locked: true } });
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

function toBase64Url(input) {
  const bytes = typeof input === "string" ? new TextEncoder().encode(input) : new Uint8Array(input);
  return Buffer.from(bytes).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function createRsaTestKey(kid = "test-kid-1") {
  const keyPair = await crypto.subtle.generateKey(
    {
      name: "RSASSA-PKCS1-v1_5",
      modulusLength: 2048,
      publicExponent: new Uint8Array([1, 0, 1]),
      hash: "SHA-256",
    },
    true,
    ["sign", "verify"],
  );
  const publicJwk = await crypto.subtle.exportKey("jwk", keyPair.publicKey);
  return { kid, privateKey: keyPair.privateKey, publicJwk: { ...publicJwk, kid, alg: "RS256", use: "sig" } };
}

async function signJwt(privateKey, header, payload) {
  const headerB64 = toBase64Url(JSON.stringify(header));
  const payloadB64 = toBase64Url(JSON.stringify(payload));
  const data = new TextEncoder().encode(`${headerB64}.${payloadB64}`);
  const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", privateKey, data);
  return `${headerB64}.${payloadB64}.${toBase64Url(sig)}`;
}

test("protects checkpoints, model preview, and series adjustments via RS256 Access header or cookie", async (t) => {
  const teamDomain = "autospire-test.cloudflareaccess.com";
  const expectedAud = "aud-tag-12345";
  const key1 = await createRsaTestKey("kid-1");
  const key2 = await createRsaTestKey("kid-2");
  let activeKeys = [key1.publicJwk];
  let jwksFetchCount = 0;

  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (url) => {
    assert.equal(String(url), `https://${teamDomain}/cdn-cgi/access/certs`);
    jwksFetchCount += 1;
    return Response.json({ keys: activeKeys });
  };

  const now = Math.floor(Date.now() / 1000);
  const validJwt = await signJwt(
    key1.privateKey,
    { alg: "RS256", kid: key1.kid, typ: "JWT" },
    { aud: [expectedAud], iss: `https://${teamDomain}`, exp: now + 300, nbf: now - 10, email: "user@example.com" },
  );

  const env = {
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    CF_ACCESS_TEAM_DOMAIN: teamDomain,
    CF_ACCESS_AUD: expectedAud,
    AUTOSPIRE_BUCKET: {
      async head(key) {
        return key === "dashboard/models/R1.json" ? { size: 12 } : null;
      },
      async list({ prefix }) {
        if (prefix === "experiments/R1/runs/") {
          return {
            objects: [
              { key: "experiments/R1/runs/train-01/events.jsonl.gz", size: 512 },
              { key: "experiments/R1/runs/a..b/events.jsonl.gz", size: 100 },
              { key: "experiments/R1/runs/.hidden/events.jsonl.gz", size: 100 },
            ],
          };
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
        if (key === "dashboard/runs/R1.json.gz") {
          return new Response(gzipSync(JSON.stringify({
            round_steps: [1],
            adjustments: [{ round: 1, note: "tune lambda", changes: [{ key: "critic_lambda", before: 0.92, after: 0.985 }] }],
          })));
        }
        if (key === "experiments/R1/checkpoints/round-64/model.pt") return { body: new Uint8Array([1, 2, 3]), size: 3 };
        return null;
      },
    },
  };

  // Unauthenticated model preview -> 401 fail-closed
  const deniedPreview = await worker.fetch(new Request("https://dashboard.invalid/api/model-preview/R1.json"), env);
  assert.equal(deniedPreview.status, 401);

  // Unauthenticated series strips adjustments and marks adjustments_locked
  const anonSeriesRes = await worker.fetch(new Request("https://dashboard.invalid/api/series?runs=R1"), env);
  assert.equal(anonSeriesRes.status, 200);
  const anonSeries = await anonSeriesRes.json();
  assert.equal(anonSeries.series.R1.adjustments, undefined);
  assert.equal(anonSeries.series.R1.adjustments_locked, true);

  // Authenticated via CF_Authorization cookie unlocks both model preview and series adjustments
  const cookieHeaders = { cookie: `foo=bar; CF_Authorization=${validJwt}` };
  const preview = await worker.fetch(new Request("https://dashboard.invalid/api/model-preview/R1.json", { headers: cookieHeaders }), env);
  assert.equal(preview.status, 200);
  assert.equal(preview.headers.get("cache-control"), "private, no-store");
  assert.equal(await preview.text(), '{"modules":[]}');

  const authedSeriesRes = await worker.fetch(new Request("https://dashboard.invalid/api/series?runs=R1", { headers: cookieHeaders }), env);
  assert.equal(authedSeriesRes.status, 200);
  const authedSeries = await authedSeriesRes.json();
  assert.equal(authedSeries.series.R1.adjustments_locked, undefined);
  assert.equal(authedSeries.series.R1.adjustments[0].note, "tune lambda");

  // Unauthenticated checkpoint access -> 401 fail-closed
  const denied = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoints?exp=R1"), env);
  assert.equal(denied.status, 401);

  // Header-only spoofing without valid JWT -> 401
  const spoofed = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoints?exp=R1", {
      headers: { "cf-access-authenticated-user-email": "user@example.com" },
    }),
    env,
  );
  assert.equal(spoofed.status, 401);

  // Missing CF_ACCESS_TEAM_DOMAIN or CF_ACCESS_AUD -> 401 fail-closed
  const missingEnv = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoints?exp=R1", {
      headers: { "cf-access-jwt-assertion": validJwt },
    }),
    { ...env, CF_ACCESS_AUD: undefined },
  );
  assert.equal(missingEnv.status, 401);

  // Valid RS256 Access JWT -> 200
  const authedHeaders = { "cf-access-jwt-assertion": validJwt };
  const listRes = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoints?exp=R1", { headers: authedHeaders }), env);
  assert.equal(listRes.status, 200);
  const listJson = await listRes.json();
  assert.equal(listJson.rounds[0].round, 64);
  assert.equal(listJson.rounds[0].files.find((f) => f.name === "model.pt").role, "inference");
  assert.equal(listJson.rounds[0].files.find((f) => f.name === "optimizer.pt").role, "resume");
  assert.equal(listJson.archived_logs.length, 1);
  assert.equal(listJson.archived_logs[0].path, "runs/train-01/events.jsonl.gz");
  assert.equal(jwksFetchCount, 1);

  // Key rotation (unknown kid triggers JWKS refresh)
  activeKeys = [key1.publicJwk, key2.publicJwk];
  const rotatedJwt = await signJwt(
    key2.privateKey,
    { alg: "RS256", kid: key2.kid, typ: "JWT" },
    { aud: [expectedAud], iss: `https://${teamDomain}`, exp: now + 300 },
  );
  const rotatedRes = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoints?exp=R1", {
      headers: { "cf-access-jwt-assertion": rotatedJwt },
    }),
    env,
  );
  assert.equal(rotatedRes.status, 200);
  assert.equal(jwksFetchCount, 2);

  // Forged signature, expired, future nbf, wrong aud -> all 401
  const badSigJwt = `${validJwt.slice(0, -4)}AAAA`;
  const expiredJwt = await signJwt(
    key1.privateKey,
    { alg: "RS256", kid: key1.kid },
    { aud: [expectedAud], iss: `https://${teamDomain}`, exp: now - 10 },
  );
  const futureNbfJwt = await signJwt(
    key1.privateKey,
    { alg: "RS256", kid: key1.kid },
    { aud: [expectedAud], iss: `https://${teamDomain}`, exp: now + 300, nbf: now + 60 },
  );
  const wrongAudJwt = await signJwt(
    key1.privateKey,
    { alg: "RS256", kid: key1.kid },
    { aud: ["other-aud"], iss: `https://${teamDomain}`, exp: now + 300 },
  );
  for (const badToken of [badSigJwt, expiredJwt, futureNbfJwt, wrongAudJwt]) {
    const res = await worker.fetch(
      new Request("https://dashboard.invalid/api/checkpoints?exp=R1", {
        headers: { "cf-access-jwt-assertion": badToken },
      }),
      env,
    );
    assert.equal(res.status, 401);
  }

  // Path traversal & SAFE_ARCHIVE_FILE traversal rejected -> 400
  for (const badFile of ["../secret", "runs/a..b/events.jsonl.gz", "runs/.hidden/events.jsonl.gz"]) {
    const bad = await worker.fetch(
      new Request(`https://dashboard.invalid/api/checkpoint-file?exp=R1&file=${encodeURIComponent(badFile)}`, {
        headers: authedHeaders,
      }),
      env,
    );
    assert.equal(bad.status, 400, `Expected 400 for ${badFile}`);
  }

  // Authenticated /api/checkpoint-auth redirects back to checkpoints or requested tab
  const authRes = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-auth?exp=R1", { headers: authedHeaders }), env);
  assert.equal(authRes.status, 302);
  assert.equal(authRes.headers.get("location"), "/?open_checkpoints=R1");

  const tabAuthRes = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-auth?tab=changelog", { headers: authedHeaders }), env);
  assert.equal(tabAuthRes.status, 302);
  assert.equal(tabAuthRes.headers.get("location"), "/#changelog");

  const badTabAuthRes = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-auth?tab=../bad", { headers: authedHeaders }), env);
  assert.equal(badTabAuthRes.status, 302);
  assert.equal(badTabAuthRes.headers.get("location"), "/");

  // Valid file download -> 200 attachment
  const dl = await worker.fetch(new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=round-64/model.pt", { headers: authedHeaders }), env);
  assert.equal(dl.status, 200);
  assert.match(dl.headers.get("content-disposition"), /R1-round-64-model\.pt/);
});

test("handleCheckpointFile handles empty files, suffix-only ranges, and zero-length ranges", async () => {
  const makeEnv = (getImpl) => ({
    AUTOSPIRE_STORAGE: "s3://demo-bucket",
    ALLOW_UNAUTHENTICATED_CHECKPOINT_DOWNLOAD: "true",
    AUTOSPIRE_BUCKET: { get: getImpl },
  });

  // 1. obj.size === 0 with range -> 200 with content-length 0 and no invalid Content-Range
  const emptyRes = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=model.json", {
      headers: { range: "bytes=0-10" },
    }),
    makeEnv(async () => ({ body: new Uint8Array([]), size: 0, range: { offset: 0, length: 0 } })),
  );
  assert.equal(emptyRes.status, 200);
  assert.equal(emptyRes.headers.get("content-range"), null);
  assert.equal(emptyRes.headers.get("content-length"), "0");

  // 2. Suffix-only range (bytes=-2 on 5-byte file) -> 206 bytes 3-4/5
  const suffixRes = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=model.json", {
      headers: { range: "bytes=-2" },
    }),
    makeEnv(async () => ({ body: new Uint8Array([4, 5]), size: 5, range: { suffix: 2 } })),
  );
  assert.equal(suffixRes.status, 206);
  assert.equal(suffixRes.headers.get("content-range"), "bytes 3-4/5");
  assert.equal(suffixRes.headers.get("content-length"), "2");

  // 3. range.length === 0 on non-empty file -> 200 with content-length 0 and no invalid Content-Range
  const zeroLenRes = await worker.fetch(
    new Request("https://dashboard.invalid/api/checkpoint-file?exp=R1&file=model.json", {
      headers: { range: "bytes=0-0" },
    }),
    makeEnv(async () => ({ body: new Uint8Array([]), size: 5, range: { offset: 0, length: 0 } })),
  );
  assert.equal(zeroLenRes.status, 200);
  assert.equal(zeroLenRes.headers.get("content-range"), null);
  assert.equal(zeroLenRes.headers.get("content-length"), "0");
});
