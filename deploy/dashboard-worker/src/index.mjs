import { parseMaxPoints, sampleSeries } from "./series.mjs";

const MIN_ACTIVE_WINDOW_SECONDS = 900;
const SAFE_RUN_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]*$/;
const SAFE_TAB_ID = /^[a-z0-9][a-z0-9_-]{0,23}$/;
const SAFE_CHECKPOINT_FILE = /^(?:model\.json|training\.json|round-\d+\/(?:checkpoint\.json|model\.pt|optimizer\.pt))$/;
const SAFE_ARCHIVE_FILE = /^runs\/[a-zA-Z0-9][a-zA-Z0-9._-]*\/events\.jsonl\.gz$/;
const INFERENCE_FILES = new Set(["model.pt", "checkpoint.json", "model.json"]);
const REQUIRED_CHECKPOINT_FILES = ["checkpoint.json", "model.pt", "optimizer.pt"];
const REQUIRED_INFERENCE_FILES = ["checkpoint.json", "model.pt"];
const JWKS_CACHE_TTL_MS = 10 * 60 * 1000;
const jwksCache = new Map();
const metadataByRoot = new Map();

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    },
  });
}

function activeWindowSeconds(meta) {
  const every = typeof meta.dashboard_every_rounds === "number" && meta.dashboard_every_rounds > 0
    ? meta.dashboard_every_rounds
    : 32;
  const roundSec = typeof meta.kpi?.round_interval_s === "number" && meta.kpi.round_interval_s > 0
    ? meta.kpi.round_interval_s
    : 0;
  const maxInt = typeof meta.dashboard_max_interval_s === "number" && meta.dashboard_max_interval_s > 0
    ? meta.dashboard_max_interval_s
    : 0;
  const cadence = maxInt > 0 && roundSec > 0
    ? Math.min(maxInt, roundSec * every)
    : (maxInt > 0 ? maxInt : roundSec * every);
  return Math.max(MIN_ACTIVE_WINDOW_SECONDS, cadence * 2.5);
}

function base64UrlDecode(str) {
  const normalized = str.replace(/-/g, "+").replace(/_/g, "/");
  const pad = normalized.length % 4 === 0 ? "" : "=".repeat(4 - (normalized.length % 4));
  const binary = atob(normalized + pad);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function decodeJwtJson(part) {
  return JSON.parse(new TextDecoder().decode(base64UrlDecode(part)));
}

async function fetchJwksKeys(teamDomain, forceRefresh = false) {
  const now = Date.now();
  const cached = jwksCache.get(teamDomain);
  if (!forceRefresh && cached && now - cached.fetchedAt < JWKS_CACHE_TTL_MS) {
    return cached.keys;
  }
  const resp = await fetch(`https://${teamDomain}/cdn-cgi/access/certs`, {
    headers: { accept: "application/json" },
  });
  if (!resp.ok) {
    throw new Error(`JWKS fetch failed: ${resp.status}`);
  }
  const body = await resp.json();
  const keys = new Map();
  if (Array.isArray(body?.keys)) {
    for (const jwk of body.keys) {
      if (jwk?.kty !== "RSA" || typeof jwk.kid !== "string" || !jwk.kid) continue;
      try {
        const cryptoKey = await crypto.subtle.importKey(
          "jwk",
          jwk,
          { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
          false,
          ["verify"],
        );
        keys.set(jwk.kid, cryptoKey);
      } catch {
        // Ignore malformed JWK entries
      }
    }
  }
  jwksCache.set(teamDomain, { keys, fetchedAt: now });
  return keys;
}

async function verifyAccessJwt(token, teamDomain, expectedAud) {
  const parts = token.split(".");
  if (parts.length !== 3 || parts.some((p) => !p)) return false;
  const [headerB64, payloadB64, sigB64] = parts;
  let header;
  let payload;
  let signature;
  try {
    header = decodeJwtJson(headerB64);
    payload = decodeJwtJson(payloadB64);
    signature = base64UrlDecode(sigB64);
  } catch {
    return false;
  }
  if (header?.alg !== "RS256" || typeof header.kid !== "string" || !header.kid) {
    return false;
  }
  const expectedIssuer = `https://${teamDomain}`;
  if (payload?.iss !== expectedIssuer) return false;
  const audMatch = Array.isArray(payload.aud)
    ? payload.aud.includes(expectedAud)
    : payload.aud === expectedAud;
  if (!audMatch) return false;
  const now = Math.floor(Date.now() / 1000);
  if (typeof payload.exp !== "number" || payload.exp <= now) return false;
  if (payload.nbf !== undefined && (typeof payload.nbf !== "number" || payload.nbf > now)) {
    return false;
  }
  try {
    let keys = await fetchJwksKeys(teamDomain, false);
    let key = keys.get(header.kid);
    if (!key) {
      keys = await fetchJwksKeys(teamDomain, true);
      key = keys.get(header.kid);
    }
    if (!key) return false;
    const signedData = new TextEncoder().encode(`${headerB64}.${payloadB64}`);
    return await crypto.subtle.verify("RSASSA-PKCS1-v1_5", key, signature, signedData);
  } catch {
    return false;
  }
}

function readCookie(request, name) {
  const raw = request.headers.get("cookie");
  if (!raw) return "";
  for (const part of raw.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    if (part.slice(0, eq).trim() === name) {
      return part.slice(eq + 1).trim();
    }
  }
  return "";
}

async function isAccessAuthorized(request, env) {
  if (env.ALLOW_UNAUTHENTICATED_CHECKPOINT_DOWNLOAD === "true") {
    return true;
  }
  const jwt = request.headers.get("cf-access-jwt-assertion")?.trim() || readCookie(request, "CF_Authorization");
  if (!jwt) {
    return false;
  }
  const teamDomain = env.CF_ACCESS_TEAM_DOMAIN?.trim().replace(/^https?:\/\//, "").replace(/\/+$/, "");
  const expectedAud = env.CF_ACCESS_AUD?.trim();
  if (!teamDomain || !expectedAud) {
    console.warn("Access auth denied: missing CF_ACCESS_TEAM_DOMAIN or CF_ACCESS_AUD");
    return false;
  }
  const valid = await verifyAccessJwt(jwt, teamDomain, expectedAud);
  if (!valid) {
    console.warn("Access auth denied: JWT verification failed");
  }
  return valid;
}

async function requireCheckpointAccess(request, env) {
  if (await isAccessAuthorized(request, env)) {
    return null;
  }
  return jsonResponse({ error: "Cloudflare Access authentication required" }, 401);
}

async function listAllObjects(bucket, prefix) {
  const objects = [];
  let cursor;
  do {
    const page = await bucket.list({ prefix, cursor, limit: 1000 });
    objects.push(...page.objects);
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  return objects;
}

async function readGzipJson(object) {
  const decompressed = object.body.pipeThrough(new DecompressionStream("gzip"));
  return new Response(decompressed).json();
}

async function readMetadata(bucket, listed, cached) {
  if (cached && cached.version === listed.version && cached.etag === listed.etag) return cached;
  const item = await bucket.get(listed.key);
  if (!item) return null;
  try {
    const data = await item.json();
    if (!data || typeof data !== "object") return null;
    // A concurrent upload can change the object between LIST and GET.
    return { version: item.version, etag: item.etag, data };
  } catch {
    return null;
  }
}

async function handleRuns(bucket, root, prefix) {
  const now = Date.now() / 1000;
  // Only the latest poll can publish. Earlier polls finish into their own detached slots.
  const slot = { entries: metadataByRoot.get(root)?.entries };
  metadataByRoot.set(root, slot);
  const listed = await listAllObjects(bucket, `${prefix}dashboard/meta/`);
  const current = new Map();
  const entries = await Promise.all(
    listed
      .filter((obj) => obj.key.endsWith(".json"))
      .map(async (obj) => {
        const metadata = await readMetadata(bucket, obj, slot.entries?.get(obj.key));
        if (!metadata) return null;
        if (metadata.version || metadata.etag) current.set(obj.key, metadata);
        const { data } = metadata;
        const updated = typeof data.updated_at === "number" ? data.updated_at : 0;
        const isBench = Boolean(data.benchmark && Object.keys(data.benchmark).length > 0);
        const completed = !isBench && (
          typeof data.completed === "boolean"
            ? data.completed
            : (typeof data.target_rounds === "number"
              && data.target_rounds > 0
              && (data.latest_round || 0) >= data.target_rounds)
        );
        return {
          ...data,
          completed,
          active: !isBench && !completed && now - updated <= activeWindowSeconds(data),
        };
      }),
  );
  slot.entries = current;
  const runs = entries
    .filter((row) => row !== null)
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0) || String(b.id).localeCompare(String(a.id)));
  return jsonResponse({
    root,
    server_time: now,
    runs,
  });
}

async function handleSeries(bucket, url, prefix, { authorized = false } = {}) {
  const rawRuns = url.searchParams.get("runs") || "";
  const maxPoints = parseMaxPoints(url.searchParams.get("max_points"));
  const runIds = Array.from(
    new Set(
      rawRuns
        .split(",")
        .map((item) => item.trim())
        .filter((item) => item && SAFE_RUN_ID.test(item) && !item.includes("..")),
    ),
  );

  const pairs = await Promise.all(
    runIds.map(async (id) => {
      const gz = await bucket.get(`${prefix}dashboard/runs/${id}.json.gz`);
      if (!gz) return null;
      try {
        const payload = await readGzipJson(gz);
        if (!authorized && payload && typeof payload === "object") {
          delete payload.adjustments;
          payload.adjustments_locked = true;
        }
        if (maxPoints !== null) sampleSeries(payload, maxPoints);
        return [id, payload];
      } catch (err) {
        console.error("Failed to read gzip series:", id, err);
        return null;
      }
    }),
  );

  const series = {};
  for (const pair of pairs) {
    if (pair) series[pair[0]] = pair[1];
  }
  return jsonResponse({ series });
}

async function handleModelPreview(bucket, request, runId, prefix) {
  if (!runId || !SAFE_RUN_ID.test(runId) || runId.includes("..")) {
    return jsonResponse({ error: "Invalid run id" }, 400);
  }
  const key = `${prefix}dashboard/models/${runId}.json`;
  const obj = request.method === "HEAD" ? await bucket.head(key) : await bucket.get(key);
  if (!obj) {
    return jsonResponse({ error: "Model preview not found" }, 404);
  }
  const headers = {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "private, no-store",
  };
  if (typeof obj.size === "number") {
    headers["content-length"] = String(obj.size);
  }
  return new Response(request.method === "HEAD" ? null : obj.body, { status: 200, headers });
}

async function handleCheckpoints(bucket, url, prefix) {
  const exp = (url.searchParams.get("exp") || "").trim();
  if (!exp || !SAFE_RUN_ID.test(exp) || exp.includes("..")) {
    return jsonResponse({ error: "Invalid experiment name" }, 400);
  }
  const basePrefix = `${prefix}experiments/${exp}/checkpoints/`;
  const objects = await listAllObjects(bucket, basePrefix);
  const sharedFiles = [];
  const roundsMap = new Map();

  for (const obj of objects) {
    const rel = obj.key.slice(basePrefix.length);
    if (!SAFE_CHECKPOINT_FILE.test(rel)) continue;
    const size = typeof obj.size === "number" ? obj.size : 0;
    if (!rel.includes("/")) {
      sharedFiles.push({
        name: rel,
        path: rel,
        size,
        role: INFERENCE_FILES.has(rel) ? "inference" : "resume",
      });
      continue;
    }
    const [roundDir, fileName] = rel.split("/");
    const roundNum = Number(roundDir.slice("round-".length));
    if (!Number.isFinite(roundNum)) continue;
    if (!roundsMap.has(roundNum)) roundsMap.set(roundNum, []);
    roundsMap.get(roundNum).push({
      name: fileName,
      path: rel,
      size,
      role: INFERENCE_FILES.has(fileName) ? "inference" : "resume",
    });
  }

  const rounds = Array.from(roundsMap.entries())
    .sort((a, b) => b[0] - a[0])
    .map(([round, files]) => {
      const sortedFiles = files.sort((a, b) => a.name.localeCompare(b.name));
      const names = new Set(sortedFiles.map((f) => f.name));
      const missing_files = REQUIRED_CHECKPOINT_FILES.filter((name) => !names.has(name));
      const complete = missing_files.length === 0;
      const inference_ready = REQUIRED_INFERENCE_FILES.every((name) => names.has(name));
      return {
        round,
        complete,
        inference_ready,
        missing_files,
        files: sortedFiles,
      };
    });
  sharedFiles.sort((a, b) => a.name.localeCompare(b.name));

  const runsPrefix = `${prefix}experiments/${exp}/runs/`;
  const runObjects = await listAllObjects(bucket, runsPrefix);
  const archivedLogs = [];
  for (const obj of runObjects) {
    const rel = `runs/${obj.key.slice(runsPrefix.length)}`;
    if (!SAFE_ARCHIVE_FILE.test(rel) || rel.includes("..")) continue;
    const runId = rel.split("/")[1];
    archivedLogs.push({
      run_id: runId,
      name: "events.jsonl.gz",
      path: rel,
      size: typeof obj.size === "number" ? obj.size : 0,
    });
  }
  archivedLogs.sort((a, b) => b.run_id.localeCompare(a.run_id));
  return jsonResponse({ experiment: exp, shared_files: sharedFiles, rounds, archived_logs: archivedLogs });
}

async function handleCheckpointFile(bucket, request, url, prefix) {
  const exp = (url.searchParams.get("exp") || "").trim();
  const rel = (url.searchParams.get("file") || "").trim();
  const isCkpt = SAFE_CHECKPOINT_FILE.test(rel);
  const isArchive = SAFE_ARCHIVE_FILE.test(rel) && !rel.includes("..");
  if (!exp || !SAFE_RUN_ID.test(exp) || exp.includes("..") || (!isCkpt && !isArchive)) {
    return jsonResponse({ error: "Invalid checkpoint file request" }, 400);
  }
  const key = isCkpt
    ? `${prefix}experiments/${exp}/checkpoints/${rel}`
    : `${prefix}experiments/${exp}/${rel}`;
  const flatName = `${exp}-${rel.replaceAll("/", "-")}`;
  if (request.method === "HEAD") {
    const head = await bucket.head(key);
    if (!head) return jsonResponse({ error: "Checkpoint file not found" }, 404);
    const headers = {
      "content-type": rel.endsWith(".json") ? "application/json; charset=utf-8" : "application/octet-stream",
      "content-disposition": `attachment; filename="${flatName}"`,
      "accept-ranges": "bytes",
      "cache-control": "no-store",
    };
    if (typeof head.size === "number") headers["content-length"] = String(head.size);
    return new Response(null, { status: 200, headers });
  }
  const obj = await bucket.get(key, { range: request.headers });
  if (!obj) {
    return jsonResponse({ error: "Checkpoint file not found" }, 404);
  }
  const headers = {
    "content-type": rel.endsWith(".json") ? "application/json; charset=utf-8" : "application/octet-stream",
    "content-disposition": `attachment; filename="${flatName}"`,
    "accept-ranges": "bytes",
    "cache-control": "no-store",
  };
  let status = 200;
  if (obj.range && typeof obj.size === "number") {
    if (obj.size === 0) {
      headers["content-length"] = "0";
    } else {
      let offset;
      let length;
      if (typeof obj.range.suffix === "number") {
        const suffix = Math.max(0, Math.min(obj.range.suffix, obj.size));
        offset = obj.size - suffix;
        length = suffix;
      } else {
        offset = obj.range.offset ?? 0;
        length = obj.range.length ?? Math.max(0, obj.size - offset);
      }
      if (length > 0 && offset >= 0 && offset < obj.size) {
        const clampedLength = Math.min(length, obj.size - offset);
        headers["content-range"] = `bytes ${offset}-${offset + clampedLength - 1}/${obj.size}`;
        headers["content-length"] = String(clampedLength);
        status = 206;
      } else {
        headers["content-length"] = "0";
      }
    }
  } else if (typeof obj.size === "number") {
    headers["content-length"] = String(obj.size);
  }
  return new Response(obj.body, { status, headers });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Method not allowed" }, 405);
    }
    const isApi = url.pathname === "/api/runs"
      || url.pathname === "/api/series"
      || url.pathname === "/api/checkpoints"
      || url.pathname === "/api/checkpoint-file"
      || url.pathname === "/api/checkpoint-auth"
      || (url.pathname.startsWith("/api/model-preview/") && url.pathname.endsWith(".json"));

    if (isApi) {
      // Preserve object-key spelling (including spaces) just like parse_storage.
      const uri = env.AUTOSPIRE_STORAGE?.trim().replace(/\/+$/, "");
      const match = /^s3:\/\/([a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9])(?:\/+(.*))?$/.exec(uri);
      if (!match) return jsonResponse({ error: "Expected AUTOSPIRE_STORAGE=s3://bucket[/prefix]" }, 500);
      const [, bucket, path] = match;
      const prefix = path ? `${path}/` : "";
      const displayPath = path && /\s$/.test(path) ? prefix : path;
      const root = displayPath ? `s3://${bucket}/${displayPath}` : `s3://${bucket}`;

      if (url.pathname === "/api/runs") {
        return handleRuns(env.AUTOSPIRE_BUCKET, root, prefix);
      }
      if (url.pathname === "/api/series") {
        const authorized = await isAccessAuthorized(request, env);
        return handleSeries(env.AUTOSPIRE_BUCKET, url, prefix, { authorized });
      }
      const denied = await requireCheckpointAccess(request, env);
      if (denied) return denied;
      if (url.pathname.startsWith("/api/model-preview/") && url.pathname.endsWith(".json")) {
        const runId = url.pathname.slice("/api/model-preview/".length, -".json".length);
        return handleModelPreview(env.AUTOSPIRE_BUCKET, request, runId, prefix);
      }
      if (url.pathname === "/api/checkpoint-auth") {
        const exp = (url.searchParams.get("exp") || "").trim();
        const tab = (url.searchParams.get("tab") || "").trim();
        const safeExp = exp && SAFE_RUN_ID.test(exp) && !exp.includes("..") ? exp : "";
        const safeTab = tab && SAFE_TAB_ID.test(tab) ? tab : "";
        const dest = safeTab
          ? `/#${safeTab}`
          : (safeExp ? `/?open_checkpoints=${encodeURIComponent(safeExp)}` : "/");
        return new Response(null, {
          status: 302,
          headers: { location: dest, "cache-control": "no-store" },
        });
      }
      if (url.pathname === "/api/checkpoints") {
        return handleCheckpoints(env.AUTOSPIRE_BUCKET, url, prefix);
      }
      if (url.pathname === "/api/checkpoint-file") {
        return handleCheckpointFile(env.AUTOSPIRE_BUCKET, request, url, prefix);
      }
    }
    return env.ASSETS.fetch(request);
  },
};
