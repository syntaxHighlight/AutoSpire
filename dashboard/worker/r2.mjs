// @ts-check
import { parseMaxPoints, sampleSeries } from "./series.mjs";

/**
 * @typedef {import("../src/types/api").RunSummary} RunSummary
 * @typedef {import("../src/types/api").SeriesPayload} SeriesPayload
 */

/**
 * @typedef {{
 *   key: string;
 *   size?: number;
 *   version?: string;
 *   etag?: string;
 * }} R2ListedObject
 */

/**
 * @typedef {{
 *   offset?: number;
 *   length?: number;
 *   suffix?: number;
 * }} R2RangeInfo
 */

/**
 * @typedef {{
 *   body?: ReadableStream<Uint8Array> | Uint8Array | null;
 *   size?: number;
 *   version?: string;
 *   etag?: string;
 *   range?: R2RangeInfo;
 *   json?: () => Promise<unknown>;
 * }} R2ObjectLike
 */

/**
 * @typedef {{
 *   objects: R2ListedObject[];
 *   truncated?: boolean;
 *   cursor?: string;
 * }} R2ListPage
 */

/**
 * @typedef {{
 *   list: (opts: { prefix: string; cursor?: string; limit?: number }) => Promise<R2ListPage>;
 *   get: (key: string, opts?: { range?: Headers }) => Promise<R2ObjectLike | null>;
 *   head: (key: string) => Promise<R2ObjectLike | null>;
 * }} R2BucketLike
 */

/**
 * @typedef {RunSummary & {
 *   dashboard_every_rounds?: number;
 *   dashboard_max_interval_s?: number;
 * }} RunMetadataRecord
 */

/**
 * @typedef {{
 *   version: string | undefined;
 *   etag: string | undefined;
 *   data: RunMetadataRecord;
 * }} CachedMetadataEntry
 */

export const MIN_ACTIVE_WINDOW_SECONDS = 900;
export const SAFE_RUN_ID = /^[a-zA-Z0-9][a-zA-Z0-9._-]*$/;

/** @type {Map<string, { entries: Map<string, CachedMetadataEntry> | undefined }>} */
const metadataByRoot = new Map();

/**
 * @param {unknown} payload
 * @param {number} [status]
 * @returns {Response}
 */
export function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    },
  });
}

/**
 * @param {RunMetadataRecord} meta
 * @returns {number}
 */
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

/**
 * @param {R2BucketLike} bucket
 * @param {string} prefix
 * @returns {Promise<R2ListedObject[]>}
 */
export async function listAllObjects(bucket, prefix) {
  /** @type {R2ListedObject[]} */
  const objects = [];
  /** @type {string | undefined} */
  let cursor;
  do {
    const page = await bucket.list({ prefix, cursor, limit: 1000 });
    objects.push(...page.objects);
    cursor = page.truncated ? page.cursor : undefined;
  } while (cursor);
  return objects;
}

/**
 * @param {R2ObjectLike} object
 * @returns {Promise<SeriesPayload>}
 */
export async function readGzipJson(object) {
  const body = /** @type {ReadableStream<BufferSource>} */ (object.body);
  const decompressed = body.pipeThrough(new DecompressionStream("gzip"));
  return /** @type {Promise<SeriesPayload>} */ (new Response(decompressed).json());
}

/**
 * @param {R2BucketLike} bucket
 * @param {R2ListedObject} listed
 * @param {CachedMetadataEntry | undefined} cached
 * @returns {Promise<CachedMetadataEntry | null>}
 */
export async function readMetadata(bucket, listed, cached) {
  if (cached && cached.version === listed.version && cached.etag === listed.etag) return cached;
  const item = await bucket.get(listed.key);
  if (!item || typeof item.json !== "function") return null;
  try {
    const data = await item.json();
    if (!data || typeof data !== "object") return null;
    // A concurrent upload can change the object between LIST and GET.
    return {
      version: item.version,
      etag: item.etag,
      data: /** @type {RunMetadataRecord} */ (data),
    };
  } catch {
    return null;
  }
}

/**
 * @param {R2BucketLike} bucket
 * @param {string} root
 * @param {string} prefix
 * @returns {Promise<Response>}
 */
export async function handleRuns(bucket, root, prefix) {
  const now = Date.now() / 1000;
  // Only the latest poll can publish. Earlier polls finish into their own detached slots.
  const slot = { entries: metadataByRoot.get(root)?.entries };
  metadataByRoot.set(root, slot);
  const listed = await listAllObjects(bucket, `${prefix}dashboard/meta/`);
  /** @type {Map<string, CachedMetadataEntry>} */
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
        const completed = !isBench && data.completed === true;
        /** @type {RunMetadataRecord} */
        const row = {
          ...data,
          completed,
          active: !isBench && !completed && now - updated <= activeWindowSeconds(data),
        };
        return row;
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

/**
 * @param {R2BucketLike} bucket
 * @param {URL} url
 * @param {string} prefix
 * @param {{ authorized?: boolean }} [options]
 * @returns {Promise<Response>}
 */
export async function handleSeries(bucket, url, prefix, { authorized = false } = {}) {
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
        return /** @type {[string, SeriesPayload]} */ ([id, payload]);
      } catch (err) {
        console.error("Failed to read gzip series:", id, err);
        return null;
      }
    }),
  );

  /** @type {Record<string, SeriesPayload>} */
  const series = {};
  for (const pair of pairs) {
    if (pair) series[pair[0]] = pair[1];
  }
  return jsonResponse({ series });
}

/**
 * @param {R2BucketLike} bucket
 * @param {Request} request
 * @param {string} runId
 * @param {string} prefix
 * @returns {Promise<Response>}
 */
export async function handleModelPreview(bucket, request, runId, prefix) {
  if (!runId || !SAFE_RUN_ID.test(runId) || runId.includes("..")) {
    return jsonResponse({ error: "Invalid run id" }, 400);
  }
  const key = `${prefix}dashboard/models/${runId}.json`;
  const obj = request.method === "HEAD" ? await bucket.head(key) : await bucket.get(key);
  if (!obj) {
    return jsonResponse({ error: "Model preview not found" }, 404);
  }
  /** @type {Record<string, string>} */
  const headers = {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "private, no-store",
  };
  if (typeof obj.size === "number") {
    headers["content-length"] = String(obj.size);
  }
  return new Response(request.method === "HEAD" ? null : /** @type {BodyInit | null} */ (obj.body ?? null), {
    status: 200,
    headers,
  });
}
