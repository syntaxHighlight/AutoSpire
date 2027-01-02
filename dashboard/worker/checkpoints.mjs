// @ts-check
import { SAFE_RUN_ID, jsonResponse, listAllObjects } from "./r2.mjs";

/**
 * @typedef {import("../src/types/api").ArchivedLogInfo} ArchivedLogInfo
 * @typedef {import("../src/types/api").CheckpointFileInfo} CheckpointFileInfo
 * @typedef {import("../src/types/api").CheckpointRoundInfo} CheckpointRoundInfo
 * @typedef {import("../src/types/api").CheckpointsResponse} CheckpointsResponse
 * @typedef {import("./r2.mjs").R2BucketLike} R2BucketLike
 */

const SAFE_CHECKPOINT_FILE = /^(?:model\.json|training\.json|round-\d+\/(?:checkpoint\.json|model\.pt|ema_model\.pt|optimizer\.pt))$/;
const SAFE_ARCHIVE_FILE = /^runs\/[a-zA-Z0-9][a-zA-Z0-9._-]*\/events\.jsonl\.gz$/;
const INFERENCE_FILES = new Set(["model.pt", "ema_model.pt", "checkpoint.json", "model.json"]);
const REQUIRED_CHECKPOINT_FILES = ["checkpoint.json", "model.pt", "optimizer.pt"];
const REQUIRED_INFERENCE_FILES = ["checkpoint.json", "model.pt"];

/**
 * @param {R2BucketLike} bucket
 * @param {URL} url
 * @param {string} prefix
 * @returns {Promise<Response>}
 */
export async function handleCheckpoints(bucket, url, prefix) {
  const exp = (url.searchParams.get("exp") || "").trim();
  if (!exp || !SAFE_RUN_ID.test(exp) || exp.includes("..")) {
    return jsonResponse({ error: "Invalid experiment name" }, 400);
  }
  const basePrefix = `${prefix}experiments/${exp}/checkpoints/`;
  const objects = await listAllObjects(bucket, basePrefix);
  /** @type {CheckpointFileInfo[]} */
  const sharedFiles = [];
  /** @type {Map<number, CheckpointFileInfo[]>} */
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
    let bucketFiles = roundsMap.get(roundNum);
    if (!bucketFiles) {
      bucketFiles = [];
      roundsMap.set(roundNum, bucketFiles);
    }
    bucketFiles.push({
      name: fileName,
      path: rel,
      size,
      role: INFERENCE_FILES.has(fileName) ? "inference" : "resume",
    });
  }

  /** @type {CheckpointRoundInfo[]} */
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
  /** @type {ArchivedLogInfo[]} */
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
  /** @type {CheckpointsResponse} */
  const payload = { experiment: exp, shared_files: sharedFiles, rounds, archived_logs: archivedLogs };
  return jsonResponse(payload);
}

/**
 * @param {R2BucketLike} bucket
 * @param {Request} request
 * @param {URL} url
 * @param {string} prefix
 * @returns {Promise<Response>}
 */
export async function handleCheckpointFile(bucket, request, url, prefix) {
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
    /** @type {Record<string, string>} */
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
  /** @type {Record<string, string>} */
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
      /** @type {number} */
      let offset;
      /** @type {number} */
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
  return new Response(/** @type {BodyInit | null} */ (obj.body ?? null), { status, headers });
}
