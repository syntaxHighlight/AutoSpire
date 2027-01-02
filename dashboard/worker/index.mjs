// @ts-check
import { isAccessAuthorized, requireCheckpointAccess } from "./auth.mjs";
import { handleCheckpointFile, handleCheckpoints } from "./checkpoints.mjs";
import { SAFE_RUN_ID, handleModelPreview, handleRuns, handleSeries, jsonResponse } from "./r2.mjs";

/**
 * @typedef {import("./auth.mjs").AccessAuthEnv & {
 *   AUTOSPIRE_STORAGE?: string;
 *   AUTOSPIRE_BUCKET: import("./r2.mjs").R2BucketLike;
 *   ASSETS: { fetch: (request: Request) => Promise<Response> };
 * }} WorkerEnv
 */

const SAFE_TAB_ID = /^[a-z0-9][a-z0-9_-]{0,23}$/;

export default {
  /**
   * @param {Request} request
   * @param {WorkerEnv} env
   * @returns {Promise<Response>}
   */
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
      const uri = env.AUTOSPIRE_STORAGE?.trim().replace(/\/+$/, "") || "";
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
