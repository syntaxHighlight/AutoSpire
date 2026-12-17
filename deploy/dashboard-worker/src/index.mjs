const ACTIVE_WINDOW_SECONDS = 120;
const SAFE_RUN_ID = /^[a-zA-Z0-9._-]+$/;

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
    },
  });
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

async function handleRuns(bucket) {
  const now = Date.now() / 1000;
  const listed = await listAllObjects(bucket, "dashboard/meta/");
  const entries = await Promise.all(
    listed
      .filter((obj) => obj.key.endsWith(".json"))
      .map(async (obj) => {
        const item = await bucket.get(obj.key);
        if (!item) return null;
        try {
          const data = await item.json();
          const updated = typeof data.updated_at === "number" ? data.updated_at : 0;
          const isBench = Boolean(data.benchmark && Object.keys(data.benchmark).length > 0);
          return {
            ...data,
            active: !isBench && now - updated <= ACTIVE_WINDOW_SECONDS,
          };
        } catch {
          return null;
        }
      }),
  );
  const runs = entries
    .filter((row) => row !== null)
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0) || String(b.id).localeCompare(String(a.id)));
  return jsonResponse({
    root: "r2://autospire",
    server_time: now,
    runs,
  });
}

async function handleSeries(bucket, url) {
  const rawRuns = url.searchParams.get("runs") || "";
  const runIds = rawRuns
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item && SAFE_RUN_ID.test(item));

  const pairs = await Promise.all(
    runIds.map(async (id) => {
      const gz = await bucket.get(`dashboard/runs/${id}.json.gz`);
      if (gz) {
        try {
          return [id, await readGzipJson(gz)];
        } catch {
          return null;
        }
      }
      const plain = await bucket.get(`dashboard/runs/${id}.json`);
      if (plain) {
        try {
          return [id, await plain.json()];
        } catch {
          return null;
        }
      }
      return null;
    }),
  );

  const series = {};
  for (const pair of pairs) {
    if (pair) series[pair[0]] = pair[1];
  }
  return jsonResponse({ series });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResponse({ error: "Method not allowed" }, 405);
    }
    if (url.pathname === "/api/runs") {
      return handleRuns(env.AUTOSPIRE_BUCKET);
    }
    if (url.pathname === "/api/series") {
      return handleSeries(env.AUTOSPIRE_BUCKET, url);
    }
    return env.ASSETS.fetch(request);
  },
};
