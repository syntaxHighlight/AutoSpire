import type { CheckpointsResponse, ModelGraphDoc, RunSummary, SeriesPayload } from "../types/api";
import type { DashboardConfig } from "../types/config";

export function isAuthRequiredResponse(res: Pick<Response, "type" | "status" | "ok" | "headers">): boolean {
  const ct = res.headers?.get?.("content-type") || "";
  return res.type === "opaqueredirect"
    || res.status === 0
    || res.status === 401
    || res.status === 403
    || (res.ok && Boolean(ct) && !ct.includes("application/json"));
}

export async function fetchDashboardConfig(): Promise<DashboardConfig> {
  const res = await fetch("/dashboard-config.json", { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as DashboardConfig;
}

export async function fetchRuns(): Promise<RunSummary[]> {
  const res = await fetch("/api/runs", { cache: "no-store" });
  if (!res.ok) throw new Error(`/api/runs HTTP ${res.status}`);
  const data = (await res.json()) as { runs?: RunSummary[] };
  if (!data || !Array.isArray(data.runs)) throw new Error("Invalid /api/runs payload");
  return data.runs;
}

export async function fetchSeries(
  runIds: string[],
  maxPoints: number,
  signal?: AbortSignal,
): Promise<Record<string, SeriesPayload>> {
  const q = encodeURIComponent(runIds.join(","));
  const res = await fetch(`/api/series?runs=${q}&max_points=${maxPoints}`, {
    cache: "no-store",
    ...(signal ? { signal } : {}),
  });
  if (!res.ok) throw new Error(`/api/series HTTP ${res.status}`);
  const data = (await res.json()) as { series?: Record<string, SeriesPayload> };
  if (!data || typeof data.series !== "object" || data.series === null) {
    throw new Error("Invalid /api/series payload");
  }
  return data.series;
}

export async function fetchFullRunSeries(runId: string): Promise<SeriesPayload> {
  const res = await fetch(`/api/series?runs=${encodeURIComponent(runId)}&max_points=0`);
  if (!res.ok) throw new Error(`/api/series HTTP ${res.status}`);
  const data = (await res.json()) as { series?: Record<string, SeriesPayload> };
  const payload = data?.series?.[runId];
  if (!payload) throw new Error(`Missing full series for ${runId}`);
  return payload;
}

export type AuthFetchResult<T> =
  | { status: "ok"; data: T }
  | { status: "auth" }
  | { status: "unavailable" };

export async function fetchCheckpoints(exp: string): Promise<AuthFetchResult<CheckpointsResponse>> {
  const res = await fetch(`/api/checkpoints?exp=${encodeURIComponent(exp)}`, {
    redirect: "manual",
    credentials: "same-origin",
  });
  if (isAuthRequiredResponse(res)) return { status: "auth" };
  if (!res.ok) return { status: "unavailable" };
  return { status: "ok", data: (await res.json()) as CheckpointsResponse };
}

export async function fetchModelPreview(runId: string): Promise<AuthFetchResult<ModelGraphDoc>> {
  const res = await fetch(`/api/model-preview/${encodeURIComponent(runId)}.json`, {
    redirect: "manual",
    credentials: "same-origin",
  });
  if (isAuthRequiredResponse(res)) return { status: "auth" };
  if (!res.ok) return { status: "unavailable" };
  return { status: "ok", data: (await res.json()) as ModelGraphDoc };
}
