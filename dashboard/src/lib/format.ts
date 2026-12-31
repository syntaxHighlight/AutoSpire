import type { NormalizedDashboardConfig } from "../types/config";

export function escHtml(s: unknown): string {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c] ?? c
  ));
}

export function fmtBytes(n: unknown): string {
  if (typeof n !== "number" || !Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function fmtVal(v: unknown, kind?: string): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  switch (kind) {
    case "pct": return `${(v * 100).toFixed(1)}%`;
    case "int": return String(Math.round(v));
    case "num1": return v.toFixed(1);
    case "num3": return v.toFixed(3);
    case "num4": return v.toFixed(4);
    case "gib": return `${v.toFixed(2)} GiB`;
    case "bytes": return fmtBytes(v);
    case "sec": return `${v.toFixed(2)}s`;
    case "sci": return v === 0 ? "0" : v.toExponential(2);
    default: return v.toFixed(2);
  }
}

export function fmtDuration(sec: unknown): string {
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec <= 0) return "—";
  if (sec < 60) return "<1m";
  const d = Math.floor(sec / 86400);
  const h = Math.floor((sec % 86400) / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (d > 0) return `${d}d ${h}h`;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function fmtEtaClock(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "";
  const d = new Date(Date.now() + seconds * 1000);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  const now = new Date();
  const sameDay = d.getFullYear() === now.getFullYear()
    && d.getMonth() === now.getMonth()
    && d.getDate() === now.getDate();
  return sameDay
    ? `${pad(d.getHours())}:${pad(d.getMinutes())}`
    : `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function fmtParams(n: unknown): string {
  if (n == null || !Number.isFinite(Number(n))) return "";
  const v = Number(n);
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(0)}K`;
  return String(Math.round(v));
}

export interface ModelScaleSummary {
  spec: string;
  active: string;
  total: string;
  params: string;
  short: string;
  detail: string;
}

export function formatModelScale(c?: Record<string, unknown> | null): ModelScaleSummary {
  if (!c) return { spec: "", active: "", total: "", params: "", short: "", detail: "" };
  const spec = typeof c.model_spec === "string" ? c.model_spec : "";
  const active = c.active_parameter_count != null ? fmtParams(c.active_parameter_count) : "";
  const total = c.parameter_count != null ? fmtParams(c.parameter_count) : "";
  const params = active && total ? `${active} / ${total}` : (total || active);
  const compactSpec = spec ? spec.replace(/·H\d+$/, "") : "";
  const shortParts: string[] = [];
  if (compactSpec) shortParts.push(compactSpec);
  if (active || total) shortParts.push(active || total);
  const detailParts: string[] = [];
  if (spec) detailParts.push(spec);
  if (c.model_moe_layers != null) detailParts.push(`角色 MoE ${c.model_moe_layers} 层`);
  if (c.model_scene_moe_layers != null) detailParts.push(`场景 MoE ${c.model_scene_moe_layers} 层`);
  if (c.model_critic_layers != null) detailParts.push(`Critic ${c.model_critic_layers} 层`);
  return { spec, active, total, params, short: shortParts.join(" · "), detail: detailParts.join(" · ") };
}

export function localizeToken(v: unknown, cfg: NormalizedDashboardConfig): unknown {
  if (typeof v !== "string") return v;
  if (Object.hasOwn(cfg.characterLabels, v)) return cfg.characterLabels[v];
  if (Object.hasOwn(cfg.configValueLabels, v)) return cfg.configValueLabels[v];
  return v;
}

export function formatConfigValue(v: unknown, cfg: NormalizedDashboardConfig): string {
  if (v === undefined || v === null) return "—";
  if (Array.isArray(v)) return v.map((item) => localizeToken(item, cfg)).join("、");
  if (typeof v === "object") {
    return Object.entries(v as Record<string, unknown>)
      .map(([k, val]) => `${cfg.configLabels[k] || String(localizeToken(k, cfg))} ${formatConfigValue(val, cfg)}`)
      .join(" / ");
  }
  if (typeof v === "boolean") return v ? "是" : "否";
  return String(localizeToken(v, cfg));
}

export function formatIsoTime(ts: unknown): string {
  if (!ts) return "";
  const d = new Date(String(ts));
  if (Number.isNaN(d.getTime())) return String(ts);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function normalizeCols(raw: unknown): string {
  if (raw === "auto" || raw === "0" || raw === 0 || raw == null || raw === "") return "auto";
  const n = parseInt(String(raw), 10);
  if (!Number.isFinite(n) || n < 1) return "auto";
  return String(Math.min(6, n));
}

export function formatColsLabel(cols: unknown): string {
  const norm = normalizeCols(cols);
  return norm === "auto" ? "自动" : `${norm} 列`;
}

export function fmtRawTraceMax(v: number): string {
  if (v <= 0) return "关闭";
  if (v >= 9) return "全部显示";
  return `≤${v} 条`;
}

export function buildConfigKeyToGroupMap(cfg: NormalizedDashboardConfig): Map<string, string> {
  const keyToGroup = new Map<string, string>();
  for (const grp of cfg.configGroups) {
    if (!grp?.id || !Array.isArray(grp.keys)) continue;
    for (const k of grp.keys) keyToGroup.set(k, grp.id);
  }
  return keyToGroup;
}

export interface GroupedConfigBucket<T> {
  label: string;
  items: T[];
}

export function groupConfigItems<T>(
  items: T[],
  getGroupId: (item: T) => string | undefined,
  cfg: NormalizedDashboardConfig,
  { includeModelGroup = false } = {},
): { groups: GroupedConfigBucket<T>[]; useHeaders: boolean } {
  const groupDefs = [
    ...(includeModelGroup ? [{ id: "model", label: "模型规模" }] : []),
    ...cfg.configGroups,
    { id: "other", label: "其他参数" },
  ];
  const buckets = new Map<string, GroupedConfigBucket<T>>(
    groupDefs.map((g) => [g.id, { label: g.label, items: [] }]),
  );
  for (const item of items) {
    const gid = getGroupId(item) || "other";
    if (!buckets.has(gid)) buckets.set(gid, { label: gid, items: [] });
    buckets.get(gid)!.items.push(item);
  }
  const activeGroups = Array.from(buckets.values()).filter((g) => g.items.length > 0);
  return {
    groups: activeGroups,
    useHeaders: cfg.configGroups.length > 0 && activeGroups.length >= 2,
  };
}
