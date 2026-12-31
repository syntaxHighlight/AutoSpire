export const RUN_COLOR_VARS = [
  "--c-run-0", "--c-run-1", "--c-run-2", "--c-run-3",
  "--c-run-4", "--c-run-5", "--c-run-6", "--c-run-7",
] as const;

export const CHAR_COLOR_VARS: Record<string, string> = {
  "铁甲战士": "--c-char-ironclad",
  "静默猎手": "--c-char-silent",
  "故障机器人": "--c-char-defect",
  "储君": "--c-char-regent",
  "亡灵契约师": "--c-char-necrobinder",
  "愚者": "--c-char-fool",
};

export const CHAR_ORDER = Object.keys(CHAR_COLOR_VARS);
export const RUN_COLORS = RUN_COLOR_VARS.map((v) => `var(${v})`);
export const CHAR_COLORS: Record<string, string> = Object.fromEntries(
  Object.entries(CHAR_COLOR_VARS).map(([k, v]) => [k, `var(${v})`]),
);

export type ThemeMode = "auto" | "dark" | "light";
export type EffectiveTheme = "dark" | "light";

const colorCache = new Map<string, string>();

export function clearColorCache(): void {
  colorCache.clear();
}

export function resolveCssColor(varOrColor: string): string {
  const cached = colorCache.get(varOrColor);
  if (cached !== undefined) return cached;
  const key = varOrColor.replace(/^var\((.+)\)$/, "$1");
  const resolved = key.startsWith("--") && typeof document !== "undefined" && typeof getComputedStyle === "function"
    ? getComputedStyle(document.documentElement).getPropertyValue(key).trim()
    : key;
  colorCache.set(varOrColor, resolved);
  return resolved;
}

export function sortedChars(bag: Record<string, unknown>): string[] {
  return CHAR_ORDER.filter((c) => Boolean(bag[c])).concat(
    Object.keys(bag).filter((c) => !CHAR_ORDER.includes(c)),
  );
}

export function runColor(runId: string): string {
  const s = String(runId ?? "");
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return RUN_COLORS[(h >>> 0) % RUN_COLORS.length];
}

export function resolveEffectiveTheme(mode: ThemeMode): EffectiveTheme {
  if (mode === "light") return "light";
  if (mode === "dark") return "dark";
  const prefersLight = Boolean(
    typeof window !== "undefined"
    && window.matchMedia
    && window.matchMedia("(prefers-color-scheme: light)").matches,
  );
  return prefersLight ? "light" : "dark";
}
