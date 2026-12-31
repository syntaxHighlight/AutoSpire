export interface TabSpec {
  id: string;
  label: string;
  group?: string;
}

export interface ChartGroupDef {
  id: string;
  label: string;
}

export interface FormatRule {
  match_contains?: string;
  match_suffix?: string;
  fmt?: string;
  smoothable?: boolean;
  y_min?: number;
  y_max?: number;
  y_bounds?: [number, number];
}

export interface StackItemSpec {
  key: string;
  label: string;
  color?: string;
}

export type ChartKind = "round" | "eval" | "train_char" | "eval_char" | "credit" | "eval_stack" | "round_stack";

export interface ChartSpec {
  id: string;
  tab: string;
  group?: string;
  overview?: boolean;
  overview_group?: string;
  title: string;
  kind: ChartKind;
  key?: string;
  field?: string;
  buckets?: string[];
  stack_items?: StackItemSpec[];
  subsumed_keys?: string[];
  fmt?: string;
  y_min?: number;
  y_max?: number;
  y_bounds?: [number, number];
  smoothable?: boolean;
}

export type CreditChartTuple = [string, string, string, string?, boolean?, string?];

export interface ConfigGroupDef {
  id: string;
  label: string;
  keys: string[];
}

export type ConfigLayoutItem =
  | string
  | { label?: string; keys: string[]; sep?: string }
  | { label?: string; key: string; mode: "count" };

export interface ModelPreviewConfig {
  meta_labels?: Record<string, string>;
  meta_hidden?: string[];
  attr_labels?: Record<string, string>;
  attr_hidden?: string[];
  type_labels?: Record<string, string>;
  port_labels?: Record<string, string>;
  node_labels?: Record<string, string>;
}

export interface DashboardConfig {
  tabs: TabSpec[];
  chart_groups: Record<string, ChartGroupDef[]>;
  format_rules: FormatRule[];
  charts: ChartSpec[];
  credit_charts?: CreditChartTuple[];
  phase_labels: Record<string, Record<string, string>>;
  character_labels: Record<string, string>;
  config_groups: ConfigGroupDef[];
  config_layout: ConfigLayoutItem[];
  config_sidebar_exclude: string[];
  config_labels: Record<string, string>;
  config_value_labels: Record<string, string>;
  config_hidden: string[];
  metric_labels: Record<string, string>;
  model_preview: ModelPreviewConfig;
}

export interface NormalizedDashboardConfig {
  tabs: TabSpec[];
  chartGroups: Record<string, ChartGroupDef[]>;
  charts: ChartSpec[];
  formatRules: FormatRule[];
  characterLabels: Record<string, string>;
  phaseLabels: Record<string, Record<string, string>>;
  configLabels: Record<string, string>;
  configValueLabels: Record<string, string>;
  configHidden: Set<string>;
  configGroups: ConfigGroupDef[];
  configLayout: ConfigLayoutItem[];
  configSidebarExclude: Set<string>;
  metricLabels: Record<string, string>;
  modelMetaLabels: Record<string, string>;
  modelMetaHidden: Set<string>;
  modelAttrLabels: Record<string, string>;
  modelAttrHidden: Set<string>;
  modelPortLabels: Record<string, string>;
  modelNodeLabels: Record<string, string>;
  modelTypeLabels: Record<string, string>;
}

export function normalizeDashboardConfig(cfg?: Partial<DashboardConfig> | null): NormalizedDashboardConfig {
  const tabs = Array.isArray(cfg?.tabs) && cfg.tabs.length
    ? cfg.tabs
    : [{ id: "overview", label: "总览", group: "progress" }];
  const charts: ChartSpec[] = Array.isArray(cfg?.charts) ? cfg.charts.slice() : [];
  for (const tuple of cfg?.credit_charts ?? []) {
    const [tab, field, title, fmt = "num4", overview = false, group] = tuple;
    charts.push({
      id: `${tab}_${field}`,
      kind: "credit",
      tab,
      field,
      title,
      fmt,
      overview,
      ...(group ? { group } : {}),
    });
  }
  const mp = cfg?.model_preview ?? {};
  return {
    tabs,
    chartGroups: cfg?.chart_groups && typeof cfg.chart_groups === "object" ? cfg.chart_groups : {},
    charts,
    formatRules: Array.isArray(cfg?.format_rules) ? cfg.format_rules : [],
    characterLabels: cfg?.character_labels ?? {},
    phaseLabels: cfg?.phase_labels ?? {},
    configLabels: cfg?.config_labels ?? {},
    configValueLabels: cfg?.config_value_labels ?? {},
    configHidden: new Set(Array.isArray(cfg?.config_hidden) ? cfg.config_hidden : []),
    configGroups: Array.isArray(cfg?.config_groups) ? cfg.config_groups : [],
    configLayout: Array.isArray(cfg?.config_layout) ? cfg.config_layout : [],
    configSidebarExclude: new Set(Array.isArray(cfg?.config_sidebar_exclude) ? cfg.config_sidebar_exclude : []),
    metricLabels: cfg?.metric_labels ?? {},
    modelMetaLabels: mp.meta_labels ?? {},
    modelMetaHidden: new Set(Array.isArray(mp.meta_hidden) ? mp.meta_hidden : []),
    modelAttrLabels: mp.attr_labels ?? {},
    modelAttrHidden: new Set(Array.isArray(mp.attr_hidden) ? mp.attr_hidden : []),
    modelPortLabels: mp.port_labels ?? {},
    modelNodeLabels: mp.node_labels ?? {},
    modelTypeLabels: mp.type_labels ?? {},
  };
}
