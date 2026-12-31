export interface CurriculumCascadeStep {
  ascension: number;
  next_ascension: number;
  win_rate?: number | null;
  promoted?: boolean;
}

export interface CurriculumEntry {
  next_ascension?: number | null;
  attempts?: number | null;
  win_rate?: number | null;
  forced_by_win_rate?: boolean | null;
  passed?: boolean | null;
  consecutive_passes?: number | null;
  promoted?: boolean | null;
  in_backoff?: boolean | null;
  peak_eval_win_rate?: number | null;
  promoted_round?: number | null;
  reasons?: unknown;
  cascade?: CurriculumCascadeStep[] | null;
}

export interface CharEvalSummary {
  round: number;
  mean_floors?: number | null;
  max_floors?: number | null;
  win_rate?: number | null;
  boss_rate?: number | null;
  boss2_rate?: number | null;
  ascension: number;
  wins: number;
  valid_runs: number;
  curriculum?: CurriculumEntry | null;
}

export interface LatestEvalSummary {
  round: number;
  panel?: string;
  mean_win_rate?: number | null;
  curriculum_mean_win_rate?: number | null;
  mean_floors?: number | null;
}

export interface RunKpi {
  round?: number;
  terminal_runs?: number | null;
  mean_floors?: number | null;
  max_floors?: number | null;
  win_rate?: number | null;
  act1_boss_win_rate?: number | null;
  act2_boss_win_rate?: number | null;
  throughput_dec_s?: number | null;
  gpu_peak_gib?: number | null;
  critic_ev?: number | null;
  round_interval_s?: number | null;
  elapsed_seconds?: number | null;
  bootstrap_policy_kl?: number | null;
  bootstrap_critic_bce?: number | null;
  bootstrap_critic_ev?: number | null;
}

export interface BenchmarkSummary {
  opening_sha256?: string | null;
  warmup_rounds?: number | null;
  measured_rounds?: number | null;
  drain_rounds?: number | null;
  groups_per_round?: number | null;
  group_size?: number | null;
  committed_policy_decisions_per_second?: number | null;
  capture_decisions_per_second?: number | null;
  update_decisions_per_second?: number | null;
}

export interface RunSummary {
  id: string;
  name: string;
  experiment?: string;
  path?: string;
  latest_round: number;
  synced_round?: number | null;
  completed_round?: number | null;
  benchmark?: BenchmarkSummary | null;
  gpu?: Record<string, number | null> | null;
  round_count?: number;
  eval_count?: number;
  target_rounds?: number | null;
  completed?: boolean;
  active?: boolean;
  updated_at?: number;
  file_bytes?: number;
  config?: Record<string, unknown>;
  kpi?: RunKpi;
  latest_eval?: LatestEvalSummary | null;
  latest_eval_by_char?: Record<string, CharEvalSummary>;
  adjustment_count?: number;
}

export interface AdjustmentChange {
  key: string;
  before: unknown;
  after: unknown;
}

export interface AdjustmentEntry {
  round?: number | null;
  optimizer_updates?: number | null;
  timestamp?: string | null;
  mode?: string | null;
  run_id?: string | null;
  commit?: string | null;
  note?: string | null;
  changes?: AdjustmentChange[];
  config?: Record<string, unknown>;
}

export interface EvalCharSeries {
  steps: number[];
  floors?: (number | null)[];
  win_rate?: (number | null)[];
  boss_rate?: (number | null)[];
  boss2_rate?: (number | null)[];
  ascension?: (number | null)[];
  [field: string]: (number | null)[] | undefined;
}

export interface SeriesPayload {
  id?: string;
  round_steps?: number[];
  round_elapsed?: (number | null)[];
  round_metrics?: Record<string, (number | null)[]>;
  train_chars?: Record<string, Record<string, (number | null)[]>>;
  eval_steps?: number[];
  eval_metrics?: Record<string, (number | null)[]>;
  eval_chars?: Record<string, EvalCharSeries>;
  latest_eval_by_char?: Record<string, CharEvalSummary>;
  kpi?: RunKpi;
  config?: Record<string, unknown>;
  adjustments?: AdjustmentEntry[];
  adjustments_locked?: boolean;
}

export interface CheckpointFileInfo {
  name: string;
  path: string;
  size: number;
  role?: "inference" | "resume" | string;
}

export interface CheckpointRoundInfo {
  round: number;
  complete?: boolean;
  inference_ready?: boolean;
  missing_files?: string[];
  files: CheckpointFileInfo[];
}

export interface ArchivedLogInfo {
  run_id: string;
  name: string;
  path: string;
  size: number;
}

export interface CheckpointsResponse {
  experiment: string;
  shared_files: CheckpointFileInfo[];
  rounds: CheckpointRoundInfo[];
  archived_logs: ArchivedLogInfo[];
}

export interface ModelGraphAttr {
  name: string;
  value: unknown;
}

export interface ModelGraphPort {
  name?: string;
}

export interface ModelGraphRawNode {
  name: string;
  type?: { name?: string };
  inputs?: ModelGraphPort[];
  outputs?: ModelGraphPort[];
  attributes?: ModelGraphAttr[];
  subnodes?: ModelGraphRawNode[];
}

export interface ModelGraphMeta {
  name: string;
  value: string;
}

export interface ModelGraphDoc {
  format?: string;
  description?: string;
  metadata?: ModelGraphMeta[];
  modules?: Array<{
    inputs?: ModelGraphPort[];
    outputs?: ModelGraphPort[];
    nodes?: ModelGraphRawNode[];
  }>;
}
