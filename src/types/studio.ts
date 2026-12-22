export type ArtifactTab = "preview" | "code";

export type CodeOutputMode = "chat" | "workspace";

export type SidebarSection = "chat" | "code" | "projects";

export type PreviewIssueKind =
  | "runtime"
  | "blank_screen"
  | "overflow"
  | "overlap"
  | "broken_image"
  | "zero_size"
  | "offscreen";

export interface PreviewIssueItem {
  kind: PreviewIssueKind;
  severity: "error" | "warning";
  message: string;
  selector?: string;
  line?: number;
}

export interface PreviewDomReport {
  ok: boolean;
  viewportWidth: number;
  viewportHeight: number;
  scrollWidth: number;
  scrollHeight: number;
  textLength: number;
  visibleElementCount: number;
  brokenImages: number;
  issues: PreviewIssueItem[];
  checkedAt?: number;
}

export interface DiagnosticItem {
  file: string;
  line: number;
  column: number;
  severity: "error" | "warning";
  source: string;
  message: string;
}

export interface TerminalEntry {
  id: string;
  kind: "command" | "output" | "error" | "warn" | "info" | "diagnostic";
  text: string;
  timestamp: string;
  elapsed_ms?: number;
  file?: string;
  line?: number;
  source?: string;
  diagnostics?: DiagnosticItem[];
}

export interface VerificationReport {
  ok: boolean;
  checks: string[];
  auto_fixes: string[];
  missing_dom_ids?: string[];
  files_verified: string[];
  diagnostics?: DiagnosticItem[];
}

export interface SelfVerificationReport {
  passed: boolean;
  checks: string[];
  warnings: string[];
  runtime_outputs: string[];
  correction?: string | null;
}

export type UiSimpleStatus =
  | "Reading"
  | "Editing"
  | "Checking"
  | "Deleting"
  | "Error";

export interface AgentStepItem {
  step: number;
  tool: string;
  ui_status?: UiSimpleStatus;
  ui_label?: UiSimpleStatus;
  args_preview?: string;
  status?: "running" | "done" | "error";
  ok?: boolean;
  output?: string;
  error_message?: string;
}

export interface EphemeralSearchHit {
  title: string;
  url: string;
  source?: string;
}

export type ThinkMode = "auto" | "on" | "off";

export type ChatRunMode = "fast" | "standard" | "think";

export type ThemeMode = "light" | "dark";

export type StatusStageName =
  | "reading"
  | "searching"
  | "editing"
  | "generating"
  | "error"
  | "done";

export interface StatusStageHistoryItem {
  stage: StatusStageName;
  mode?: ChatRunMode;
  detail?: string;
  errorMessage?: string;
  status: "running" | "done" | "error";
}

export type PipelinePhase =
  | "routing"
  | "searching"
  | "thinking"
  | "workspace_action"
  | "verifying"
  | "deleting"
  | "error"
  | "done";

export interface ChatAttachedImage {
  id: string;
  filename: string;
  dataUrl: string;
  sizeBytes: number;
  mimeType: string;
}

export interface PermissionApprovalItem {
  approval_id: string;
  session_id: string;
  scope: "virtual_workspace" | "host_repo" | string;
  capability: string;
  tool_name: string;
  arguments_preview?: string;
  reason?: string;
  risk_level?: "low" | "medium" | "high" | string;
  status: "pending" | "approved" | "denied" | "expired" | "revoked" | string;
  grant_id?: string;
  error?: string;
}

export interface TraceStageItem {
  stageId: string;
  stage: string;
  label?: string;
  detail?: string;
  triggerSource?: string;
  status: "running" | "done" | "error";
  startedAtMs?: number;
  startedEpochMs?: number;
  durationMs?: number;
  errorMessage?: string;
}

export interface TraceRetrievalItem {
  source: string;
  query?: string;
  skipped: boolean;
  skipReason?: string;
  status: "running" | "done" | "skipped";
  hitsCount?: number;
  durationMs?: number;
  topTitles?: string[];
}

export interface TraceToolCallItem {
  callId: string;
  step: number;
  tool: string;
  argsPreview?: string;
  scope?: string;
  triggerSource?: string;
  status: "running" | "done" | "error";
  ok?: boolean;
  durationMs?: number;
  outputPreview?: string;
  errorMessage?: string;
  blockedReason?: string;
  mutatedPaths?: string[];
}

export interface TracePermissionItem {
  approvalId: string;
  scope: string;
  tool: string;
  reason?: string;
  tsMs?: number;
}

export interface TraceSamplingParams {
  mode?: string;
  temperature?: number;
  top_p?: number;
  min_p?: number;
  top_k?: number;
  repeat_penalty?: number;
  repeat_last_n?: number;
  max_tokens?: number;
  stop?: string[];
  thinking_enabled?: boolean;
}

export interface TraceChunkItem {
  title?: string;
  source?: string;
  score?: number | null;
  path?: string;
  symbol?: string;
}

export interface TraceLlmMetrics {
  model?: string;
  mode?: string;
  routeMode?: string;
  knowledgeLane?: string;
  promptTokens?: number;
  completionTokens?: number;
  maxNewTokens?: number;
  contextSize?: number;
  budgetTotal?: number;
  budgetUsed?: number;
  droppedSections?: string[];
  sectionTokens?: Record<string, number>;
  status?: "running" | "done" | "error";
  finishReason?: string;
  ttftMs?: number;
  durationMs?: number;
  outputChars?: number;
  thinkingEnabled?: boolean;
  finalPrompt?: string;
  rawOutput?: string;
  sampling?: TraceSamplingParams;
}

export interface TraceErrorItem {
  stage?: string;
  errorMessage: string;
  recoverable?: boolean;
  tsMs?: number;
}

export interface ExecutionTrace {
  traceId?: string;
  routeMode?: string;
  knowledgeLane?: string;
  destination?: string;
  routeTriggerSource?: string;
  totalDurationMs?: number;
  finishReason?: string;
  promptTokens?: number;
  completionTokens?: number;
  maxNewTokens?: number;
  contextSize?: number;
  mutatedPaths?: string[];
  chunks?: TraceChunkItem[];
  retrievalSummary?: {
    ragHits?: number;
    webHits?: number;
    chatHistoryHits?: number;
    projectMemoryHits?: number;
  };
  stages: TraceStageItem[];
  retrievals: TraceRetrievalItem[];
  toolCalls: TraceToolCallItem[];
  permissions: TracePermissionItem[];
  errors: TraceErrorItem[];
  llm?: TraceLlmMetrics;
  finalPrompt?: string;
  rawOutput?: string;
  sampling?: TraceSamplingParams;
}

export interface ChatMessage {
  id: string;
  dbId?: number;
  role: "user" | "assistant";
  content: string;
  images?: ChatAttachedImage[];
  isStreaming?: boolean;
  finishReason?: string;
  updatedProjectId?: number;
  workspaceFilesRead?: string[];
  agentSteps?: AgentStepItem[];
  permissionApprovals?: PermissionApprovalItem[];
  verification?: VerificationReport;
  selfVerification?: SelfVerificationReport;
  ephemeralSources?: EphemeralSearchHit[];
  pipelinePhase?: PipelinePhase;
  pipelineMode?: string;
  statusStage?: StatusStageName;
  statusMode?: ChatRunMode;
  statusDetail?: string;
  statusErrorMessage?: string;
  statusHistory?: StatusStageHistoryItem[];
  executionTrace?: ExecutionTrace;
  lastSseSeq?: number;
}

export interface ChatSessionItem {
  session_id: string;
  title: string;
  message_count: number;
  updated_at: string;
}

export interface SavedProject {
  id: number;
  title: string;
  category: string;
  code_content: string;
  files: Record<string, string>;
  plan_markdown?: string;
  description?: string;
  session_id: string;
  chat_id?: string;
  created_at: string;
  updated_at: string;
  snapshots_count?: number;
  verification?: VerificationReport;
}

export interface ProjectSnapshotItem {
  id: number;
  project_id: number;
  label: string;
  created_at: string;
  files?: Record<string, string>;
}

export interface ModelStatusInfo {
  status: "ready" | "loading" | "error" | string;
  model_name: string;
  search_engine?: string;
  parameters?: string;
  acceleration?: string;
  system_prompt?: string;
  think_mode?: ThinkMode;
  temperature?: number;
  is_downloading?: boolean;
  download_percent?: number | null;
  download_mb_done?: number;
  download_mb_total?: number;
  error?: string | null;
}

export interface SystemDiagnostics {
  overall_health: "green" | "yellow" | "red" | string;
  governor_mode: string;
  governor_desc: string;
  max_tokens_allowed: number;
  threads_allowed: number;
  cpu: {
    percent: number;
    cores: number;
    status: string;
    text: string;
    temp: string;
  };
  ram: {
    total_gb: number;
    used_gb: number;
    free_gb: number;
    percent: number;
    status: string;
    text: string;
    app_ram_mb: number;
  };
  battery: {
    percent: number;
    is_plugged: boolean;
    status: string;
    text: string;
  };
  disk: {
    total_gb: number;
    used_gb: number;
    free_gb: number;
    percent: number;
    status: string;
    text: string;
    model_size_mb: number;
    project_size_mb: number;
  };
  gpu: {
    name: string;
    info: string;
    status: string;
    has_nvidia: boolean;
  };
  os_info: string;
}

export interface UserProfile {
  name: string;
  preferred_address: string;
  forbidden_addresses: string[];
  role: string;
  tech_stack: string[];
  response_style: string;
  language_pref: string;
  pinned_facts: string[];
  custom_notes: string;
  updated_at: string;
}

export interface RuntimeBackendSettings {
  web_search_enabled: boolean;
  web_search_timeout_sec: number;
  min_web_timeout_sec?: number;
  max_web_timeout_sec?: number;
  model_path: string;
  rag_db_path: string;
  resolved_model_path?: string;
  loaded_model_path?: string;
  model_exists?: boolean;
  resolved_rag_db_path?: string;
  rag_db_exists?: boolean;
  warnings?: string[];
  model_reload_triggered?: boolean;
}

export interface WebConnectivityTestResult {
  ok: boolean;
  latency_ms: number;
  host: string;
  status_text: string;
  message: string;
}

