export type Status = 'queued' | 'planning' | 'running' | 'loading' | 'generating' | 'validating' |
  'scoring' | 'analyzing' | 'completed' | 'partial' | 'failed' | 'cancelled' | 'interrupted'
export const settled = (value?: string) => ['completed', 'partial', 'failed', 'cancelled', 'interrupted'].includes(value ?? '')
export type Preview = { time_s: number[]; end_s: number[]; min: number[]; max: number[]; duration_s?: number; sample_rate_hz: number }
export type EventPoint = { start_s: number; end_s: number; peak_s: number; peak_rms_relative: number }
export type Metrics = {
  duration_s: number; peak_relative: number; rms_relative: number; dominant_hz: number | null;
  centroid_hz: number | null; quiet_fraction: number; envelope_rms: number[];
  envelope_step_s: number; envelope_trend: string; events: EventPoint[]; band_edges_hz: number[];
  band_energy_fraction: number[]; phases: { start_s: number; end_s: number; rms_relative: number; dominant_hz: number | null }[]
}
export type Check = { kind: string; status: string; severity: string; measured?: unknown; reason?: string }
export type Candidate = {
  signal_id?: string; ordinal?: number; candidate_id?: string; generator_id?: string; seed?: number;
  canonical_sha256: string; source: string; properties?: Partial<Metrics>;
  generation_source?: 'cached' | 'actual_generated' | 'actual_attempt_failed';
  constraints?: { hard_constraints: string; checks: Check[] };
  reward?: { score: number; task: 'text' | 'audio'; rank: number } | null; semantic_score?: number | null;
  waveform_preview?: Preview; analysis?: { waveform_preview?: Preview };
}
export type Step = { step_id: string; tool: string; purpose: string; parameters?:Record<string,unknown> }
export type ToolCall = { parameters?:Record<string,unknown>; tool: string; status?: string; elapsed_s?: number; result?: Record<string, unknown> }
export type Correction = {
  round?: number; trigger?: Check[]; action?: {tool:string;purpose:string}; before?: Candidate; after?: Candidate; retained?: boolean
}
export type Turn = {
  turn_id: string; user_message: string; status: Status; stage?: string; current_tool?: string; elapsed_s?: number;
  version_id?:string; selected_signal?: string; design_status?: string; cancellation_requested?: boolean; provider_identity?: string;
  planner_source?: 'online_response' | 'fixture' | 'offline_rule';
  planner_fallback?: { status: string; detail: string; code: string };
  planner_attempt?: number; requested_model?: string; requested_reasoning_effort?: string;
  completed_tool_calls?: number;
  planner_attempts?: {outcome:string; category?:string; detail?:string}[];
  provider?: { calls?: number; usage?: { total_tokens: number } | null; response_s?: number;
    returned_model?: string; requested_model?: string; reasoning_effort?: string | null;
    returned_reasoning_effort?: string | null };
  attachment_id?: string; parsed_intent?: Record<string, unknown>; intent?: Record<string, unknown>;
  design_plan?: Step[]; tool_calls?: ToolCall[]; corrections?: Correction[];
  warning?: string; warnings?: Record<string, unknown>[]; termination_reason?: string;
  candidates?: Candidate[]; completed_candidates?: Candidate[]; completed_generation_candidates?: number;
  error?: { stage: string; detail: string; category?:string }; generation?: Job[];
}
export type Version = Candidate & { version_id: string; signal_id: string; turn_id?: string; recipe?: Recipe;
  selection?: {job_id:string;candidate_id:string;attachment?:string|null} }
export type Recipe = { version: string; inputs: Record<string, string>; steps: {id: string; type: string; inputs: string[]; parameters: Record<string, unknown>}[] }
export type Job = {
  job_id: string; task: 'audio' | 'text'; status: Status; stage?: string; elapsed_s?: number; backend?: string; precision?: string;
  candidate_count?: number; target_candidates?: number; target_met?: boolean; completed_attempts?: number; failed_attempts?: number;
  valid_candidates?: Candidate[]; can_cancel?: boolean; cancellation_requested?: boolean; failure?: { stage: string; reason: string };
  prompt_provenance?: PromptProvenance; request?: TextRequest | AudioRequest; model_instance?: { preload_s: number }; fallbacks?: unknown[];
  events?: { stage: string; elapsed_s: number }[];
}
export type Session = {
  name?: string; session_id: string; turns: Turn[]; versions: Version[]; lineage: string[]; cursor: number; pending?: Turn;
  selected_version?: Version; active_signal?: string; featured_turn?: string; available_signals?: string[];
  jobs?: { job_id: string; task: 'audio' | 'text'; request: TextRequest | AudioRequest }[];
  active_job?: { job_id: string; task: 'audio' | 'text' } | null;
  signals: Record<string, { canonical_sha256: string; source: string; duration_s?:number }>;
}
export type SessionList = { name: string; session_id: string; updated: number; versions: number; unavailable?:boolean }
export type Asset = {
  asset_id: string; name: string; duration_s: number; dominant_hz?: number; source: string; category: string;
  description?: string; license?: string; tags?: string[]; favorite?: boolean; ai_generated?: boolean; preview?: Preview;
  canonical_sha256?:string; peak_relative?:number; rms_relative?:number;
}
export type Demo = { id: string; name: string; available: boolean }
export type Settings = {
  provider: 'rule' | 'fixture' | 'openai'; model: string; backend: 'auto' | 'cpu' | 'cuda'; fallback: boolean; cache: boolean;
  model_profile: 'fast' | 'balanced' | 'advanced' | 'deep' | 'custom';
  reasoning_effort: 'none' | 'low' | 'medium' | 'high'; planner_fallback: boolean;
  feedback_language?: 'follow' | Settings['language']; count: number; duration: number; preload: 'off' | 'text' | 'audio'; language: 'en' | 'zh' | 'bilingual'; theme: 'graphite' | 'deep'
  performance_mode: 'economy' | 'balanced' | 'performance'; model_idle_seconds: number | null;
  keep_cuda: boolean; keep_audio: boolean; keep_reward: boolean; preload_reward: boolean;
}
export type Provider = {
  mode: string; key_configured: boolean; sdk_installed: boolean; model: string; endpoint: string; configured: boolean;
  api: string; reasoning_effort?: string | null; profiles: Record<string, { model: string; effort: string }>;
  connection_test?: ProviderProbe
}
export type ProviderProbe = {
  status: string; detail?: string; elapsed_s?: number; requests: number;
  usage?: { total_tokens: number };
  steps?: {name: string; status: string; detail?: string; elapsed_s: number; reasoning_effort?: string | null;
    returned_reasoning_effort?: string | null}[]
}
export type Worker = { state: string; starts: number; idle_s?: number; ready?: { preload_s: number; pid: number; model_loads:number; load_s?:number } }
export type System = {
  startup_s: number; workspace: string; provider: Provider; device: { connected: boolean; label: string };
  models: { gpus: { name: string; memory_mib: number }[]; cpu_threads: number; workers: Record<string, Worker>;
    warmup?: {status: string; task: string; backend: string; detail?: string; elapsed_s?: number} }
}
export type GenAction = 'generate' | 'again' | 'variants'
export type PromptProvenance = {original_prompt:string; model_prompt:string; converted:boolean; edited:boolean;
  provider:string; model:string|null; adapter_version:string; conversion_elapsed_s:number; provider_calls:number}
export type PreparedPrompt = PromptProvenance & {preparation_id:string}
export type TextRequest = { text: string; original_prompt?:string; preparation_id?:string; reuse_job?:string; duration?: number; mode: 'fast' | 'standard'; backend?: Settings['backend']; target: number; seed?: number; action: GenAction }
export type AudioRequest = { attachment: string; mode: 'fast' | 'standard'; generators: string[]; target: number; seed?: number; action: GenAction }
export type Attachment = { attachment: string; preview: Preview; name?: string }
export type SignalRef = { titleKey?:import('./i18n/en').Key; titleIndex?:number; audioUrl?:string; url: string; title: string; source?: string; candidate?: Candidate; token?: string; version?: Version; duration?: number }

let token = ''
window.addEventListener('pagehide',()=>{
  if(token)void fetch('/api/device/stop',{method:'POST',headers:{'X-Studio-Token':token},keepalive:true}).catch(()=>{})
})
export async function connect() {
  const response = await api<{ token: string; settings: Settings; provider: Provider }>('/api/bootstrap')
  token = response.token
  return response
}

export async function api<T>(url: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
  const headers: Record<string, string> = {}
  const file = body instanceof Blob
  if (body !== undefined) headers['Content-Type'] = file ? 'audio/wav' : 'application/json'
  if (method !== 'GET') headers['X-Studio-Token'] = token
  const response = await fetch(url, { method, headers, body: body === undefined ? undefined : file ? body : JSON.stringify(body), signal })
  const data = await response.json()
  if (!response.ok) {
    const detail = data.detail
    throw new Error(Array.isArray(detail) ? detail.map((row: { loc: string[]; msg: string }) =>
      `${row.loc.slice(1).join('.')}: ${row.msg}`).join(' · ') : detail || `HTTP ${response.status}`)
  }
  return data as T
}

export const encoded = encodeURIComponent
export const number = (n: unknown, digits = 2) => typeof n === 'number' && Number.isFinite(n) ? n.toFixed(digits) : '—'
export const nice = (s?: string) => (s ?? '').replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())
export const assetSource = (asset: Asset) => asset.ai_generated ? 'AI Generated' :
  ({ 'built-in': 'Built-in', 'my-library': 'My Library', 'hapticcap-audit': 'HapticCap Local' })[asset.source] ?? asset.source

export async function downloadDeviceRender(body: unknown) {
  const response = await fetch('/api/device/export', {method:'POST',
    headers:{'Content-Type':'application/json','X-Studio-Token':token}, body:JSON.stringify(body)})
  if (!response.ok) {
    const data = await response.json()
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Device export could not be prepared.')
  }
  const url = URL.createObjectURL(await response.blob())
  const link = document.createElement('a')
  link.href = url
  link.download = 'hapticgpt-device-render.zip'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 5000)
}
