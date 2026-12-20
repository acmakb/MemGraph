export interface ToolCallRecord {
  name: string
  args: Record<string, unknown>
  result?: string
  status?: 'running' | 'ok' | 'error'
  duration_ms?: number
}

export interface AgentTrace {
  trace_id: string
  user_id: string
  conversation_id?: string | null
  model: string
  intent: string
  total_ms: number
  ttft_ms: number
  intent_ms: number
  retrieval_ms: number
  tool_ms: number
  generation_ms: number
  retrieved_count: number
  tool_calls: ToolCallRecord[]
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  status: string
  error: string
  created_at: number
}

export interface Message {
  id?: string
  role: 'user' | 'assistant'
  content: string
  image?: string
  trace_id?: string
  trace?: AgentTrace
  toolCalls?: ToolCallRecord[]
}

export interface Conversation {
  id: string
  title: string
  created: string
  message_count: number
  is_active: boolean
  messages?: Message[]
}

export interface UserInfo {
  id: string
  memory_count: number
  consolidated_count: number
  avg_importance: number
  pending_reviews?: number
}

export interface MemoryStats {
  total: number
  emotion_distribution?: Record<string, number>
  category_distribution?: Record<string, number>
  layer_distribution?: { core: number; important: number; regular: number }
  avg_importance: number
  consolidated_count: number
  pending_reviews?: number
}

export interface ModelConfig {
  model: string
  base_url: string
  provider?: string
  use_thinking?: boolean
  multimodal: boolean
  configured_providers?: Record<string, boolean>
}

export interface ModelPreset {
  model: string
  base_url: string
  provider: string
  support_url: string
  support_text: string
  use_thinking: boolean
}

export interface LogEntry {
  timestamp: number
  level: string
  message: string
}

export interface PendingReview {
  id: string
  user_id: string
  thread_id: string
  candidate_content: string
  reason: string
  sensitivity_type: string
  category: string
  emotion: string
  emotion_intensity: number
  importance: number
  status: string
  created_at: number
}

export interface TodoItem {
  id: string
  user_id: string
  content: string
  priority: 'low' | 'medium' | 'high' | string
  status: 'open' | 'done' | string
  done: boolean
  due_date?: string | null
  created_at: number
  updated_at: number
}

export interface SSEEvent {
  type:
    | 'status'
    | 'tool_call'
    | 'tool_result'
    | 'token'
    | 'reply'
    | 'trace'
    | 'memory_review'
    | 'done'
    | 'error'
  text?: string
  conversation_id?: string
  trace_id?: string
  trace?: AgentTrace
  reviews?: PendingReview[]
  name?: string
  args?: Record<string, unknown>
  result?: string
  status?: 'ok' | 'error'
  duration_ms?: number
}

export interface PromptConfig {
  prompt: string
  default_prompt: string
  is_custom: boolean
}

export interface MemoryDetail {
  id: string
  content: string
  emotion: string
  emotion_emoji: string
  emotion_intensity: number
  category: string
  importance: number
  access_count: number
  created_at: number
  last_accessed: number
  is_consolidated: boolean
  layer?: number
  tags: string[]
  temporal_data: Record<string, unknown>
  scores?: Record<string, number | string>
}

export interface WorkingMemory {
  summary: string
  open_topics: string[]
  current_emotion: string
  updated_at: number
}

export interface MemoryDetailResponse {
  layers: {
    core: MemoryDetail[]
    important: MemoryDetail[]
    regular: MemoryDetail[]
  }
  working_memory: WorkingMemory
  pending_reviews?: PendingReview[]
}

export interface UserProfileData {
  identity: Record<string, unknown>
  preferences: Record<string, unknown>
  relationships: Record<string, unknown>
  emotional_profile: Record<string, unknown>
}

export interface UserProfileResponse {
  user_id: string
  profile: UserProfileData
  prompt_context: string
  version: number
}

export interface MetricsSnapshot {
  uptime_seconds: number
  endpoints: Array<{
    path: string
    requests_total: number
    requests_errors: number
    error_rate: number
    avg_duration_ms: number
  }>
  llm: {
    calls_total: number
    errors_total: number
    avg_duration_ms: number
    avg_ttft_ms: number
    prompt_tokens: number
    completion_tokens: number
    total_tokens: number
  }
  langsmith: {
    enabled: boolean
    project: string
  }
  redis_cache?: {
    enabled: boolean
    hits: number
    misses: number
    hit_rate: number
  }
}

export interface HealthResponse {
  status: string
  service?: string
  version?: string
  auth_required: boolean
  admin_key_configured: boolean
  dependencies?: {
    llm: string
    model: string
    provider: string
  }
  storage?: {
    database?: { driver: string; healthy: boolean; external_configured: boolean }
    vector?: { enabled: boolean; collection: string }
    embedding?: { enabled: boolean; model: string }
    redis_cache?: { enabled: boolean; hit_rate?: number }
    redis_rate_limit?: { enabled: boolean }
  }
  observability?: {
    langsmith?: { enabled: boolean; project: string }
  }
}
