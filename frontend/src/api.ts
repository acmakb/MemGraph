import type {
  AgentTrace,
  Conversation,
  HealthResponse,
  LogEntry,
  MemoryDetail,
  MemoryDetailResponse,
  MemoryStats,
  Message,
  MetricsSnapshot,
  ModelConfig,
  ModelPreset,
  PendingReview,
  PromptConfig,
  SSEEvent,
  TodoItem,
  UserInfo,
  UserProfileResponse,
} from './types'

const BASE = '/api'

const ACCESS_KEY_STORAGE = 'memgraph_access_key'
const ADMIN_KEY_STORAGE = 'memgraph_admin_key'

export function getStoredAccessKey(): string {
  return localStorage.getItem(ACCESS_KEY_STORAGE) || ''
}

export function setStoredAccessKey(key: string) {
  if (key) {
    localStorage.setItem(ACCESS_KEY_STORAGE, key)
  } else {
    localStorage.removeItem(ACCESS_KEY_STORAGE)
  }
}

export function getStoredAdminKey(): string {
  return localStorage.getItem(ADMIN_KEY_STORAGE) || ''
}

export function setStoredAdminKey(key: string) {
  if (key) {
    localStorage.setItem(ADMIN_KEY_STORAGE, key)
  } else {
    localStorage.removeItem(ADMIN_KEY_STORAGE)
  }
}

function buildHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  const accessKey = getStoredAccessKey()
  if (accessKey) headers['X-Access-Key'] = accessKey
  const adminKey = getStoredAdminKey()
  if (adminKey) headers['X-Admin-Key'] = adminKey
  return { ...headers, ...extra }
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, {
    ...options,
    headers: buildHeaders(options?.headers as Record<string, string> | undefined),
  })
  if (!res.ok) {
    const err = await res.text()
    throw new Error(err || `HTTP ${res.status}`)
  }
  return res.json()
}

export const api = {
  getHealth(): Promise<HealthResponse> {
    return request('/health')
  },

  getConversations(userId: string): Promise<{ conversations: Conversation[]; current_id: string }> {
    return request(`/conversations/${encodeURIComponent(userId)}`)
  },

  getConversation(
    userId: string,
    convId: string
  ): Promise<{ title: string; messages: Message[]; created: string }> {
    return request(`/conversations/${encodeURIComponent(userId)}/${encodeURIComponent(convId)}`)
  },

  createConversation(userId: string): Promise<{ id: string; title: string; created: string }> {
    return request(`/conversations/${encodeURIComponent(userId)}`, { method: 'POST' })
  },

  renameConversation(userId: string, convId: string, title: string) {
    return request(`/conversations/${encodeURIComponent(userId)}/${encodeURIComponent(convId)}`, {
      method: 'PATCH',
      body: JSON.stringify({ title }),
    })
  },

  deleteConversation(userId: string, convId: string): Promise<{ ok: boolean; current_id: string }> {
    return request(`/conversations/${encodeURIComponent(userId)}/${encodeURIComponent(convId)}`, {
      method: 'DELETE',
    })
  },

  getUsers(): Promise<UserInfo[]> {
    return request('/users')
  },

  createUser(userId: string) {
    return request(`/users?user_id=${encodeURIComponent(userId)}`, { method: 'POST' })
  },

  getMemoryStats(userId: string): Promise<MemoryStats> {
    return request(`/memory/${encodeURIComponent(userId)}/stats`)
  },

  getMemoryDetail(userId: string): Promise<MemoryDetailResponse> {
    return request(`/memory/${encodeURIComponent(userId)}/detail`)
  },

  searchMemory(
    userId: string,
    query: string,
    mode = 'hybrid_rerank',
    limit = 6
  ): Promise<{ query: string; mode: string; latency_ms: number; results: MemoryDetail[] }> {
    return request(`/memory/${encodeURIComponent(userId)}/search`, {
      method: 'POST',
      body: JSON.stringify({ query, mode, limit }),
    })
  },

  updateMemoryLayer(userId: string, memoryId: string, newLayer: number) {
    return request(
      `/memory/${encodeURIComponent(userId)}/${encodeURIComponent(memoryId)}/layer?new_layer=${newLayer}`,
      { method: 'PATCH' }
    )
  },

  deleteSingleMemory(userId: string, memoryId: string) {
    return request(`/memory/${encodeURIComponent(userId)}/${encodeURIComponent(memoryId)}`, {
      method: 'DELETE',
    })
  },

  clearMemories(userId: string) {
    return request(`/memory/${encodeURIComponent(userId)}`, { method: 'DELETE' })
  },

  getPendingReviews(userId: string): Promise<{ reviews: PendingReview[] }> {
    return request(`/memory/${encodeURIComponent(userId)}/reviews`)
  },

  decideMemoryReview(
    reviewId: string,
    decision: 'approve' | 'reject',
    editedContent?: string
  ): Promise<{ ok: boolean; status: string; stored_memory_id: string | null }> {
    return request(`/memory/reviews/${encodeURIComponent(reviewId)}/decision`, {
      method: 'POST',
      body: JSON.stringify({ decision, edited_content: editedContent }),
    })
  },

  getUserProfile(userId: string): Promise<UserProfileResponse> {
    return request(`/profile/${encodeURIComponent(userId)}`)
  },

  updateUserProfile(userId: string, updates: Record<string, unknown>) {
    return request(`/profile/${encodeURIComponent(userId)}`, {
      method: 'PUT',
      body: JSON.stringify(updates),
    })
  },

  getTodos(userId: string): Promise<{ todos: TodoItem[] }> {
    return request(`/todos/${encodeURIComponent(userId)}`)
  },

  createTodo(userId: string, content: string, priority = 'medium'): Promise<TodoItem> {
    return request(`/todos/${encodeURIComponent(userId)}`, {
      method: 'POST',
      body: JSON.stringify({ content, priority }),
    })
  },

  toggleTodo(userId: string, todoId: string, done: boolean): Promise<TodoItem> {
    return request(`/todos/${encodeURIComponent(userId)}/${encodeURIComponent(todoId)}`, {
      method: 'PATCH',
      body: JSON.stringify({ done }),
    })
  },

  deleteTodo(userId: string, todoId: string) {
    return request(`/todos/${encodeURIComponent(userId)}/${encodeURIComponent(todoId)}`, {
      method: 'DELETE',
    })
  },

  getModelConfig(): Promise<ModelConfig> {
    return request('/config/model')
  },

  updateModelConfig(
    model: string,
    baseUrl: string,
    useThinking = false
  ): Promise<ModelConfig & { ok: boolean }> {
    return request('/config/model', {
      method: 'PUT',
      body: JSON.stringify({ model, base_url: baseUrl, use_thinking: useThinking }),
    })
  },

  getModelPresets(): Promise<Record<string, ModelPreset>> {
    return request('/config/model-presets')
  },

  getPromptConfig(): Promise<PromptConfig> {
    return request('/config/prompt')
  },

  updatePromptConfig(prompt: string): Promise<{ ok: boolean; prompt: string; is_custom: boolean }> {
    return request('/config/prompt', {
      method: 'PUT',
      body: JSON.stringify({ prompt }),
    })
  },

  getLogs(limit = 200): Promise<{ logs: LogEntry[] }> {
    return request(`/logs?limit=${limit}`)
  },

  getTraces(userId?: string, limit = 30): Promise<{ traces: AgentTrace[] }> {
    const q = new URLSearchParams({ limit: String(limit) })
    if (userId) q.set('user_id', userId)
    return request(`/traces?${q.toString()}`)
  },

  getMetrics(): Promise<MetricsSnapshot> {
    return request('/metrics')
  },

  async *sendMessage(
    userId: string,
    message: string,
    conversationId: string | null,
    history: Message[],
    imageData?: string
  ): AsyncGenerator<SSEEvent> {
    const controller = new AbortController()
    const timeoutId = setTimeout(() => controller.abort(), 90000)

    let res: Response
    try {
      res = await fetch(`${BASE}/chat/${encodeURIComponent(userId)}`, {
        method: 'POST',
        headers: buildHeaders(),
        body: JSON.stringify({
          message,
          conversation_id: conversationId,
          conversation_history: history.map((m) => ({
            role: m.role,
            content: m.content,
          })),
          image_data: imageData || null,
        }),
        signal: controller.signal,
      })
    } catch (e) {
      clearTimeout(timeoutId)
      const isTimeout = e instanceof DOMException && e.name === 'AbortError'
      throw new Error(isTimeout ? '连接超时，请检查网络或模型响应速度' : (e as Error).message)
    }
    clearTimeout(timeoutId)

    if (!res.ok) {
      throw new Error(await res.text())
    }

    const reader = res.body?.getReader()
    if (!reader) throw new Error('No response body')

    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || ''

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6).trim()
          if (!data || data === '[DONE]') continue
          try {
            yield JSON.parse(data) as SSEEvent
          } catch {
            /* skip malformed SSE chunk */
          }
        }
      }
    }

    if (buffer.trim()) {
      for (const line of buffer.split('\n')) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6).trim()
          if (!data || data === '[DONE]') continue
          try {
            yield JSON.parse(data) as SSEEvent
          } catch {
            /* skip malformed SSE chunk */
          }
        }
      }
    }
  },
}
