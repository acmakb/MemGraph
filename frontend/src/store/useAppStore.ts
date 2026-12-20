import { create } from 'zustand'
import type {
  Conversation,
  DAGNodeProgress,
  MemoryStats,
  Message,
  ModelConfig,
  PendingReview,
  PromptConfig,
  ToolCallRecord,
  UserInfo,
} from '../types'
import { api, getStoredAccessKey, setStoredAccessKey, setStoredAdminKey } from '../services/api'

let _msgIdCounter = 0
function nextMsgId(): string {
  return `msg_${Date.now()}_${++_msgIdCounter}`
}

let _activeAbortController: AbortController | null = null

const THEME_STORAGE = 'memgraph_theme'
function readInitialTheme(): 'light' | 'dark' {
  try {
    const saved = localStorage.getItem(THEME_STORAGE)
    if (saved === 'dark' || saved === 'light') {
      document.documentElement.dataset.theme = saved
      return saved
    }
  } catch {
    /* ignore in non-browser env */
  }
  return 'light'
}

interface AppState {
  userId: string
  theme: 'light' | 'dark'
  conversations: Conversation[]
  currentConvId: string | null
  messages: Message[]
  users: UserInfo[]
  memoryStats: MemoryStats | null
  pendingReviews: PendingReview[]
  dagSteps: DAGNodeProgress[]
  evolutionNotice: string | null
  modelConfig: ModelConfig | null
  promptConfig: PromptConfig | null
  isLoading: boolean
  searchQuery: string
  statusText: string
  authRequired: boolean
  isAuthenticated: boolean
  error: string | null
  lastFailedMessage: { content: string; imageData?: string } | null

  setUserId: (id: string) => void
  toggleTheme: () => void
  setSearchQuery: (q: string) => void
  setStatusText: (t: string) => void
  dismissEvolutionNotice: () => void

  loadConversations: () => Promise<void>
  loadConversation: (convId: string) => Promise<void>
  createConversation: () => Promise<string>
  renameConversation: (convId: string, title: string) => Promise<void>
  deleteConversation: (convId: string) => Promise<void>
  switchConversation: (convId: string) => Promise<void>

  addMessage: (msg: Message) => void
  setMessages: (msgs: Message[]) => void

  loadUsers: () => Promise<void>
  createUser: (userId: string) => Promise<void>
  switchUser: (userId: string) => Promise<void>

  loadMemoryStats: () => Promise<void>
  loadPendingReviews: () => Promise<void>
  resolveReview: (
    reviewId: string,
    decision: 'approve' | 'reject',
    editedContent?: string
  ) => Promise<void>
  clearMemories: () => Promise<void>

  loadModelConfig: () => Promise<void>
  updateModelConfig: (model: string, baseUrl: string, useThinking?: boolean) => Promise<void>

  loadPromptConfig: () => Promise<void>
  updatePromptConfig: (prompt: string) => Promise<void>
  checkAuth: () => Promise<void>
  setAuthKeys: (accessKey: string, adminKey: string) => void

  stopGeneration: () => void
  sendMessage: (content: string, imageData?: string) => AsyncGenerator<void>
  retryLastMessage: () => AsyncGenerator<void>
}

export const useStore = create<AppState>((set, get) => ({
  userId: 'default_user',
  theme: readInitialTheme(),
  conversations: [],
  currentConvId: null,
  messages: [],
  users: [],
  memoryStats: null,
  pendingReviews: [],
  dagSteps: [],
  evolutionNotice: null,
  modelConfig: null,
  promptConfig: null,
  isLoading: false,
  searchQuery: '',
  statusText: '',
  authRequired: false,
  isAuthenticated: true,
  error: null,
  lastFailedMessage: null,

  setUserId: (id) => set({ userId: id }),
  toggleTheme: () =>
    set((s) => {
      const next = s.theme === 'light' ? 'dark' : 'light'
      try {
        localStorage.setItem(THEME_STORAGE, next)
        document.documentElement.dataset.theme = next
      } catch {
        /* ignore */
      }
      return { theme: next }
    }),
  setSearchQuery: (q) => set({ searchQuery: q }),
  setStatusText: (t) => set({ statusText: t }),
  dismissEvolutionNotice: () => set({ evolutionNotice: null }),

  loadConversations: async () => {
    const { userId } = get()
    const data = await api.getConversations(userId)
    set({
      conversations: data.conversations,
      currentConvId: data.current_id,
    })
  },

  loadConversation: async (convId) => {
    const { userId } = get()
    const data = await api.getConversation(userId, convId)
    set({
      currentConvId: convId,
      messages: data.messages || [],
    })
  },

  createConversation: async () => {
    const { userId } = get()
    const data = await api.createConversation(userId)
    await get().loadConversations()
    await get().loadConversation(data.id)
    return data.id
  },

  renameConversation: async (convId, title) => {
    const { userId } = get()
    await api.renameConversation(userId, convId, title)
    await get().loadConversations()
  },

  deleteConversation: async (convId) => {
    const { userId, currentConvId } = get()
    const result = await api.deleteConversation(userId, convId)
    if (currentConvId === convId) {
      await get().loadConversation(result.current_id)
    }
    await get().loadConversations()
  },

  switchConversation: async (convId) => {
    await get().loadConversation(convId)
  },

  addMessage: (msg) => set((s) => ({ messages: [...s.messages, msg] })),
  setMessages: (msgs) => set({ messages: msgs }),

  loadUsers: async () => {
    const users = await api.getUsers()
    const { userId } = get()
    const exists = users.some((u) => u.id === userId)
    if (!exists && users.length > 0) {
      set({ userId: users[0].id })
    }
    set({ users })
  },

  createUser: async (newUserId) => {
    await api.createUser(newUserId)
    await get().loadUsers()
  },

  switchUser: async (newUserId) => {
    set({
      userId: newUserId,
      messages: [],
      conversations: [],
      currentConvId: null,
      pendingReviews: [],
      dagSteps: [],
      evolutionNotice: null,
    })
    await get().loadConversations()
    const { currentConvId } = get()
    if (currentConvId) {
      await get().loadConversation(currentConvId)
    }
    await Promise.all([get().loadMemoryStats(), get().loadPendingReviews()])
  },

  loadMemoryStats: async () => {
    const { userId } = get()
    try {
      const stats = await api.getMemoryStats(userId)
      set({ memoryStats: stats, error: null })
    } catch {
      set({ statusText: '记忆统计加载失败', error: '记忆统计加载失败' })
    }
  },

  loadPendingReviews: async () => {
    const { userId } = get()
    try {
      const data = await api.getPendingReviews(userId)
      set({ pendingReviews: data.reviews || [] })
    } catch {
      /* ignore */
    }
  },

  resolveReview: async (reviewId, decision, editedContent) => {
    await api.decideMemoryReview(reviewId, decision, editedContent)
    set((s) => ({
      pendingReviews: s.pendingReviews.filter((r) => r.id !== reviewId),
    }))
    await Promise.all([get().loadMemoryStats(), get().loadUsers()])
  },

  clearMemories: async () => {
    const { userId } = get()
    await api.clearMemories(userId)
    set({ pendingReviews: [], evolutionNotice: null })
    await Promise.all([get().loadMemoryStats(), get().loadUsers()])
  },

  loadModelConfig: async () => {
    try {
      const config = await api.getModelConfig()
      set({ modelConfig: config, error: null })
    } catch {
      set({ statusText: '模型配置加载失败', error: '模型配置加载失败' })
    }
  },

  updateModelConfig: async (model, baseUrl, useThinking = false) => {
    const updated = await api.updateModelConfig(model, baseUrl, useThinking)
    set({ modelConfig: updated })
  },

  loadPromptConfig: async () => {
    try {
      const config = await api.getPromptConfig()
      set({ promptConfig: config, error: null })
    } catch {
      set({ statusText: '提示词配置加载失败', error: '提示词配置加载失败' })
    }
  },

  updatePromptConfig: async (prompt) => {
    const result = await api.updatePromptConfig(prompt)
    set((s) => ({
      promptConfig: s.promptConfig
        ? { ...s.promptConfig, prompt: result.prompt, is_custom: result.is_custom }
        : { prompt: result.prompt, default_prompt: '', is_custom: result.is_custom },
    }))
  },

  checkAuth: async () => {
    try {
      const health = await api.getHealth()
      const required = health.auth_required
      if (!required) {
        set({ authRequired: false, isAuthenticated: true })
        return
      }
      const storedKey = getStoredAccessKey()
      if (!storedKey) {
        set({ authRequired: true, isAuthenticated: false })
        return
      }
      try {
        await api.getConversations(get().userId)
        set({ authRequired: true, isAuthenticated: true })
      } catch {
        set({ authRequired: true, isAuthenticated: false })
      }
    } catch {
      set({ authRequired: false, isAuthenticated: true })
    }
  },

  setAuthKeys: (accessKey, adminKey) => {
    setStoredAccessKey(accessKey)
    setStoredAdminKey(adminKey)
    set({ isAuthenticated: true })
  },

  stopGeneration: () => {
    if (_activeAbortController) {
      _activeAbortController.abort()
      _activeAbortController = null
    }
    set({ isLoading: false, statusText: '', dagSteps: [] })
  },

  sendMessage: async function* (content, imageData) {
    const { userId, currentConvId, messages } = get()
    _activeAbortController = new AbortController()
    set({
      isLoading: true,
      statusText: '正在启动 LangGraph v3 并行工作流...',
      dagSteps: [],
      evolutionNotice: null,
      error: null,
      lastFailedMessage: { content, imageData },
    })

    const userMsgId = nextMsgId()
    const userMsg: Message = { id: userMsgId, role: 'user', content, image: imageData || undefined }
    set((s) => ({ messages: [...s.messages, userMsg] }))

    const assistantMsgId = nextMsgId()
    let assistantMsg: Message = {
      id: assistantMsgId,
      role: 'assistant',
      content: '',
      toolCalls: [],
    }
    let assistantAdded = false
    let receivedReviewsInStream = false

    const upsertAssistant = (loading: boolean, status = '') => {
      if (!assistantAdded) {
        assistantAdded = true
        set((s) => ({
          messages: [...s.messages, assistantMsg],
          isLoading: loading,
          statusText: status,
        }))
      } else {
        set((s) => {
          const idx = s.messages.findIndex((m) => m.id === assistantMsgId)
          if (idx === -1) return { messages: [...s.messages, assistantMsg], isLoading: loading }
          const next = [...s.messages]
          next[idx] = assistantMsg
          return { messages: next, isLoading: loading, statusText: status }
        })
      }
    }

    try {
      const stream = api.sendMessage(
        userId,
        content,
        currentConvId,
        messages,
        imageData,
        _activeAbortController.signal
      )
      for await (const event of stream) {
        if (event.type === 'status') {
          set({ statusText: event.text || '' })
        } else if (event.type === 'node_start' && event.node) {
          set((s) => {
            const exists = s.dagSteps.some((d) => d.node === event.node)
            if (exists) {
              return {
                dagSteps: s.dagSteps.map((d) =>
                  d.node === event.node ? { ...d, status: 'running' as const } : d
                ),
              }
            }
            return {
              dagSteps: [
                ...s.dagSteps,
                { node: event.node!, label: event.label || event.node!, status: 'running' },
              ],
            }
          })
        } else if (event.type === 'node_end' && event.node) {
          set((s) => ({
            dagSteps: s.dagSteps.map((d) =>
              d.node === event.node
                ? {
                    ...d,
                    status: 'done' as const,
                    duration_ms: event.duration_ms,
                    summary: event.summary,
                  }
                : d
            ),
          }))
        } else if (event.type === 'tool_call') {
          const call: ToolCallRecord = {
            name: event.name || 'tool',
            args: event.args || {},
            status: 'running',
            step: event.step,
          }
          assistantMsg = {
            ...assistantMsg,
            toolCalls: [...(assistantMsg.toolCalls || []), call],
          }
          upsertAssistant(true, `ReAct 第 ${event.step || 1} 轮 · 调用 ${call.name}...`)
        } else if (event.type === 'tool_result') {
          const calls = [...(assistantMsg.toolCalls || [])]
          const matchIdx = calls.findIndex((c) => c.name === event.name && c.status === 'running')
          const completed: ToolCallRecord = {
            name: event.name || 'tool',
            args: event.args || {},
            result: event.result,
            status: event.status || 'ok',
            duration_ms: event.duration_ms,
            step: event.step,
          }
          if (matchIdx >= 0) calls[matchIdx] = completed
          else calls.push(completed)
          assistantMsg = { ...assistantMsg, toolCalls: calls }
          upsertAssistant(true, '工具返回结果，继续推理...')
        } else if (event.type === 'token') {
          assistantMsg = { ...assistantMsg, content: assistantMsg.content + (event.text || '') }
          upsertAssistant(true, '流式输出中...')
        } else if (event.type === 'reply') {
          const finalContent = event.text || assistantMsg.content
          assistantMsg = { ...assistantMsg, content: finalContent }
          upsertAssistant(false, '')
        } else if (event.type === 'trace' && event.trace) {
          assistantMsg = {
            ...assistantMsg,
            trace: event.trace,
            trace_id: event.trace.trace_id,
          }
          upsertAssistant(false, '')
        } else if (event.type === 'memory_review' && event.reviews) {
          receivedReviewsInStream = true
          set((s) => {
            const existingIds = new Set(s.pendingReviews.map((r) => r.id))
            const fresh = event.reviews!.filter((r) => !existingIds.has(r.id))
            return { pendingReviews: [...fresh, ...s.pendingReviews] }
          })
        } else if (event.type === 'memory_evolution') {
          const parts: string[] = []
          if (event.evolutions && event.evolutions.length > 0) {
            parts.push(`记忆冲突演化 ${event.evolutions.length} 条`)
          }
          if (event.triples_added && event.triples_added > 0) {
            parts.push(`知识图谱新增 ${event.triples_added} 条关系`)
          }
          if (parts.length > 0) {
            set({ evolutionNotice: parts.join(' · ') })
          }
        } else if (event.type === 'done') {
          if (event.conversation_id && !currentConvId) {
            set({ currentConvId: event.conversation_id })
          }
          set({ isLoading: false, statusText: '', dagSteps: [] })
          get().loadConversations()
          get().loadMemoryStats()
          if (!receivedReviewsInStream) {
            get().loadPendingReviews()
          }
          yield
        } else if (event.type === 'error') {
          set({ isLoading: false, statusText: '', dagSteps: [] })
          throw new Error(event.text || 'Unknown error')
        }
      }
    } catch (e) {
      const isAbort = e instanceof DOMException && e.name === 'AbortError'
      if (isAbort) {
        if (assistantAdded && !assistantMsg.content) {
          assistantMsg = { ...assistantMsg, content: '（已手动中止生成）' }
          upsertAssistant(false, '')
        } else {
          set({ isLoading: false, statusText: '', dagSteps: [] })
        }
      } else {
        const errMsg: Message = {
          id: assistantMsgId,
          role: 'assistant',
          content: `抱歉，处理请求时出现异常：${e instanceof Error ? e.message : '未知错误'}`,
        }
        assistantMsg = errMsg
        upsertAssistant(false, '')
        set({ error: e instanceof Error ? e.message : '未知错误', dagSteps: [] })
      }
    } finally {
      _activeAbortController = null
    }
  },

  retryLastMessage: async function* () {
    const { lastFailedMessage } = get()
    if (!lastFailedMessage) return
    yield* get().sendMessage(lastFailedMessage.content, lastFailedMessage.imageData)
  },
}))
