import { describe, it, expect, beforeEach, vi } from 'vitest'
import { useStore } from '../store'
import type { SSEEvent } from '../types'

vi.mock('../services/api', () => ({
  api: {
    getHealth: vi
      .fn()
      .mockResolvedValue({ status: 'ok', auth_required: false, admin_key_configured: false }),
    getConversations: vi.fn().mockResolvedValue({ conversations: [], current_id: '' }),
    getConversation: vi
      .fn()
      .mockResolvedValue({ title: '测试对话', messages: [], created: '01/01 00:00' }),
    createConversation: vi
      .fn()
      .mockResolvedValue({ id: 'conv-new', title: '新对话', created: '01/01 00:00' }),
    renameConversation: vi.fn().mockResolvedValue({ ok: true }),
    deleteConversation: vi.fn().mockResolvedValue({ ok: true, current_id: '' }),
    getUsers: vi.fn().mockResolvedValue([
      { id: 'user1', memory_count: 5, consolidated_count: 2, avg_importance: 0.6 },
    ]),
    createUser: vi.fn().mockResolvedValue({ ok: true }),
    getMemoryStats: vi
      .fn()
      .mockResolvedValue({ total: 5, avg_importance: 0.6, consolidated_count: 2 }),
    getPendingReviews: vi.fn().mockResolvedValue({ reviews: [] }),
    decideMemoryReview: vi
      .fn()
      .mockResolvedValue({ ok: true, status: 'approved', stored_memory_id: 'mem_1' }),
    clearMemories: vi.fn().mockResolvedValue({ ok: true }),
    getModelConfig: vi
      .fn()
      .mockResolvedValue({ model: 'deepseek-v4-flash', base_url: '', multimodal: false }),
    updateModelConfig: vi
      .fn()
      .mockResolvedValue({ ok: true, model: 'gpt-4o', base_url: 'https://api.openai.com/v1', multimodal: true }),
    getPromptConfig: vi
      .fn()
      .mockResolvedValue({ prompt: '默认', default_prompt: '默认', is_custom: false }),
    updatePromptConfig: vi.fn().mockResolvedValue({ ok: true, prompt: '自定义', is_custom: true }),
    getLogs: vi.fn().mockResolvedValue({ logs: [] }),
    getUserGraph: vi.fn().mockResolvedValue({ nodes: [], edges: [], stats: { node_count: 0, edge_count: 0 } }),
    getMCPTools: vi.fn().mockResolvedValue({ builtin_tools: [], external_servers: [] }),
    getLatestEvalReport: vi.fn().mockResolvedValue({ available: false, report: null }),
    sendMessage: vi.fn(),
  },
  getStoredAccessKey: vi.fn().mockReturnValue(''),
  setStoredAccessKey: vi.fn(),
  getStoredAdminKey: vi.fn().mockReturnValue(''),
  setStoredAdminKey: vi.fn(),
}))

describe('对话管理交互', () => {
  beforeEach(() => {
    useStore.setState({
      userId: 'user1',
      conversations: [],
      currentConvId: null,
      messages: [],
      users: [],
      memoryStats: null,
      pendingReviews: [],
      modelConfig: null,
      promptConfig: null,
      isLoading: false,
      searchQuery: '',
      statusText: '',
      authRequired: false,
      isAuthenticated: true,
      error: null,
      lastFailedMessage: null,
    })
    vi.clearAllMocks()
  })

  it('应能创建新对话', async () => {
    const convId = await useStore.getState().createConversation()
    expect(convId).toBe('conv-new')
  })

  it('应能切换对话', async () => {
    useStore.setState({
      conversations: [
        { id: 'conv-1', title: '对话1', created: '01/01', message_count: 0, is_active: true },
      ],
    })
    await useStore.getState().switchConversation('conv-1')
    expect(useStore.getState().currentConvId).toBe('conv-1')
  })

  it('应能重命名对话', async () => {
    useStore.setState({
      conversations: [
        { id: 'conv-1', title: '旧标题', created: '01/01', message_count: 0, is_active: true },
      ],
    })
    await useStore.getState().renameConversation('conv-1', '新标题')
    const { api } = await import('../services/api')
    expect(api.renameConversation).toHaveBeenCalledWith('user1', 'conv-1', '新标题')
  })

  it('应能删除对话', async () => {
    useStore.setState({
      conversations: [
        { id: 'conv-1', title: '对话1', created: '01/01', message_count: 0, is_active: true },
      ],
      currentConvId: 'conv-1',
    })
    await useStore.getState().deleteConversation('conv-1')
    const { api } = await import('../services/api')
    expect(api.deleteConversation).toHaveBeenCalledWith('user1', 'conv-1')
  })
})

describe('消息、工具调用与 HITL 交互', () => {
  beforeEach(() => {
    useStore.setState({
      userId: 'user1',
      conversations: [],
      currentConvId: 'conv-1',
      messages: [],
      pendingReviews: [],
      isLoading: false,
      statusText: '',
      error: null,
      lastFailedMessage: null,
    })
    vi.clearAllMocks()
  })

  it('sendMessage 应处理 token、tool_call、trace 与 memory_review SSE 事件', async () => {
    const { api } = await import('../services/api')
    const mockStream = (async function* (): AsyncGenerator<SSEEvent> {
      yield { type: 'status', text: '正在执行多 Agent 工作流...' }
      yield { type: 'tool_call', name: 'create_todo', args: { content: '写简历' } }
      yield {
        type: 'tool_result',
        name: 'create_todo',
        args: { content: '写简历' },
        result: '{"ok":true}',
        status: 'ok',
        duration_ms: 12,
      }
      yield { type: 'token', text: '已创建' }
      yield { type: 'token', text: '待办' }
      yield { type: 'reply', text: '已创建待办' }
      yield {
        type: 'trace',
        trace: {
          trace_id: 'tr_123',
          user_id: 'user1',
          model: 'deepseek-v4-flash',
          intent: 'tool_task',
          total_ms: 820,
          ttft_ms: 210,
          intent_ms: 120,
          retrieval_ms: 45,
          tool_ms: 15,
          generation_ms: 600,
          retrieved_count: 3,
          tool_calls: [],
          prompt_tokens: 150,
          completion_tokens: 40,
          total_tokens: 190,
          status: 'ok',
          error: '',
          created_at: 1700000000,
        },
      }
      yield {
        type: 'memory_review',
        reviews: [
          {
            id: 'rev_1',
            user_id: 'user1',
            thread_id: 'rev_1',
            candidate_content: '手机号 13800138000',
            reason: '包含手机号',
            sensitivity_type: 'phone',
            category: 'fact',
            emotion: 'neutral',
            emotion_intensity: 0.3,
            importance: 0.8,
            status: 'pending',
            created_at: 1700000000,
          },
        ],
      }
      yield { type: 'done', conversation_id: 'conv-1' }
    })()
    vi.mocked(api.sendMessage).mockReturnValueOnce(mockStream)

    const gen = useStore.getState().sendMessage('帮我记待办')
    while (!(await gen.next()).done) {
      /* consume */
    }

    const msgs = useStore.getState().messages
    expect(msgs).toHaveLength(2)
    expect(msgs[1].content).toBe('已创建待办')
    expect(msgs[1].toolCalls).toHaveLength(1)
    expect(msgs[1].trace?.trace_id).toBe('tr_123')
    expect(useStore.getState().pendingReviews).toHaveLength(1)

    await useStore.getState().resolveReview('rev_1', 'approve')
    expect(useStore.getState().pendingReviews).toHaveLength(0)
  })

  it('sendMessage 应处理错误事件', async () => {
    const { api } = await import('../services/api')
    const mockStream = (async function* (): AsyncGenerator<SSEEvent> {
      yield { type: 'error', text: '连接超时' }
    })()
    vi.mocked(api.sendMessage).mockReturnValueOnce(mockStream)

    const gen = useStore.getState().sendMessage('测试')
    while (!(await gen.next()).done) {
      /* consume */
    }

    const msgs = useStore.getState().messages
    const errMsg = msgs.find((m) => m.role === 'assistant' && m.content.includes('异常'))
    expect(errMsg).toBeTruthy()
  })
})

describe('用户与记忆管理交互', () => {
  beforeEach(() => {
    useStore.setState({
      userId: 'user1',
      users: [],
      conversations: [],
      messages: [],
      memoryStats: null,
      error: null,
    })
    vi.clearAllMocks()
  })

  it('应能加载用户列表并切换用户', async () => {
    await useStore.getState().loadUsers()
    expect(useStore.getState().users).toHaveLength(1)
    await useStore.getState().switchUser('user2')
    expect(useStore.getState().userId).toBe('user2')
  })

  it('应能加载记忆统计并在失败时设置错误', async () => {
    await useStore.getState().loadMemoryStats()
    expect(useStore.getState().memoryStats?.total).toBe(5)

    const { api } = await import('../services/api')
    vi.mocked(api.getMemoryStats).mockRejectedValueOnce(new Error('网络错误'))
    await useStore.getState().loadMemoryStats()
    expect(useStore.getState().error).toBeTruthy()
  })

  it('应处理 v3 DAG 节点事件、记忆演化通知、主题切换与停止生成', async () => {
    const { api } = await import('../services/api')
    const mockStream = (async function* (): AsyncGenerator<SSEEvent> {
      yield { type: 'node_start', node: 'rag_retrieval', label: '3-Way GraphRAG 检索' }
      yield {
        type: 'node_end',
        node: 'rag_retrieval',
        label: '3-Way GraphRAG 检索',
        duration_ms: 42,
        summary: '2 条记忆 · 3 条图谱关系',
      }
      yield { type: 'token', text: '已更新你的城市信息' }
      yield {
        type: 'memory_evolution',
        evolutions: [{ action: 'SUPERSEDE', memory_id: 'm2', superseded_id: 'm1', content: '杭州' }],
        triples_added: 2,
      }
      yield { type: 'done', conversation_id: 'conv-1' }
    })()
    vi.mocked(api.sendMessage).mockReturnValueOnce(mockStream)

    const initialTheme = useStore.getState().theme
    useStore.getState().toggleTheme()
    expect(useStore.getState().theme).not.toBe(initialTheme)
    useStore.getState().toggleTheme()

    const gen = useStore.getState().sendMessage('我搬到杭州工作了')
    while (!(await gen.next()).done) {
      /* consume */
    }

    expect(useStore.getState().evolutionNotice).toContain('记忆冲突演化 1 条')
    expect(useStore.getState().evolutionNotice).toContain('知识图谱新增 2 条关系')

    useStore.getState().stopGeneration()
    expect(useStore.getState().isLoading).toBe(false)
  })
})
