import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, Loader2, Sparkles } from 'lucide-react'
import { useStore } from '../../store'
import MessageBubble from './MessageBubble'
import ChatInput from './ChatInput'
import './ChatArea.css'

const QUICK_PROMPTS = [
  '我好朋友阿杰在深圳腾讯做前端，我在南京读计算机研究生，帮我记住',
  '帮我建一个高优先级待办：整理 MemGraph v3 GraphRAG 架构图和简历',
  '我的手机号是 13800138000（触发 LangGraph HITL 脱敏编辑审批）',
]

export default function ChatArea() {
  const messages = useStore((s) => s.messages)
  const isLoading = useStore((s) => s.isLoading)
  const statusText = useStore((s) => s.statusText)
  const dagSteps = useStore((s) => s.dagSteps)
  const evolutionNotice = useStore((s) => s.evolutionNotice)
  const dismissEvolutionNotice = useStore((s) => s.dismissEvolutionNotice)
  const error = useStore((s) => s.error)
  const lastFailedMessage = useStore((s) => s.lastFailedMessage)
  const retryLastMessage = useStore((s) => s.retryLastMessage)
  const sendMessage = useStore((s) => s.sendMessage)
  const pendingReviews = useStore((s) => s.pendingReviews)
  const resolveReview = useStore((s) => s.resolveReview)
  const conversations = useStore((s) => s.conversations)
  const currentConvId = useStore((s) => s.currentConvId)
  const bottomRef = useRef<HTMLDivElement>(null)
  const [busyReviewId, setBusyReviewId] = useState<string | null>(null)
  const [editedMap, setEditedMap] = useState<Record<string, string>>({})

  const currentConv = conversations.find((c) => c.id === currentConvId)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, statusText, dagSteps.length, pendingReviews.length])

  const triggerQuickPrompt = async (prompt: string) => {
    if (isLoading) return
    const gen = sendMessage(prompt)
    while (!(await gen.next()).done) {
      /* consume stream */
    }
  }

  const handleReviewDecision = async (reviewId: string, decision: 'approve' | 'reject') => {
    setBusyReviewId(reviewId)
    try {
      const edited = decision === 'approve' ? editedMap[reviewId] : undefined
      await resolveReview(reviewId, decision, edited)
    } finally {
      setBusyReviewId(null)
    }
  }

  return (
    <div className="chat-area">
      <header className="chat-header">
        <h2 className="chat-header-title">{currentConv?.title || 'MemGraph'}</h2>
        {currentConv && (
          <span className="chat-header-subtitle">{currentConv.message_count} 条消息</span>
        )}
      </header>

      <div className="chat-messages">
        {messages.length === 0 && !isLoading && (
          <div className="chat-welcome">
            <div className="chat-welcome-icon">
              <svg width="52" height="52" viewBox="0 0 24 24" fill="none">
                <rect width="24" height="24" rx="6" fill="var(--color-accent-subtle)" />
                <circle cx="7" cy="8" r="2.2" fill="var(--color-accent)" />
                <circle cx="17" cy="8" r="2.2" fill="var(--color-accent)" />
                <circle cx="12" cy="16.5" r="2.4" fill="#0EA5E9" />
                <path
                  d="M9 8h6M8 9.8l3.2 5M16 9.8l-3.2 5"
                  stroke="var(--color-accent)"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
              </svg>
            </div>
            <h2 className="chat-welcome-title">MemGraph v3 · GraphRAG 多 Agent 助手</h2>
            <p className="chat-welcome-text">
              LangGraph 真并行编排 · 3-Way GraphRAG（BM25 + Qdrant + 2-Hop 图谱）· 多步 ReAct + MCP · PostgresSaver HITL 审批。
            </p>
            <div className="chat-quick-prompts">
              {QUICK_PROMPTS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="chat-quick-chip"
                  onClick={() => triggerQuickPrompt(q)}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((msg, idx) => (
          <MessageBubble key={msg.id || `${msg.role}_${idx}`} message={msg} />
        ))}

        {isLoading && (
          <div style={{ padding: '0 32px', margin: '10px 0', display: 'flex', flexDirection: 'column', gap: 8 }}>
            {dagSteps.length > 0 && (
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: 8,
                  padding: '8px 12px',
                  borderRadius: 12,
                  background: 'var(--color-surface)',
                  border: '1px solid var(--color-border)',
                  fontSize: 12,
                }}
              >
                {dagSteps.map((step) => (
                  <div
                    key={step.node}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 5,
                      padding: '3px 9px',
                      borderRadius: 999,
                      background:
                        step.status === 'done'
                          ? 'rgba(5, 150, 105, 0.12)'
                          : 'var(--color-accent-subtle)',
                      color: step.status === 'done' ? 'var(--color-success)' : 'var(--color-accent)',
                      fontWeight: 600,
                    }}
                  >
                    {step.status === 'done' ? (
                      <CheckCircle2 size={13} />
                    ) : (
                      <Loader2 size={13} className="spin" />
                    )}
                    <span>{step.label}</span>
                    {step.duration_ms !== undefined && (
                      <span style={{ opacity: 0.8 }}>{Math.round(step.duration_ms)}ms</span>
                    )}
                    {step.summary && (
                      <span style={{ fontWeight: 400, opacity: 0.85 }}>· {step.summary}</span>
                    )}
                  </div>
                ))}
              </div>
            )}
            <div className="chat-thinking" style={{ padding: 0, margin: 0 }}>
              <div className="chat-thinking-avatar">MG</div>
              <div className="chat-thinking-bubble">
                <span className="chat-thinking-dots">
                  <span />
                  <span />
                  <span />
                </span>
                {statusText && <span className="chat-thinking-text">{statusText}</span>}
              </div>
            </div>
          </div>
        )}

        {evolutionNotice && !isLoading && (
          <div
            style={{
              margin: '8px 32px',
              padding: '8px 14px',
              borderRadius: 10,
              background: 'var(--color-accent-subtle)',
              border: '1px solid var(--color-border)',
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              fontSize: 12.5,
              color: 'var(--color-accent)',
            }}
          >
            <Sparkles size={14} />
            <span style={{ flex: 1 }}>{evolutionNotice}</span>
            <button type="button" onClick={dismissEvolutionNotice} style={{ opacity: 0.7 }}>
              ✕
            </button>
          </div>
        )}

        {pendingReviews.length > 0 && (
          <div className="hitl-review-stack">
            {pendingReviews.map((rev) => {
              const draft = editedMap[rev.id] ?? rev.candidate_content
              return (
                <div key={rev.id} className="hitl-review-card">
                  <div className="hitl-review-header">
                    <span className="hitl-review-badge">敏感记忆确认 · LangGraph HITL Checkpoint</span>
                    <span className="hitl-review-type">{rev.sensitivity_type}</span>
                  </div>
                  <div className="hitl-review-reason">触发原因：{rev.reason}（可在批准前直接脱敏编辑）</div>
                  <input
                    type="text"
                    value={draft}
                    onChange={(e) =>
                      setEditedMap((m) => ({ ...m, [rev.id]: e.target.value }))
                    }
                    style={{
                      width: '100%',
                      padding: '7px 10px',
                      borderRadius: 8,
                      border: '1px solid #F59E0B',
                      background: 'var(--color-surface)',
                      color: 'var(--color-text)',
                      fontSize: 13,
                      marginBottom: 10,
                    }}
                  />
                  <div className="hitl-review-actions">
                    <button
                      type="button"
                      className="hitl-btn hitl-btn--approve"
                      disabled={busyReviewId === rev.id || !draft.trim()}
                      onClick={() => handleReviewDecision(rev.id, 'approve')}
                    >
                      批准写入长期记忆
                    </button>
                    <button
                      type="button"
                      className="hitl-btn hitl-btn--reject"
                      disabled={busyReviewId === rev.id}
                      onClick={() => handleReviewDecision(rev.id, 'reject')}
                    >
                      拒绝并丢弃
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}

        {error && !isLoading && (
          <div className="chat-error-banner">
            <span>{error}</span>
            {lastFailedMessage && (
              <button
                className="chat-retry-btn"
                onClick={() => {
                  const gen = retryLastMessage()
                  gen.next()
                }}
              >
                重试
              </button>
            )}
            <button
              className="chat-dismiss-btn"
              onClick={() => useStore.setState({ error: null })}
            >
              ✕
            </button>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      <ChatInput />
    </div>
  )
}
