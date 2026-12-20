import { useEffect, useRef, useState } from 'react'
import { useStore } from '../store'
import MessageBubble from './MessageBubble'
import ChatInput from './ChatInput'
import './ChatArea.css'

const QUICK_PROMPTS = [
  '我在南京读计算机研究生，目标岗位是 AI 应用开发，请帮我记住',
  '帮我建一个待办：周五前整理 MemGraph 项目简历和架构图',
  '我的手机号是 13800138000，平时联系用这个（触发敏感记忆审核）',
]

export default function ChatArea() {
  const messages = useStore((s) => s.messages)
  const isLoading = useStore((s) => s.isLoading)
  const statusText = useStore((s) => s.statusText)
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

  const currentConv = conversations.find((c) => c.id === currentConvId)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, statusText, pendingReviews.length])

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
      await resolveReview(reviewId, decision)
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
            <h2 className="chat-welcome-title">MemGraph 多 Agent 长期记忆助手</h2>
            <p className="chat-welcome-text">
              基于 LangGraph 并行编排、BM25 + Qdrant RRF 混合检索、Tool/MCP 调用与敏感记忆人工审批。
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
          <div className="chat-thinking">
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
        )}

        {pendingReviews.length > 0 && (
          <div className="hitl-review-stack">
            {pendingReviews.map((rev) => (
              <div key={rev.id} className="hitl-review-card">
                <div className="hitl-review-header">
                  <span className="hitl-review-badge">敏感记忆确认 · LangGraph HITL</span>
                  <span className="hitl-review-type">{rev.sensitivity_type}</span>
                </div>
                <div className="hitl-review-content">{rev.candidate_content}</div>
                <div className="hitl-review-reason">触发原因：{rev.reason}</div>
                <div className="hitl-review-actions">
                  <button
                    type="button"
                    className="hitl-btn hitl-btn--approve"
                    disabled={busyReviewId === rev.id}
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
            ))}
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
