import { useState } from 'react'
import { useStore } from '../store'
import ConversationList from './ConversationList'
import UserSection from './UserSection'
import StatsCard from './StatsCard'
import ModelDialog from './ModelDialog'
import ConfirmDialog from './ConfirmDialog'
import ObservabilityModal from './ObservabilityModal'
import MemoryViewerModal from './MemoryViewerModal'
import PromptDialog from './PromptDialog'
import './Sidebar.css'

export default function Sidebar() {
  const modelConfig = useStore((s) => s.modelConfig)
  const pendingReviews = useStore((s) => s.pendingReviews)
  const createConversation = useStore((s) => s.createConversation)
  const clearMemories = useStore((s) => s.clearMemories)
  const [showModel, setShowModel] = useState(false)
  const [showClearConfirm, setShowClearConfirm] = useState(false)
  const [showObservability, setShowObservability] = useState(false)
  const [showPrompt, setShowPrompt] = useState(false)
  const [showMemory, setShowMemory] = useState(false)

  const handleNewChat = async () => {
    await createConversation()
  }

  const handleClearMemories = async () => {
    await clearMemories()
    setShowClearConfirm(false)
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="sidebar-brand-icon" aria-hidden="true">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
            <rect width="24" height="24" rx="6" fill="var(--color-accent)" />
            <circle cx="7" cy="8" r="2.2" fill="#fff" />
            <circle cx="17" cy="8" r="2.2" fill="#fff" />
            <circle cx="12" cy="16.5" r="2.4" fill="#A5F3FC" />
            <path d="M9 8h6M8 9.8l3.2 5M16 9.8l-3.2 5" stroke="#fff" strokeWidth="1.5" strokeLinecap="round" />
          </svg>
        </div>
        <div className="sidebar-brand-text">
          <div className="sidebar-brand-name">MemGraph</div>
          <div className="sidebar-brand-sub">LangGraph Multi-Agent</div>
        </div>
        {modelConfig && (
          <button
            className="sidebar-brand-model"
            onClick={() => setShowModel(true)}
            title="点击动态切换 LLM 模型"
          >
            <span className="sidebar-brand-model-dot" />
            <span className="sidebar-brand-model-label">{modelConfig.model}</span>
          </button>
        )}
      </div>

      <button className="sidebar-new-chat" onClick={handleNewChat}>
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
          <line x1="12" y1="5" x2="12" y2="19" />
          <line x1="5" y1="12" x2="19" y2="12" />
        </svg>
        开启新对话
      </button>

      <ConversationList />

      <div className="sidebar-divider" />

      <UserSection />

      <div className="sidebar-actions">
        <button className="sidebar-action-btn" onClick={() => setShowMemory(true)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <ellipse cx="12" cy="5" rx="9" ry="3" />
            <path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3" />
            <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" />
          </svg>
          记忆与待办
          {pendingReviews.length > 0 && (
            <span
              style={{
                marginLeft: 'auto',
                background: 'var(--color-warning)',
                color: '#fff',
                borderRadius: 10,
                padding: '0 6px',
                fontSize: 11,
                fontWeight: 700,
              }}
            >
              {pendingReviews.length}
            </span>
          )}
        </button>

        <button className="sidebar-action-btn" onClick={() => setShowObservability(true)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
          </svg>
          链路与指标
        </button>

        <button className="sidebar-action-btn" onClick={() => setShowPrompt(true)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 20h9" />
            <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" />
          </svg>
          系统提示词
        </button>

        <button
          className="sidebar-action-btn sidebar-action-btn--danger"
          onClick={() => setShowClearConfirm(true)}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="3 6 5 6 21 6" />
            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
          </svg>
          清除记忆
        </button>
      </div>

      <StatsCard />

      {showModel && <ModelDialog onClose={() => setShowModel(false)} />}
      {showObservability && <ObservabilityModal onClose={() => setShowObservability(false)} />}
      {showMemory && <MemoryViewerModal onClose={() => setShowMemory(false)} />}
      {showPrompt && <PromptDialog onClose={() => setShowPrompt(false)} />}
      {showClearConfirm && (
        <ConfirmDialog
          title="清除长期记忆"
          message="确定清除当前用户的长期记忆、工作记忆和待审核记录？此操作不可撤销。"
          onConfirm={handleClearMemories}
          onCancel={() => setShowClearConfirm(false)}
        />
      )}
    </aside>
  )
}
