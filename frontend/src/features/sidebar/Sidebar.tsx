import { useState } from 'react'
import { Activity, Database, Edit3, Moon, Plus, Sun, Trash2 } from 'lucide-react'
import { useStore } from '../../store'
import ConversationList from './ConversationList'
import UserSection from './UserSection'
import StatsCard from './StatsCard'
import ModelDialog from '../settings/ModelDialog'
import ConfirmDialog from '../../components/ConfirmDialog'
import ObservabilityModal from '../observability/ObservabilityModal'
import MemoryViewerModal from '../memory/MemoryViewerModal'
import PromptDialog from '../settings/PromptDialog'
import './Sidebar.css'

export default function Sidebar() {
  const modelConfig = useStore((s) => s.modelConfig)
  const pendingReviews = useStore((s) => s.pendingReviews)
  const theme = useStore((s) => s.theme)
  const toggleTheme = useStore((s) => s.toggleTheme)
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
          <div className="sidebar-brand-sub">GraphRAG · v3.0</div>
        </div>
        <button
          type="button"
          onClick={toggleTheme}
          title={theme === 'dark' ? '切换浅色模式' : '切换深色模式'}
          style={{
            padding: 6,
            borderRadius: 8,
            color: 'var(--color-text-dim)',
            border: '1px solid var(--color-border)',
            background: 'var(--color-surface)',
            display: 'flex',
            alignItems: 'center',
          }}
        >
          {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
        </button>
      </div>

      {modelConfig && (
        <button
          className="sidebar-brand-model"
          onClick={() => setShowModel(true)}
          title="点击动态切换 LLM 模型"
          style={{ marginBottom: 8, width: '100%', justifyContent: 'center' }}
        >
          <span className="sidebar-brand-model-dot" />
          <span className="sidebar-brand-model-label">{modelConfig.model}</span>
        </button>
      )}

      <button className="sidebar-new-chat" onClick={handleNewChat}>
        <Plus size={16} />
        开启新对话
      </button>

      <ConversationList />

      <div className="sidebar-divider" />

      <UserSection />

      <div className="sidebar-actions">
        <button className="sidebar-action-btn" onClick={() => setShowMemory(true)}>
          <Database size={15} />
          记忆 · 图谱 · MCP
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
          <Activity size={15} />
          链路 · 指标 · 评测
        </button>

        <button className="sidebar-action-btn" onClick={() => setShowPrompt(true)}>
          <Edit3 size={15} />
          系统提示词
        </button>

        <button
          className="sidebar-action-btn sidebar-action-btn--danger"
          onClick={() => setShowClearConfirm(true)}
        >
          <Trash2 size={15} />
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
          title="清除长期记忆与图谱"
          message="确定清除当前用户的长期记忆、知识图谱、工作记忆和待审核记录？此操作不可撤销。"
          onConfirm={handleClearMemories}
          onCancel={() => setShowClearConfirm(false)}
        />
      )}
    </aside>
  )
}
