import { useEffect, useState } from 'react'
import { api } from '../../services/api'
import { useStore } from '../../store'
import type { ModelPreset } from '../../types'
import './ModelDialog.css'

interface Props {
  onClose: () => void
}

export default function ModelDialog({ onClose }: Props) {
  const modelConfig = useStore((s) => s.modelConfig)
  const updateModelConfig = useStore((s) => s.updateModelConfig)
  const loadModelConfig = useStore((s) => s.loadModelConfig)

  const [presets, setPresets] = useState<Record<string, ModelPreset>>({})
  const [model, setModel] = useState(modelConfig?.model || '')
  const [baseUrl, setBaseUrl] = useState(modelConfig?.base_url || '')
  const [useThinking, setUseThinking] = useState(Boolean(modelConfig?.use_thinking))
  const [saving, setSaving] = useState(false)
  const [msg, setMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)

  useEffect(() => {
    api.getModelPresets().then(setPresets).catch(() => {})
    loadModelConfig()
  }, [loadModelConfig])

  useEffect(() => {
    if (modelConfig) {
      setModel(modelConfig.model)
      setBaseUrl(modelConfig.base_url)
      setUseThinking(Boolean(modelConfig.use_thinking))
    }
  }, [modelConfig])

  useEffect(() => {
    const handleEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleEsc)
    return () => window.removeEventListener('keydown', handleEsc)
  }, [onClose])

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault()
    setSaving(true)
    setMsg(null)
    try {
      await updateModelConfig(model.trim(), baseUrl.trim(), useThinking)
      setMsg({ type: 'ok', text: '模型配置已动态生效（无需重启服务）' })
    } catch (err) {
      setMsg({
        type: 'err',
        text: err instanceof Error ? err.message : '切换失败，请确认对应 Provider API Key 已配置',
      })
    } finally {
      setSaving(false)
    }
  }

  const configured = modelConfig?.configured_providers || {}

  return (
    <div className="dialog-overlay" onClick={onClose}>
      <div className="dialog-content model-dialog" onClick={(e) => e.stopPropagation()}>
        <h3 className="dialog-title">动态模型配置</h3>
        <p className="model-dialog-desc">
          选择预设或填写任意 OpenAI 兼容模型地址，保存后立即对后续 Agent 节点生效。
        </p>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
          {Object.entries(presets).map(([label, p]) => {
            const keyReady = configured[p.provider]
            return (
              <button
                key={label}
                type="button"
                onClick={() => {
                  setModel(p.model)
                  setBaseUrl(p.base_url)
                  setUseThinking(p.use_thinking)
                  setMsg(null)
                }}
                style={{
                  padding: '5px 10px',
                  borderRadius: 8,
                  border:
                    model === p.model
                      ? '1px solid var(--color-accent)'
                      : '1px solid var(--color-border)',
                  background:
                    model === p.model ? 'var(--color-accent-subtle)' : 'var(--color-surface)',
                  fontSize: 12,
                  fontWeight: 600,
                }}
              >
                {label} {keyReady ? '✓' : ''}
              </button>
            )
          })}
        </div>

        <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <label style={{ fontSize: 12.5, fontWeight: 600 }}>
            Model ID
            <input
              type="text"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              style={{
                width: '100%',
                marginTop: 4,
                padding: '8px 10px',
                borderRadius: 8,
                border: '1px solid var(--color-border)',
                fontFamily: 'var(--font-mono)',
                fontSize: 12.5,
              }}
              required
            />
          </label>
          <label style={{ fontSize: 12.5, fontWeight: 600 }}>
            Base URL
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              style={{
                width: '100%',
                marginTop: 4,
                padding: '8px 10px',
                borderRadius: 8,
                border: '1px solid var(--color-border)',
                fontFamily: 'var(--font-mono)',
                fontSize: 12.5,
              }}
              required
            />
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12.5 }}>
            <input
              type="checkbox"
              checked={useThinking}
              onChange={(e) => setUseThinking(e.target.checked)}
            />
            启用深度思考（Thinking / Reasoning）参数
          </label>

          {msg && (
            <div
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                fontSize: 12.5,
                background: msg.type === 'ok' ? '#ECFDF5' : '#FEF2F2',
                color: msg.type === 'ok' ? '#047857' : '#B91C1C',
              }}
            >
              {msg.text}
            </div>
          )}

          <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end', marginTop: 8 }}>
            <button type="button" className="dialog-btn dialog-btn--secondary" onClick={onClose}>
              关闭
            </button>
            <button type="submit" className="dialog-btn dialog-btn--primary" disabled={saving}>
              {saving ? '应用中...' : '保存并生效'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
