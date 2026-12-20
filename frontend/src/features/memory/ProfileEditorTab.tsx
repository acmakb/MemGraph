import { useState } from 'react'
import { Edit3, Save, X } from 'lucide-react'
import type { MemoryDetail, UserProfileData } from '../../types'

interface Props {
  profile: UserProfileData
  coreMemories: MemoryDetail[]
  onSaveProfile: (updates: Record<string, unknown>) => Promise<void>
}

function splitTags(raw: string): string[] {
  return raw
    .split(/[,，、\n]/)
    .map((s) => s.trim())
    .filter(Boolean)
}

export default function ProfileEditorTab({ profile, coreMemories, onSaveProfile }: Props) {
  const { identity, preferences, relationships, emotional_profile } = profile
  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)

  const [name, setName] = useState(String(identity.name ?? ''))
  const [age, setAge] = useState(identity.age != null ? String(identity.age) : '')
  const [location, setLocation] = useState(String(identity.location ?? ''))
  const [occupation, setOccupation] = useState(String(identity.occupation ?? ''))
  const [hobbies, setHobbies] = useState(
    Array.isArray(preferences.hobbies) ? preferences.hobbies.map(String).join('、') : ''
  )
  const [goals, setGoals] = useState(
    Array.isArray(preferences.goals) ? preferences.goals.map(String).join('、') : ''
  )
  const [dislikes, setDislikes] = useState(
    Array.isArray(preferences.dislikes) ? preferences.dislikes.map(String).join('、') : ''
  )

  const startEdit = () => {
    setName(String(identity.name ?? ''))
    setAge(identity.age != null ? String(identity.age) : '')
    setLocation(String(identity.location ?? ''))
    setOccupation(String(identity.occupation ?? ''))
    setHobbies(Array.isArray(preferences.hobbies) ? preferences.hobbies.map(String).join('、') : '')
    setGoals(Array.isArray(preferences.goals) ? preferences.goals.map(String).join('、') : '')
    setDislikes(
      Array.isArray(preferences.dislikes) ? preferences.dislikes.map(String).join('、') : ''
    )
    setEditing(true)
  }

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault()
    setSaving(true)
    try {
      const nextIdentity: Record<string, unknown> = {
        name: name.trim() || null,
        location: location.trim() || null,
        occupation: occupation.trim() || null,
      }
      if (age.trim() && /^\d+$/.test(age.trim())) {
        nextIdentity.age = Number(age.trim())
      }
      await onSaveProfile({
        identity: nextIdentity,
        preferences: {
          hobbies: splitTags(hobbies),
          goals: splitTags(goals),
          dislikes: splitTags(dislikes),
        },
      })
      setEditing(false)
    } finally {
      setSaving(false)
    }
  }

  const hasData = (obj: Record<string, unknown>) =>
    Object.values(obj).some(
      (v) => v !== null && v !== undefined && v !== '' && !(Array.isArray(v) && v.length === 0)
    )

  const isEmpty =
    !hasData(identity) &&
    !hasData(preferences) &&
    !hasData(relationships) &&
    !hasData(emotional_profile) &&
    coreMemories.length === 0

  if (editing) {
    const inputStyle = {
      width: '100%',
      padding: '7px 10px',
      borderRadius: 8,
      border: '1px solid var(--color-border)',
      background: 'var(--color-bg)',
      color: 'var(--color-text)',
      fontSize: 13,
    }
    return (
      <form onSubmit={handleSave} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div className="mem-section-title">编辑用户结构化档案</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            称呼 / 姓名
            <input style={inputStyle} value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            年龄
            <input style={inputStyle} value={age} onChange={(e) => setAge(e.target.value)} />
          </label>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            城市 / 所在地
            <input
              style={inputStyle}
              value={location}
              onChange={(e) => setLocation(e.target.value)}
            />
          </label>
          <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
            职业 / 专业
            <input
              style={inputStyle}
              value={occupation}
              onChange={(e) => setOccupation(e.target.value)}
            />
          </label>
        </div>
        <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
          兴趣偏好（逗号或顿号分隔）
          <input style={inputStyle} value={hobbies} onChange={(e) => setHobbies(e.target.value)} />
        </label>
        <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
          长期目标（逗号或顿号分隔）
          <input style={inputStyle} value={goals} onChange={(e) => setGoals(e.target.value)} />
        </label>
        <label style={{ fontSize: 12, color: 'var(--color-text-dim)' }}>
          忌口 / 雷区（逗号或顿号分隔）
          <input style={inputStyle} value={dislikes} onChange={(e) => setDislikes(e.target.value)} />
        </label>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="submit"
            disabled={saving}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 14px',
              borderRadius: 8,
              background: 'var(--color-accent)',
              color: '#fff',
              fontSize: 12.5,
              fontWeight: 600,
            }}
          >
            <Save size={13} /> {saving ? '保存中...' : '保存档案'}
          </button>
          <button
            type="button"
            onClick={() => setEditing(false)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 12px',
              borderRadius: 8,
              border: '1px solid var(--color-border)',
              fontSize: 12.5,
            }}
          >
            <X size={13} /> 取消
          </button>
        </div>
      </form>
    )
  }

  return (
    <div className="mem-profile">
      <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 10 }}>
        <button
          type="button"
          onClick={startEdit}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 5,
            padding: '5px 12px',
            borderRadius: 8,
            border: '1px solid var(--color-border)',
            fontSize: 12,
            fontWeight: 600,
            color: 'var(--color-accent)',
          }}
        >
          <Edit3 size={12} /> 编辑档案
        </button>
      </div>

      {isEmpty ? (
        <div className="mem-empty">
          暂无结构化档案信息，随着对话推进将自动抽取，也可点击右上角手动编辑
        </div>
      ) : (
        <>
          {hasData(identity) && (
            <div className="mem-section">
              <div className="mem-section-title">基本信息</div>
              <div className="mem-kv-grid">
                {Object.entries(identity).map(([k, v]) =>
                  v ? (
                    <div key={k} className="mem-kv-item">
                      <span className="mem-kv-key">{k}</span>
                      <span className="mem-kv-val">{String(v)}</span>
                    </div>
                  ) : null
                )}
              </div>
            </div>
          )}

          {hasData(preferences) && (
            <div className="mem-section">
              <div className="mem-section-title">偏好与目标</div>
              {Object.entries(preferences).map(([key, val]) => {
                if (!val || (Array.isArray(val) && val.length === 0)) return null
                const items = Array.isArray(val) ? val : [val]
                return (
                  <div key={key} className="mem-pref-row">
                    <span className="mem-pref-key">{key}</span>
                    <div className="mem-pref-tags">
                      {items.map((item, i) => (
                        <span key={i} className="mem-pref-tag">
                          {String(item)}
                        </span>
                      ))}
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {hasData(emotional_profile) && (
            <div className="mem-section">
              <div className="mem-section-title">状态特征</div>
              {Object.entries(emotional_profile).map(([k, v]) =>
                v ? (
                  <div key={k} className="mem-emo-row">
                    <span className="mem-emo-key">{k}</span>
                    <span className="mem-emo-val">
                      {Array.isArray(v) ? v.join('、') : String(v)}
                    </span>
                  </div>
                ) : null
              )}
            </div>
          )}

          {coreMemories.length > 0 && (
            <div className="mem-section">
              <div className="mem-section-title">核心记忆（永不自动遗忘）</div>
              <div className="mem-core-list">
                {coreMemories.map((m) => (
                  <div key={m.id} className="mem-core-card">
                    <span className="mem-core-emoji">{m.emotion_emoji}</span>
                    <span className="mem-core-content">{m.content}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
