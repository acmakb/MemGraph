import { useState, useRef, useCallback } from 'react'
import { Paperclip, Send, Square } from 'lucide-react'
import { useStore } from '../../store'
import './ChatInput.css'

export default function ChatInput() {
  const [text, setText] = useState('')
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const [imageData, setImageData] = useState<string | null>(null)
  const isLoading = useStore((s) => s.isLoading)
  const sendMessage = useStore((s) => s.sendMessage)
  const stopGeneration = useStore((s) => s.stopGeneration)
  const modelConfig = useStore((s) => s.modelConfig)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const handleSubmit = useCallback(async () => {
    const trimmed = text.trim()
    if (!trimmed || isLoading) return
    setText('')
    setImagePreview(null)
    setImageData(null)
    const gen = sendMessage(trimmed, imageData || undefined)
    while (!(await gen.next()).done) {
      // consume stream
    }
  }, [text, isLoading, imageData, sendMessage])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        handleSubmit()
      }
    },
    [handleSubmit]
  )

  const handleImageUpload = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const result = reader.result as string
      setImagePreview(result)
      setImageData(result)
    }
    reader.readAsDataURL(file)
    if (fileRef.current) fileRef.current.value = ''
  }, [])

  return (
    <div className="chat-input-wrapper">
      {imagePreview && (
        <div className="chat-input-preview">
          <img src={imagePreview} alt="preview" />
          <button
            className="chat-input-preview-remove"
            onClick={() => {
              setImagePreview(null)
              setImageData(null)
            }}
          >
            ✕
          </button>
        </div>
      )}
      <div className="chat-input-container">
        <textarea
          ref={textareaRef}
          className="chat-input-textarea"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="输入消息、检索知识图谱记忆，或让 ReAct Agent 多步管理待办与档案..."
          rows={1}
          disabled={isLoading}
        />
        <div className="chat-input-actions">
          {modelConfig?.multimodal && (
            <>
              <button
                className="chat-input-attach"
                onClick={() => fileRef.current?.click()}
                title="上传图片"
                type="button"
              >
                <Paperclip size={18} />
              </button>
              <input
                ref={fileRef}
                type="file"
                accept="image/jpeg,image/png,image/gif,image/webp"
                style={{ display: 'none' }}
                onChange={handleImageUpload}
              />
            </>
          )}
          {isLoading ? (
            <button
              className="chat-input-send"
              onClick={stopGeneration}
              title="中止流式生成"
              type="button"
              style={{ background: 'var(--color-danger)' }}
            >
              <Square size={15} fill="currentColor" />
            </button>
          ) : (
            <button
              className="chat-input-send"
              onClick={handleSubmit}
              disabled={!text.trim()}
              title="发送"
              type="button"
            >
              <Send size={16} />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
