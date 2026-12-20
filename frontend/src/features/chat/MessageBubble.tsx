import { useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Check, Copy } from 'lucide-react'
import type { Message } from '../../types'
import './MessageBubble.css'

interface Props {
  message: Message
}

const INTENT_LABELS: Record<string, string> = {
  chat: '对话推理',
  memory_query: '图谱+记忆检索',
  tool_task: 'ReAct 多步工具',
}

function CodeBlock({ className, children }: { className?: string; children?: React.ReactNode }) {
  const [copied, setCopied] = useState(false)
  const raw = String(children || '').replace(/\n$/, '')
  const match = /language-([\w-]+)/.exec(className || '')
  const lang = match ? match[1] : ''

  if (!match && !raw.includes('\n')) {
    return <code className={className}>{children}</code>
  }

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(raw)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      /* ignore clipboard error in headless env */
    }
  }

  return (
    <div
      style={{
        margin: '8px 0',
        borderRadius: 10,
        overflow: 'hidden',
        background: 'var(--color-code-bg)',
        color: 'var(--color-code-text)',
        border: '1px solid var(--color-border)',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '5px 10px',
          background: 'rgba(255,255,255,0.06)',
          fontSize: 11,
          color: '#94A3B8',
        }}
      >
        <span style={{ fontFamily: 'var(--font-mono)' }}>{lang || 'code'}</span>
        <button
          type="button"
          onClick={handleCopy}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 4,
            color: copied ? '#34D399' : '#CBD5E1',
            fontSize: 11,
          }}
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? '已复制' : '复制'}
        </button>
      </div>
      <pre style={{ margin: 0, padding: '10px 12px', background: 'transparent', overflowX: 'auto' }}>
        <code style={{ background: 'none', padding: 0, color: 'inherit', fontSize: 12.5 }}>{raw}</code>
      </pre>
    </div>
  )
}

export default function MessageBubble({ message }: Props) {
  const isUser = message.role === 'user'
  const hasImage = !!message.image
  const [traceOpen, setTraceOpen] = useState(false)

  const toolCalls = message.toolCalls || message.trace?.tool_calls || []
  const trace = message.trace

  const markdownComponents = useMemo(
    () => ({
      code: ({ className, children }: { className?: string; children?: React.ReactNode }) => (
        <CodeBlock className={className}>{children}</CodeBlock>
      ),
      pre: ({ children }: { children?: React.ReactNode }) => <>{children}</>,
    }),
    []
  )

  const renderContent = useMemo(() => {
    if (hasImage) {
      return (
        <>
          <img src={message.image} alt="uploaded" className="bubble-image" />
          {message.content && (
            <div className="bubble-text">
              <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
                {message.content}
              </ReactMarkdown>
            </div>
          )}
        </>
      )
    }
    return (
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
        {message.content}
      </ReactMarkdown>
    )
  }, [message.content, message.image, hasImage, markdownComponents])

  return (
    <div className={`bubble-row ${isUser ? 'bubble-row--user' : 'bubble-row--assistant'}`}>
      {!isUser && <div className="bubble-avatar bubble-avatar--assistant">MG</div>}

      <div className="bubble-column">
        {!isUser && (toolCalls.length > 0 || trace) && (
          <div className="bubble-trace-box">
            <button
              className="bubble-trace-pill"
              onClick={() => setTraceOpen((v) => !v)}
              type="button"
            >
              <span className="bubble-trace-dot" />
              {trace ? (
                <>
                  <span>{INTENT_LABELS[trace.intent] || trace.intent}</span>
                  <span>· 召回 {trace.retrieved_count} 条记忆</span>
                  {toolCalls.length > 0 && <span>· 工具 {toolCalls.length} 步</span>}
                  <span>· TTFT {Math.round(trace.ttft_ms)}ms</span>
                  <span>· {trace.total_tokens} tok</span>
                </>
              ) : (
                <span>ReAct Agent 正在执行第 {toolCalls.length} 步工具调用...</span>
              )}
              <span className="bubble-trace-caret">{traceOpen ? '▴' : '▾'}</span>
            </button>

            {traceOpen && (
              <div className="bubble-trace-panel">
                {trace && (
                  <div className="bubble-trace-grid">
                    <span>
                      Trace ID: <code>{trace.trace_id}</code>
                    </span>
                    <span>
                      模型: <code>{trace.model}</code>
                    </span>
                    <span>意图节点: {trace.intent_ms}ms</span>
                    <span>GraphRAG: {trace.retrieval_ms}ms</span>
                    <span>工具耗时: {trace.tool_ms}ms</span>
                    <span>生成耗时: {trace.generation_ms}ms</span>
                    <span>总耗时: {trace.total_ms}ms</span>
                    <span>
                      Tokens: {trace.prompt_tokens} in / {trace.completion_tokens} out
                    </span>
                  </div>
                )}
                {toolCalls.length > 0 && (
                  <div className="bubble-tool-list">
                    {toolCalls.map((tc, idx) => (
                      <div key={idx} className="bubble-tool-item">
                        <div className="bubble-tool-head">
                          <span>
                            {tc.step ? (
                              <span
                                style={{
                                  fontSize: 10.5,
                                  fontWeight: 700,
                                  marginRight: 6,
                                  padding: '1px 5px',
                                  borderRadius: 4,
                                  background: 'var(--color-accent-subtle)',
                                  color: 'var(--color-accent)',
                                }}
                              >
                                Step {tc.step}
                              </span>
                            ) : null}
                            <code>{tc.name}</code>
                          </span>
                          <span
                            className={`bubble-tool-status bubble-tool-status--${tc.status || 'ok'}`}
                          >
                            {tc.status === 'running'
                              ? '执行中'
                              : tc.status === 'error'
                                ? '失败'
                                : `${tc.duration_ms ?? 0}ms`}
                          </span>
                        </div>
                        <div className="bubble-tool-args">
                          参数: <code>{JSON.stringify(tc.args)}</code>
                        </div>
                        {tc.result && <div className="bubble-tool-res">返回: {tc.result}</div>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        <div
          className={`bubble ${isUser ? 'bubble--user' : 'bubble--assistant'} ${
            hasImage ? 'bubble--has-image' : ''
          }`}
        >
          {renderContent}
        </div>
      </div>

      {isUser && <div className="bubble-avatar bubble-avatar--user">我</div>}
    </div>
  )
}
