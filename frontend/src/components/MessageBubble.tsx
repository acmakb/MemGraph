import { useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Message } from '../types'
import './MessageBubble.css'

interface Props {
  message: Message
}

const INTENT_LABELS: Record<string, string> = {
  chat: '对话推理',
  memory_query: '记忆检索',
  tool_task: '工具调用',
}

export default function MessageBubble({ message }: Props) {
  const isUser = message.role === 'user'
  const hasImage = !!message.image
  const [traceOpen, setTraceOpen] = useState(false)

  const toolCalls = message.toolCalls || message.trace?.tool_calls || []
  const trace = message.trace

  const renderContent = useMemo(() => {
    if (hasImage) {
      return (
        <>
          <img src={message.image} alt="uploaded" className="bubble-image" />
          {message.content && (
            <div className="bubble-text">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
            </div>
          )}
        </>
      )
    }
    return <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
  }, [message.content, message.image, hasImage])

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
                  {toolCalls.length > 0 && <span>· 工具 {toolCalls.length} 次</span>}
                  <span>· TTFT {Math.round(trace.ttft_ms)}ms</span>
                  <span>· {trace.total_tokens} tok</span>
                </>
              ) : (
                <span>Agent 正在执行 {toolCalls.length} 个工具调用...</span>
              )}
              <span className="bubble-trace-caret">{traceOpen ? '▴' : '▾'}</span>
            </button>

            {traceOpen && (
              <div className="bubble-trace-panel">
                {trace && (
                  <div className="bubble-trace-grid">
                    <span>Trace ID: <code>{trace.trace_id}</code></span>
                    <span>模型: <code>{trace.model}</code></span>
                    <span>意图节点: {trace.intent_ms}ms</span>
                    <span>Hybrid RAG: {trace.retrieval_ms}ms</span>
                    <span>工具耗时: {trace.tool_ms}ms</span>
                    <span>生成耗时: {trace.generation_ms}ms</span>
                    <span>总耗时: {trace.total_ms}ms</span>
                    <span>Tokens: {trace.prompt_tokens} in / {trace.completion_tokens} out</span>
                  </div>
                )}
                {toolCalls.length > 0 && (
                  <div className="bubble-tool-list">
                    {toolCalls.map((tc, idx) => (
                      <div key={idx} className="bubble-tool-item">
                        <div className="bubble-tool-head">
                          <code>{tc.name}</code>
                          <span className={`bubble-tool-status bubble-tool-status--${tc.status || 'ok'}`}>
                            {tc.status === 'running' ? '执行中' : tc.status === 'error' ? '失败' : `${tc.duration_ms ?? 0}ms`}
                          </span>
                        </div>
                        <div className="bubble-tool-args">
                          参数: <code>{JSON.stringify(tc.args)}</code>
                        </div>
                        {tc.result && (
                          <div className="bubble-tool-res">返回: {tc.result}</div>
                        )}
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
