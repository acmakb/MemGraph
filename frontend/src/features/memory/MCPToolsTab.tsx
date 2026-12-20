import { useState } from 'react'
import { Trash2 } from 'lucide-react'
import { api } from '../../services/api'
import type { MCPToolsResponse } from '../../types'

interface Props {
  mcpData: MCPToolsResponse | null
  onRefresh: () => Promise<void>
}

export default function MCPToolsTab({ mcpData, onRefresh }: Props) {
  const [mcpName, setMcpName] = useState('')
  const [mcpTransport, setMcpTransport] = useState<'streamable_http' | 'stdio'>('streamable_http')
  const [mcpEndpoint, setMcpEndpoint] = useState('')
  const [mcpBusy, setMcpBusy] = useState(false)
  const [mcpNotice, setMcpNotice] = useState('')

  const handleRegisterMCP = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!mcpName.trim() || !mcpEndpoint.trim()) return
    setMcpBusy(true)
    setMcpNotice('')
    try {
      const res = await api.registerMCPServer(mcpName.trim(), mcpTransport, mcpEndpoint.trim())
      setMcpName('')
      setMcpEndpoint('')
      setMcpNotice(
        `已注册 ${res.server.name}，探测到 ${res.server.discovered_tools.length} 个远程工具`
      )
      await onRefresh()
    } catch (err) {
      setMcpNotice(err instanceof Error ? `注册失败：${err.message}` : '注册失败')
    } finally {
      setMcpBusy(false)
    }
  }

  const handleDeleteMCP = async (name: string) => {
    setMcpBusy(true)
    setMcpNotice('')
    try {
      await api.deleteMCPServer(name)
      setMcpNotice(`已移除 MCP 服务 ${name}`)
      await onRefresh()
    } catch (err) {
      setMcpNotice(err instanceof Error ? `移除失败：${err.message}` : '移除失败')
    } finally {
      setMcpBusy(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="mem-section" style={{ marginBottom: 0 }}>
        <div className="mem-section-title">
          注册外部 MCP Server（Streamable HTTP / stdio 热插拔）
        </div>
        <form
          onSubmit={handleRegisterMCP}
          style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}
        >
          <input
            type="text"
            value={mcpName}
            onChange={(e) => setMcpName(e.target.value)}
            placeholder="服务名称（如 github / docs）"
            style={{
              width: 150,
              padding: '8px 10px',
              borderRadius: 8,
              border: '1px solid var(--color-border)',
              background: 'var(--color-bg)',
              color: 'var(--color-text)',
              fontSize: 12.5,
            }}
          />
          <select
            value={mcpTransport}
            onChange={(e) => setMcpTransport(e.target.value as 'streamable_http' | 'stdio')}
            style={{
              padding: '8px 10px',
              borderRadius: 8,
              border: '1px solid var(--color-border)',
              background: 'var(--color-surface)',
              color: 'var(--color-text)',
              fontSize: 12.5,
            }}
          >
            <option value="streamable_http">Streamable HTTP</option>
            <option value="stdio">stdio 命令</option>
          </select>
          <input
            type="text"
            value={mcpEndpoint}
            onChange={(e) => setMcpEndpoint(e.target.value)}
            placeholder={
              mcpTransport === 'streamable_http'
                ? 'http://localhost:8001/mcp'
                : 'uv run --directory backend python -m app.mcp.server'
            }
            style={{
              flex: 1,
              minWidth: 220,
              padding: '8px 10px',
              borderRadius: 8,
              border: '1px solid var(--color-border)',
              background: 'var(--color-bg)',
              color: 'var(--color-text)',
              fontSize: 12.5,
            }}
          />
          <button
            type="submit"
            disabled={mcpBusy}
            style={{
              padding: '8px 14px',
              borderRadius: 8,
              background: 'var(--color-accent)',
              color: '#fff',
              fontSize: 12.5,
              fontWeight: 600,
            }}
          >
            {mcpBusy ? '连接中...' : '添加并探测'}
          </button>
        </form>
        {mcpNotice && (
          <div style={{ fontSize: 12, color: 'var(--color-accent)', marginBottom: 8 }}>
            {mcpNotice}
          </div>
        )}

        {mcpData && mcpData.external_servers.length > 0 ? (
          <div className="mem-list">
            {mcpData.external_servers.map((srv) => (
              <div key={srv.name} className="mem-card">
                <div className="mem-card-header">
                  <span className="mem-layer-badge mem-layer--important">{srv.transport}</span>
                  <strong>{srv.name}</strong>
                  <code style={{ fontSize: 11.5, color: 'var(--color-text-dim)' }}>
                    {srv.endpoint}
                  </code>
                  <button
                    type="button"
                    onClick={() => handleDeleteMCP(srv.name)}
                    style={{
                      marginLeft: 'auto',
                      color: 'var(--color-danger)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 4,
                      fontSize: 11.5,
                    }}
                  >
                    <Trash2 size={12} /> 移除
                  </button>
                </div>
                <div className="mem-card-tags">
                  {srv.discovered_tools.length === 0 ? (
                    <span className="mem-meta-count">暂未发现远程工具（可检查端点连通性）</span>
                  ) : (
                    srv.discovered_tools.map((t) => (
                      <span key={t.name} className="mem-tag" title={t.description}>
                        {t.name}
                      </span>
                    ))
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div style={{ fontSize: 12.5, color: 'var(--color-text-muted)' }}>
            尚未挂载外部 MCP Server。挂载后将自动转换为 LangChain StructuredTool 并接入多步 ReAct Agent。
          </div>
        )}
      </div>

      <div className="mem-section" style={{ marginBottom: 0 }}>
        <div className="mem-section-title">
          内置 Agent 工具集（{mcpData?.builtin_tools.length ?? 0} 个 · 同时作为 MCP Server 暴露）
        </div>
        <div className="mem-list">
          {(mcpData?.builtin_tools || []).map((t) => (
            <div key={t.name} className="mem-card">
              <div className="mem-card-header" style={{ marginBottom: 4 }}>
                <code style={{ fontWeight: 700, color: 'var(--color-accent)' }}>{t.name}</code>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--color-text-dim)' }}>{t.description}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
