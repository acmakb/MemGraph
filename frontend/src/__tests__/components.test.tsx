import { describe, it, expect, beforeAll, afterAll } from 'vitest'
import { render } from '@testing-library/react'
import App from '../App'
import KnowledgeGraphView from '../features/memory/KnowledgeGraphView'

const originalFetch = globalThis.fetch

function mockResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

beforeAll(() => {
  Element.prototype.scrollIntoView = () => {}
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url =
      typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
    if (url.includes('/health')) {
      return mockResponse({ status: 'ok', auth_required: false, admin_key_configured: false })
    }
    if (url.includes('/users')) {
      return mockResponse([])
    }
    if (url.includes('/conversations')) {
      return mockResponse({ conversations: [], current_id: '' })
    }
    if (url.includes('/reviews')) {
      return mockResponse({ reviews: [] })
    }
    if (url.includes('/memory')) {
      return mockResponse({ total: 0, avg_importance: 0, consolidated_count: 0 })
    }
    if (url.includes('/config/model')) {
      return mockResponse({ model: 'deepseek-v4-flash', base_url: '', multimodal: false })
    }
    return mockResponse({})
  }) as typeof fetch
})

afterAll(() => {
  globalThis.fetch = originalFetch
})

describe('App', () => {
  it('should render MemGraph shell without crashing', () => {
    const { container } = render(<App />)
    expect(container.textContent).toContain('MemGraph')
  })

  it('should render KnowledgeGraphView nodes and edges', () => {
    const { container } = render(
      <KnowledgeGraphView
        userId="u1"
        onRefresh={() => {}}
        graph={{
          nodes: [
            { id: 'n1', name: '用户', type: 'user', mentions: 3 },
            { id: 'n2', name: '阿杰', type: 'person', mentions: 2 },
          ],
          edges: [{ id: 'e1', source: 'n1', relation: '好友是', target: 'n2', confidence: 0.9 }],
          stats: { node_count: 2, edge_count: 1 },
        }}
      />
    )
    expect(container.textContent).toContain('阿杰')
    expect(container.textContent).toContain('好友是')
  })
})
