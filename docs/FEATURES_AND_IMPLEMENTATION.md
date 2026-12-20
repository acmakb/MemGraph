# MemGraph v3.0 功能与技术实现文档

本文档系统介绍 **MemGraph** 实现了哪些核心功能、每一项功能的底层技术实现方式、关键数据结构与工程设计权衡，适用于项目功能查阅、二次开发维护以及技术架构评审 / 面试讲解。

---

## 一、项目定位与解决的核心问题

**MemGraph** 是一个基于 **LangGraph + 3-Way GraphRAG + MCP 双向生态** 构建的**长期记忆多 Agent AI 个人助手系统**，主要解决大模型应用在实际落地中的 5 类典型痛点：

| 痛点 | MemGraph 的工程解法 |
| :--- | :--- |
| **跨会话失忆 & 关系断裂** | 三层认知记忆（核心/重要/常规）+ 跨会话工作记忆 + 结构化用户档案 + 实体关系知识图谱（2-Hop BFS） |
| **检索召回不稳 & 上下文噪声高** | BM25（Lucene IDF 平滑）+ Qdrant 向量 + 2-Hop 图谱三路 RRF 融合 + Min-Max 通道重排 + Adaptive Score Cutoff 动态截断 |
| **用户事实变更导致记忆冲突** | 记忆矛盾演化门控（`ADD / UPDATE / SUPERSEDE / NOOP`），自动取代旧事实并同步清理 Qdrant 与图谱过期边 |
| **敏感隐私自动入库合规风险** | 双层 PII 检测 + LangGraph `interrupt()` / `Command(resume=...)` 持久化 HITL 审批，支持批准前脱敏编辑 |
| **Agent 能力受限 & 黑盒不可观测** | 多步 ReAct 工具循环 + 外部 MCP Server 热插拔 + `tiktoken` Token 预算管理 + 全链路 Trace / Metrics / 消融评测闭环 |

---

## 二、总体系统架构与请求生命周期

### 2.1 分层架构图

```mermaid
flowchart TD
    UI["React 18 + TypeScript 前端工作台 (features/*)"] -->|SSE Stream / REST| API["FastAPI 路由层 (app/api/* · 8 Routers)"]
    API --> SEC["安全与治理中间件 (鉴权 / Redis Lua 限流 / Metrics)"]
    SEC --> WF["LangGraph 主工作流 (app/agent/graph.py · HybridPostgresSaver)"]
    SEC --> GOV["LangGraph HITL 治理子图 (interrupt / Command resume)"]

    WF --> N1["intent_emotion (Pydantic 结构化意图与情绪)"]
    WF --> N2["rag_retrieval (3-Way GraphRAG 检索)"]
    N1 --> TP["tool_planner (多步 ReAct 规划 · max 4 steps)"]
    N2 --> TP
    TP -->|need tool| TE["tool_executor (8 内置工具 + 外部 MCP 工具)"]
    TE --> TP
    TP -->|ready| GEN["response_generator (TokenBudget + astream + Abort)"]
    GEN --> POST["process_post_turn_memory (单次结构化后置抽取)"]

    POST --> MM["MemoryManager (去重 / 矛盾演化 / 遗忘曲线)"]
    POST --> KG["KnowledgeGraphStore (三元组抽取 / 2-Hop BFS)"]
    POST --> GOV

    MM --> PG[("PostgreSQL 15 (14 张规范化表 + Checkpoint 表)")]
    MM --> QD[("Qdrant (Payload 过滤向量索引)")]
    KG --> PG
    API --> RD[("Redis 7 (热缓存 + Lua 限流)")]
    TE --> MCPC["MCPClientManager (Streamable HTTP / stdio)"]
    MCPS["MCP Server (app/mcp/server.py · 11 Tools + 3 Resources)"] --> PG
    MCPS --> QD
```

### 2.2 单轮对话端到端时序

```mermaid
sequenceDiagram
    participant U as 前端 ChatArea (Zustand + SSE)
    participant API as FastAPI /api/chat/{user_id}
    participant LG as LangGraph Workflow
    participant RAG as 3-Way GraphRAG (BM25+Qdrant+KG)
    participant LLM as Chat LLM (DeepSeek/OpenAI/GLM)
    participant DB as PostgreSQL / Qdrant / Redis

    U->>API: POST /api/chat/{user_id} (message, conv_id, history)
    API->>DB: ensure_conversation(user_id) 确定 thread_id
    API->>LG: workflow.ainvoke(state, thread_id, event_queue, cancel_event)
    par 并行扇出 (START)
        LG->>LLM: intent_emotion (Pydantic 结构化输出)
    and
        LG->>RAG: rag_retrieval (BM25 + Qdrant + 2-Hop KG -> RRF -> Rerank -> Cutoff)
    end
    LG-->>U: SSE node_start / node_end (实时 DAG 步进进度)
    loop 多步 ReAct 循环 (最多 4 步)
        LG->>LLM: tool_planner (bind_tools: 8 内置 + 外部 MCP)
        opt 触发工具调用
            LG-->>U: SSE tool_call
            LG->>DB: tool_executor 执行工具并返回 ToolMessage
            LG-->>U: SSE tool_result (带 Step 序号与耗时)
        end
    end
    LG->>LLM: TokenBudgetManager 裁剪上下文 -> astream 流式生成
    LG-->>U: SSE token (支持前端 AbortController / 断连实时中止)
    LG->>DB: 写入 AgentTrace + 持久化 LangGraph Checkpoint
    LG->>LLM: process_post_turn_memory (单次抽取 Facts/Triples/Profile/WM)
    alt 检测到敏感隐私
        LG->>DB: HITL 子图 interrupt() 暂停并保存待审记录
        LG-->>U: SSE memory_review (前端弹出脱敏编辑审批卡)
    else 普通记忆
        LG->>DB: reconcile_and_store_memory (SUPERSEDE/UPDATE/ADD) + upsert_triples
        LG-->>U: SSE memory_evolution (前端展示演化通知)
    end
    API-->>U: SSE done (conversation_id, trace_id)
```

---

## 三、核心功能与技术实现详解

### 3.1 LangGraph 真并行多 Agent 编排与多步 ReAct 循环

- **功能表现**：
  - 用户发消息后，前端实时展示每个 Agent 节点的执行状态、耗时与命中摘要（DAG 进度步进条）。
  - 支持最多 4 步自主 ReAct 工具链推理（例如先查知识图谱、再查记忆、再建待办），并在消息气泡中折叠展示每一步工具入参、返回值与耗时。
  - 生成过程中可随时点击 **「停止生成」** 立即中止模型流式输出并停止后端推理。
  - 对话状态持久化到 PostgreSQL，支持通过 `GET /api/checkpoints/{thread_id}` 进行时间旅行（Time-Travel）状态回溯。
- **底层实现**（[backend/app/agent/graph.py](../backend/app/agent/graph.py)、[backend/app/agent/tools.py](../backend/app/agent/tools.py)、[backend/app/agent/token_budget.py](../backend/app/agent/token_budget.py)）：
  1. **并行扇出图拓扑**：`START` 同时派发至 `intent_emotion` 与 `rag_retrieval` 两个异步节点，二者完成后在 `tool_planner` 汇聚，显著降低首字延迟（TTFT）。
  2. **强类型结构化意图解析**：`intent_emotion` 节点优先使用 LangChain `with_structured_output(IntentAnalysisOutput)` 约束输出 `intent`（`chat | memory_query | tool_task`）、`current_emotion`、`emotion_intensity` 与 `expanded_queries`；对不支持结构化输出的模型自动降级 JSON 解析与规则兜底。
  3. **多步 ReAct 条件循环**：`tool_planner` 通过 `llm.bind_tools(all_tools)` 绑定 8 个用户作用域内置工具 + 动态挂载的外部 MCP 工具；若模型返回 `tool_calls` 且 `tool_step < 4`，条件边路由至 `tool_executor` 执行并将 `ToolMessage` 追加到 `tool_history` 再回到 `tool_planner`；否则进入 `response_generator`。
  4. **Token 精确预算控制**：`TokenBudgetManager` 基于 `tiktoken`（`cl100k_base`）为 System Persona（800）、Profile（350）、WorkingMemory（350）、Graph（450）、RAG（1200）、Tool 输出（900）分配固定上限，剩余预算从最新对话向旧历史倒序保留滑动窗口，防止上下文超长或关键信息被截断。
  5. **流式中止与客户端断连监听**：FastAPI 层通过后台协程每 `250ms` 检测 `request.is_disconnected()` 并置位 `asyncio.Event` (`cancel_event`)；`response_generator` 在 `astream` 循环内每个 chunk 检测该事件，前端 `AbortController.abort()` 触发后后端立即退出生成循环并落库已生成片段。
  6. **跨平台持久化 `HybridPostgresSaver`**：`langgraph-checkpoint-postgres` 的原生 `PostgresSaver` 仅提供同步方法，而 `AsyncPostgresSaver` 在 Windows 默认 `ProactorEventLoop` 下不可用。系统实现 `HybridPostgresSaver(PostgresSaver)`，底层挂载 `psycopg_pool.ConnectionPool`，以 `asyncio.to_thread(...)` 代理全部异步接口（`aget_tuple`/`aput`/`aput_writes`/`alist` 等），同时兼容异步流式主图、同步 HITL 治理子图以及 Windows / Linux / Docker 跨平台部署；无 PostgreSQL 时自动回退 `MemorySaver`。

---

### 3.2 三层认知记忆与 3-Way GraphRAG 检索引擎

- **功能表现**：
  - 自动沉淀用户长期事实、偏好、人际关系与目标，并在后续对话中按需召回。
  - 支持 2-Hop 多跳关系推理（例如记住“阿杰在腾讯工作”+“腾讯在深圳”，询问“我认识谁在深圳？”可沿图谱路径召回）。
  - 前端提供 **「记忆图谱与工作台」**：支持 5 种检索模式实时调试（查看 BM25 / Vector / Graph / RRF / Final 各分项得分）、手动调整记忆层级、查看交互式 SVG 知识图谱画布并进行 2-Hop 关系查询。
- **底层实现**（[backend/app/memory/manager.py](../backend/app/memory/manager.py)、[backend/app/memory/knowledge_graph.py](../backend/app/memory/knowledge_graph.py)、[backend/app/memory/retriever.py](../backend/app/memory/retriever.py)、[backend/app/memory/layers.py](../backend/app/memory/layers.py)）：
  1. **多层记忆与遗忘曲线**：
     - **工作记忆（`working_memory`）**：保存近期跨会话摘要与最多 5 个开放话题（`open_topics`）。
     - **结构化档案卡（`user_profiles`）**：分 `identity` / `preferences` / `relationships` / `emotional_profile` 四段存储，仅允许白名单字段路径更新，防越权篡改。
     - **三层长期记忆（`memories`）**：根据重要性与情绪强度分为 **核心层（Layer 1，永不自动遗忘）**、**重要层（Layer 2，缓慢衰减）**、**常规层（Layer 3，按艾宾浩斯遗忘曲线衰减）**；每次召回自动强化 `access_count` 并刷新 `last_accessed`，记忆数超过阈值时周期性裁剪低保留率常规记忆。
     - **时间元数据（`temporal.py`）**：正则抽取“昨天 / 上个月 / 去年夏天”等相对时间与人生阶段，落盘 `temporal_json`。
  2. **3-Way Hybrid 检索流水线**：
     - **第 1 路（BM25 稀疏检索）**：使用 `jieba` 中文分词 + `rank_bm25.BM25Okapi`，并针对 1~2 条小语料库负 IDF 归零问题做了 **Lucene IDF 平滑** `log(1 + (N - df + 0.5) / (df + 0.5))`。
     - **第 2 路（Qdrant 稠密向量检索）**：调用 Zhipu `embedding-3`（可配置任意 OpenAI 兼容 Embedding 服务），向 Qdrant 下推 `user_id` + `status=active` Payload 过滤索引；无 Qdrant 时自动回退本地向量余弦计算。
     - **第 3 路（2-Hop GraphRAG 图谱检索）**：在 `memory_entities` 与 `memory_relations` 上以严格命名实体 + 非泛化关系为种子执行 2-Hop BFS（禁止在 1 跳后经中心 Hub 节点 `用户` 泛洪扩散），收集命中的三元组路径及其关联 `source_memory_id`。
     - **融合与重排**：三路按加权 **RRF（`k=60`，图谱权重 `0.35`）** 融合 → **Min-Max RRF 归一化 + 稀疏/稠密通道相似度加权重排**（若配置 `MEMGRAPH_RERANK_API_URL` 可直接调用外部 Cross-Encoder Reranker 如 BGE-Reranker-v2-m3）。
     - **Adaptive Score Cutoff 动态截断**：通过相对峰值比例（`0.86`）、向量相似度比例（`0.85`）与绝对分数下限（`0.65`）过滤低置信度尾部噪声，避免强行塞满 Top-5 污染 Prompt。
  3. **实测消融结果与优化收益**（[docs/eval_report.md](./eval_report.md)，40 题 + 10 干扰项）：
     - `hybrid_rerank_cutoff` 在保持 **Hit@1 = 95.00% / MRR = 0.9625 / NDCG@5 = 0.9658** 零损失的前提下，平均每轮注入记忆从 `5.00` 条压缩至 **`1.30` 条（-74%）**；LLM-as-a-Judge **Context Precision 从 45.00% 提升至 85.00%（+40pp）**，**Faithfulness 达 100.00%**。

---

### 3.3 记忆矛盾演化、语义去重与后置整合

- **功能表现**：
  - 当用户说“我搬到杭州工作了”，系统自动识别与历史“目前在南京工作”矛盾，将旧记忆标记为已取代（`superseded`），保留演化链，前端弹出演化通知并可在工作台展开 **「历史演化归档」** 查看。
  - 当新信息只是补充细节（如补充猫的品种和年龄），系统合并为一条更完整的记忆（`UPDATE`），避免记忆库碎片化膨胀。
- **底层实现**（[backend/app/memory/manager.py](../backend/app/memory/manager.py)、[backend/app/agent/graph.py](../backend/app/agent/graph.py)）：
  1. **单次结构化后置整合（`process_post_turn_memory`）**：对话结束后仅用 **1 次 LLM 调用**（`TURN_EXTRACTION_PROMPT`）联合抽取 `facts`、`triples`、`profile_patch` 与 `working_memory`，相比多路串行抽取节省约 60%+ 后置开销；LLM 失败时自动回退规则抽取。
  2. **四态演化门控（`reconcile_and_store_memory`）**：
     - 写入前先检索 Top-3 相似现存记忆。
     - 精确重复或向量余弦相似度 ≥ `0.92` → **`NOOP`**（强化已有记忆访问次数与重要性）。
     - 命中居住地 / 工作 / 情感关系等可变属性关键词快路径，或 LLM 裁判判定冲突 → **`SUPERSEDE`**（写入新记忆，将旧记忆设为 `status='superseded'` 并写入 `superseded_by=new_id`，同时同步删除 Qdrant 中旧向量点与知识图谱中该旧记忆产生的过期关系边）。
     - LLM 裁判判定为细节补充 → **`UPDATE`**（用 `merged_content` 原地更新旧记忆并刷新向量）。
     - 独立新事实 → **`ADD`**（直接写入并入图）。

---

### 3.4 Human-in-the-Loop（HITL）敏感隐私记忆治理

- **功能表现**：
  - 当对话涉及手机号、身份证号、银行卡号、家庭详细住址、API Key / 密码、医疗或财务敏感信息时，系统**不会自动落库**，而是在前端对话区和工作台「敏感审核」页实时弹出审批卡片。
  - 用户可以在审批卡片中**直接修改/脱敏内容**（例如将完整手机号改为“尾号 8000”），再点击「批准写入」或「拒绝丢弃」。
- **底层实现**（[backend/app/memory/sensitivity.py](../backend/app/memory/sensitivity.py)、[backend/app/agent/graph.py](../backend/app/agent/graph.py) `MemoryGovernanceGraph`）：
  1. **双层检测守卫**：正则确定性守卫（`detect_sensitivity` 覆盖手机号/身份证/银行卡/邮箱/详细门牌/密钥凭证）+ LLM 抽取阶段语义 `sensitive` 标记，任意命中即拦截。
  2. **真 LangGraph 断点挂起与恢复**：`MemoryGovernanceGraph` 编译为独立子图（共享 `HybridPostgresSaver`），候选记录写入 `memory_reviews` 表后进入 `human_approval` 节点并调用 LangGraph **`interrupt({...})`** 真正暂停图执行；用户操作后 `POST /api/memory/reviews/{review_id}/decision` 使用 **`Command(resume={"decision": ..., "edited_content": ...})`** 恢复执行，批准后经 `reconcile_and_store_memory` 落库并同步 Qdrant 与图谱，拒绝则标记 `rejected` 丢弃。因检查点持久化在 PostgreSQL，即使后端重启仍可正常审批恢复。

---

### 3.5 双向 MCP 协议生态（MCP Server + 外部 MCP Client）

- **功能表现**：
  - **向外提供能力（MCP Server）**：Claude Desktop、Cursor、Antigravity 等任意支持 MCP 的外部客户端可直接连接 MemGraph，读取或写入同一用户的长期记忆、知识图谱、档案与待办，与 Web 端数据实时互通。
  - **向内扩展能力（MCP Client）**：用户可在前端「工作台 → MCP 工具」中热插拔注册外部 MCP Server（支持 `streamable_http` 或 `stdio` 传输），系统自动探测远程工具并立即注入 ReAct Agent 使用。
- **底层实现**（[backend/app/mcp/server.py](../backend/app/mcp/server.py)、[backend/app/mcp/client.py](../backend/app/mcp/client.py)）：
  1. **MCP Server**：兼容 MCP SDK v2（`mcp.server.mcpserver.MCPServer`）与 v1（`mcp.server.fastmcp.FastMCP`），直接复用 `DatabaseManager` / `MemoryManager` / `KnowledgeGraphStore` / `ProfileManager` / `TodoStore`，暴露 **11 个标准 Tools**（`search_memory`、`query_knowledge_graph`、`get_memory_graph`、`add_memory`、`get_profile`、`update_profile`、`create_todo`、`list_todos`、`complete_todo`、`list_pending_reviews`、`summarize_conversation`）和 **3 个 Resources**（`memgraph://profile/{user_id}`、`memgraph://working-memory/{user_id}`、`memgraph://graph/{user_id}`）。
  2. **MCP Client**：注册信息持久化在 `mcp_servers` 表（亦支持 `MEMGRAPH_MCP_SERVERS` 环境变量预加载）；`probe_server_tools` 连接远端拉取工具 schema，`get_langchain_tools` 将每个远程工具动态包装为异步 LangChain `StructuredTool`（命名空间前缀 `mcp_<server>_<tool>`），无缝参与 ReAct 循环。

---

### 3.6 企业级数据底座、缓存限流与安全机制

- **功能表现**：
  - 支持 Docker Compose 一键拉起 `memgraph` 基础设施栈（PostgreSQL 15 + Redis 7 + Qdrant），在无外部容器环境下（如 CI / 本地轻量试用）零配置自动降级到本地 SQLite（WAL 模式）+ 内存缓存 + 本地向量余弦，保证核心功能始终可用。
  - 支持多用户隔离、动态切换主流大模型（DeepSeek / OpenAI / 智谱 GLM / 通义千问 / 硅基流动 / 自定义 OpenAI 兼容端点）及动态自定义 System Prompt。
- **底层实现**（[backend/app/infra/database.py](../backend/app/infra/database.py)、[backend/app/infra/redis_cache.py](../backend/app/infra/redis_cache.py)、[backend/app/infra/vector_store.py](../backend/app/infra/vector_store.py)、[backend/app/core/security.py](../backend/app/core/security.py)）：
  1. **PostgreSQL 连接池与规范化 Schema v4**：基于 `psycopg_pool.ConnectionPool` 管理连接，启动时幂等执行 14 张业务表建表与迁移（`schema_migrations`、`users`、`conversations`、`messages`、`memories`、`memory_entities`、`memory_relations`、`mcp_servers`、`memory_embeddings_local`、`memory_reviews`、`user_profiles`、`working_memory`、`todos`、`agent_traces`），向量数据不冗余落 PG。
  2. **Redis 原子 Lua 限流 + 热缓存**：`RedisRateLimitBackend` 使用 Lua 脚本保证 `INCR + EXPIRE` 原子性，内置故障退避熔断（Redis 不可达时切进程内限流并定期自愈探测）；`RedisCache` 为会话列表、用户档案与工作记忆提供 TTL 缓存与写失效，并在 LLMOps 面板展示实时命中率。
  3. **Qdrant 向量索引**：自动为 `user_id`、`status`、`emotion`、`layer`、`importance` 建立 Payload 索引，删除或取代记忆时同步清理对应 Point。
  4. **双级 API Key 鉴权**：普通访问走 `X-Access-Key`（`MEMGRAPH_ACCESS_KEY`），管理类接口（修改模型/Prompt、查看日志/指标、注册外部 MCP Server）走 `X-Admin-Key`（`MEMGRAPH_ADMIN_KEY`），全程使用 `hmac.compare_digest` 防止时序侧信道攻击。
  5. **双版本 API 挂载**：所有业务路由统一聚合后同时挂载于 `/api` 与 `/api/v1`。

---

### 3.7 LLMOps 全链路可观测与 RAG 评测闭环

- **功能表现**：
  - 前端每条助手回复下方可展开内联 Trace 胶囊（总耗时、TTFT、检索条数、Token 消耗）。
  - 点击侧边栏 **「LLMOps 观测」** 可打开 4 标签看板：**Agent Traces 明细**、**Metrics & 基础设施健康状态（DB / Checkpointer / Qdrant / Redis / LangSmith / API 延迟统计）**、**RAG 消融评测可视化柱状图**、**实时服务日志**。
- **底层实现**（[backend/app/core/observability.py](../backend/app/core/observability.py)、[backend/app/evaluation/eval_memory.py](../backend/app/evaluation/eval_memory.py)）：
  1. **Trace 与 Metrics**：`MetricsMiddleware` 记录每个端点请求数、错误率与平均延迟；每轮对话结束写入 `agent_traces` 表记录节点级延迟（`intent_ms` / `retrieval_ms` / `tool_ms` / `generation_ms` / `ttft_ms`）与 Token 用量；配置 `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` 自动上报 LangSmith。
  2. **离线消融 + LLM-as-a-Judge 评测**：基于 40 条多类别评测用例 + 10 条干扰项（`eval_dataset.json`），一键对比 `bm25` / `vector` / `hybrid_rrf` / `hybrid_rerank` / `hybrid_rerank_cutoff` 的 Hit@1/3/5、Recall@5、MRR、NDCG@5、平均注入条数与延迟，并支持调用 LLM 裁判计算 Context Precision / Recall / Faithfulness；评测结果落盘 `eval_latest.json`，由 `GET /api/eval/latest` 直接驱动前端评测看板渲染。

---

### 3.8 AI-Native 前端交互架构

- **功能表现**：
  - **Light / Dark 暗黑主题一键切换**（持久化到 `localStorage`，CSS 变量全覆盖）。
  - **实时执行态可视化**：流式输出期间实时渲染 LangGraph DAG 节点步进条、ReAct `Step N` 工具调用轨迹卡片、以及记忆演化提示条。
  - **开发者友好 Markdown**：支持 GFM 表格、列表与代码块 **一键复制按钮**。
  - **6 标签一体化工作台**：长期记忆（含 3-Way GraphRAG 调试台与历史演化归档）、交互式 SVG 知识图谱画布（缩放/节点高亮关联边/2-Hop 检索）、可编辑用户档案卡、HITL 敏感审核（支持内联脱敏编辑）、持久化待办、外部 MCP Server 热插拔管理。
- **底层实现**（[frontend/src/store/useAppStore.ts](../frontend/src/store/useAppStore.ts)、[frontend/src/services/api.ts](../frontend/src/services/api.ts)、`frontend/src/features/*`）：
  - 采用 **Feature-Sliced** 按功能域组织（`chat` / `sidebar` / `memory` / `observability` / `settings`），单一 `useAppStore`（Zustand）驱动完整 SSE 事件状态机：

| SSE 事件 `type` | 触发时机 | 前端处理逻辑 |
| :--- | :--- | :--- |
| `status` | 阶段切换 | 更新顶部思考状态文案 |
| `node_start` / `node_end` | LangGraph 各节点起止 | 实时更新 DAG 进度步进条与单节点耗时摘要 |
| `tool_call` / `tool_result` | ReAct 工具调用前后 | 在消息气泡中追加/更新 `Step N` 工具卡片状态与结果 |
| `token` | 模型流式吐字 | 增量拼接到最后一条助手消息气泡 |
| `reply` | 生成完成 | 校准最终完整回复文本 |
| `trace` | Trace 落库 | 绑定到当前消息的 `trace` 胶囊 |
| `memory_review` | 命中敏感记忆 | 追加到 `pendingReviews`，对话区弹出内联脱敏审批卡 |
| `memory_evolution` | 记忆取代/更新/新增三元组 | 展示演化通知横幅并刷新统计 |
| `done` / `error` | 流正常结束或异常 | 同步 `conversation_id`、刷新会话与记忆统计或展示重试横幅 |

---

## 四、核心 API 接口总览

所有接口均同时提供 `/api/*` 与 `/api/v1/*` 两个路径前缀：

| 路由模块 | 方法与路径 | 说明 | 鉴权级别 |
| :--- | :--- | :--- | :--- |
| **Chat** (`api/chat.py`) | `POST /api/chat/{user_id}` | LangGraph 多 Agent SSE 流式对话（支持断连中止） | Access |
| **Conversations** (`api/conversations.py`) | `GET/POST /api/conversations/{user_id}` | 列表 / 新建会话 | Access |
| | `GET/PATCH/DELETE /api/conversations/{user_id}/{conv_id}` | 查询 / 重命名 / 删除会话 | Access |
| | `GET/POST /api/users` | 多用户列表与创建 | Access |
| **Memory** (`api/memory.py`) | `GET /api/memory/{user_id}/{stats,layers,detail,history}` | 记忆统计、分层、全量详情与演化历史 | Access |
| | `POST /api/memory/{user_id}/search` | 3-Way GraphRAG 检索调试（返回各分项打分与 2-Hop 路径） | Access |
| | `PATCH /api/memory/{user_id}/{memory_id}/layer` | 手动调整记忆层级（核心/重要/常规） | Access |
| | `DELETE /api/memory/{user_id}[/{memory_id}]` | 删除单条或清空用户全部记忆/图谱/工作记忆 | Access |
| | `GET /api/memory/{user_id}/reviews` | 获取待审批敏感记忆列表 | Access |
| | `POST /api/memory/reviews/{review_id}/decision` | 审批敏感记忆（恢复 LangGraph `interrupt()`） | Access |
| **Graph** (`api/graph.py`) | `GET /api/graph/{user_id}` | 导出用户实体关系图（Nodes + Edges） | Access |
| | `POST /api/graph/{user_id}/query` | 执行 2-Hop BFS 关系路径查询 | Access |
| **Workspace** (`api/workspace.py`) | `GET/PUT /api/profile/{user_id}` | 查询 / 白名单更新结构化用户档案卡 | Access |
| | `GET/POST /api/todos/{user_id}` | 列表 / 新建持久化待办 | Access |
| | `PATCH/DELETE /api/todos/{user_id}/{todo_id}` | 切换完成状态 / 删除待办 | Access |
| **MCP** (`api/mcp.py`) | `GET /api/mcp/tools` | 列出内置工具集与已挂载外部 MCP Server | Access |
| | `POST /api/mcp/servers` / `DELETE /api/mcp/servers/{name}` | 注册探测 / 移除外部 MCP Server | Admin |
| **Config** (`api/config.py`) | `GET/PUT /api/config/model` · `GET /api/config/model-presets` | 查询 / 动态热切换模型与预设列表 | Access / Admin |
| | `GET/PUT /api/config/prompt` | 查询 / 自定义 System Prompt | Access / Admin |
| **LLMOps** (`api/ops.py`) | `GET /api/health` | 基础设施（PG/Checkpointer/Qdrant/Redis/LLM）健康检查 | Public |
| | `GET /api/traces` · `GET /api/traces/{trace_id}` | Agent 全链路 Trace 列表与详情 | Access |
| | `GET /api/checkpoints/{thread_id}` | LangGraph 持久化检查点 Time-Travel 查询 | Access |
| | `GET /api/eval/latest` | 获取最新 RAG 消融与 LLM-as-a-Judge 评测快照 | Access |
| | `GET /api/metrics` · `GET /api/logs` | 端点/LLM/缓存指标与内存日志 | Admin |

---

## 五、代码模块速查索引

- **后端（`backend/app/`）**：
  - 应用组装与路由：[main.py](../backend/app/main.py) · [api/deps.py](../backend/app/api/deps.py) · `api/{chat,conversations,memory,graph,workspace,mcp,ops,config}.py`
  - Agent 编排与预算：[agent/graph.py](../backend/app/agent/graph.py) · [agent/tools.py](../backend/app/agent/tools.py) · [agent/token_budget.py](../backend/app/agent/token_budget.py)
  - 记忆与 GraphRAG：[memory/manager.py](../backend/app/memory/manager.py) · [memory/knowledge_graph.py](../backend/app/memory/knowledge_graph.py) · [memory/retriever.py](../backend/app/memory/retriever.py) · [memory/layers.py](../backend/app/memory/layers.py) · [memory/sensitivity.py](../backend/app/memory/sensitivity.py) · [memory/user_profile.py](../backend/app/memory/user_profile.py) · [memory/working_memory.py](../backend/app/memory/working_memory.py)
  - MCP 双向桥接：[mcp/server.py](../backend/app/mcp/server.py) · [mcp/client.py](../backend/app/mcp/client.py)
  - 基础设施与仓储：[infra/database.py](../backend/app/infra/database.py) · [infra/redis_cache.py](../backend/app/infra/redis_cache.py) · [infra/vector_store.py](../backend/app/infra/vector_store.py) · [repositories/conversation.py](../backend/app/repositories/conversation.py) · [repositories/todo.py](../backend/app/repositories/todo.py)
  - 评测与可观测：[core/observability.py](../backend/app/core/observability.py) · [evaluation/eval_memory.py](../backend/app/evaluation/eval_memory.py)
- **前端（`frontend/src/`）**：
  - 状态与服务层：[store/useAppStore.ts](../frontend/src/store/useAppStore.ts) · [services/api.ts](../frontend/src/services/api.ts) · [types/index.ts](../frontend/src/types/index.ts)
  - 功能域模块：`features/chat/` · `features/sidebar/` · `features/memory/`（含 `KnowledgeGraphView` / `ProfileEditorTab` / `MCPToolsTab`）· `features/observability/`（含 `RagEvalPanel`）· `features/settings/`
