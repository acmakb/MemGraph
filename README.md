<div align="center">

# MemGraph v3.0

**基于 LangGraph + GraphRAG 的长期记忆多 Agent AI 个人助手系统**

*3-Way GraphRAG (BM25 + Qdrant + 2-Hop KG) · Contradiction Evolution · Multi-Step ReAct + MCP Client/Server · PostgresSaver HITL · LLMOps*

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=flat)](https://docs.astral.sh/uv/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=flat)](https://github.com/langchain-ai/langgraph)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5-3178C6?style=flat&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)](./docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

</div>

---

## 项目简介

**MemGraph** 是一个面向个性化对话、知识沉淀与任务协作场景的**生产级 GraphRAG 长期记忆多 Agent AI 应用系统**。系统围绕大模型应用落地中最核心的五大工程挑战——**跨会话记忆与多跳关系召回、事实更新与矛盾演化、上下文噪声与 Token 预算控制、多步自主工具调用与 MCP 生态扩展、以及隐私合规与可观测评测**——构建了从前端交互、LangGraph 编排、混合检索引擎到持久化底座的完整工程闭环。

### v3.0 核心前沿工程亮点

- **3-Way GraphRAG 检索引擎与自适应得分截断（[knowledge_graph.py](backend/app/memory/knowledge_graph.py)、[manager.py](backend/app/memory/manager.py)、[retriever.py](backend/app/memory/retriever.py)）**：
  - 对话后置抽取自动沉淀 `(Entity, Relation, Entity)` 三元组至 PostgreSQL/SQLite 实体关系图（`memory_entities` / `memory_relations`），支持 **2-Hop BFS 多跳关系遍历**（如 `用户 → 阿杰 → 腾讯 → 深圳`），前端提供交互式 **知识图谱可视化画布** 与 2-Hop 调试检索。
  - **BM25（jieba + Lucene IDF 平滑）+ Qdrant Payload 过滤向量召回 + 2-Hop 图谱召回** 三路融合 **RRF (`k=60`)** → **Min-Max 归一化通道融合重排**（支持热插拔外部 Cross-Encoder Rerank API）→ **Adaptive Score Cutoff 动态阈值截断**。
  - 在保持 **Hit@1 95.00% / MRR 0.9625 / NDCG@5 0.9658** 零损失的前提下，将平均注入记忆条数从 `5.00` 压缩至 **`1.30`（-74% Prompt 噪声）**，端到端 **Context Precision 从 45.00% 跃升至 85.00%（+40pp）**，**Faithfulness 100.00%**。
- **记忆矛盾演化与生命周期管理（`ADD / UPDATE / SUPERSEDE / NOOP`）**：
  - 写入新记忆前自动执行相似召回与矛盾判定（覆盖搬家/换工作/情感状态变更等可变属性快路径 + LLM 冲突合并裁判），旧事实自动标记 `status='superseded'` 并记录 `superseded_by` 演化链，同时同步清理 Qdrant 与知识图谱中的过期边，前端支持随时回溯历史演化归档。
- **LangGraph 真并行多 Agent 编排 + 多步 ReAct 循环 + 持久化 Checkpointer（[graph.py](backend/app/agent/graph.py)）**：
  - `START` 并行扇出至 `intent_emotion`（Pydantic `with_structured_output` 强类型意图与情感解析）与 `rag_retrieval`（3-Way GraphRAG），汇聚进入支持最多 4 步自主推理的 **`tool_planner ↔ tool_executor` 多步 ReAct 工具循环**，最终由 `response_generator` 通过 `astream` 流式输出并支持**客户端断开 / 一键停止生成实时中断**。
  - 全链路接入 **`tiktoken` Token Budget Manager（[token_budget.py](backend/app/agent/token_budget.py)）**，按优先级精确分配 System / Profile / WorkingMemory / Graph / RAG / Tool / 滑动对话历史 Token 预算。
  - 升级 **PostgreSQL 持久化 `HybridPostgresSaver` Checkpointer**（同步+异步连接池代理，无外部库时安全降级 `MemorySaver`），支持跨重启的 HITL `interrupt()` / `Command(resume=...)` 脱敏编辑审批与 `/api/checkpoints/{thread_id}` 时间旅行状态检查。
- **双向 MCP 协议生态：MCP Server + 外部 MCP Client 热插拔（[server.py](backend/app/mcp/server.py)、[client.py](backend/app/mcp/client.py)）**：
  - **作为 MCP Server**（兼容 MCP SDK v2 `MCPServer` / v1 `FastMCP`）：对外暴露长期记忆、2-Hop 知识图谱、用户档案、持久化待办、敏感待审队列等标准 Tools 与 Resources。
  - **作为 MCP Client**：支持在前端工作台或环境变量动态注册外部 **Streamable HTTP / stdio** MCP Server，自动探测工具并封装为 LangChain `StructuredTool` 注入 ReAct Agent。
- **AI-Native 前端交互与 LLMOps 观测闭环（[frontend/](frontend/)、[observability.py](backend/app/core/observability.py)、[eval_memory.py](backend/app/evaluation/eval_memory.py)）**：
  - 浅色 / 暗黑主题切换、实时 LangGraph DAG 执行进度步进条、流式中断停止按钮、ReAct `Step N` 工具调用轨迹卡片、HITL 批准前内联脱敏编辑、代码块一键复制、可编辑结构化档案卡、交互式知识图谱与 MCP 工具管理台。
  - 内置 **LLMOps 观测与 RAG 消融评测看板**（Trace 明细 / TTFT / Token / Infra & Checkpointer 健康状态 / 消融柱状图 / LLM-as-a-Judge 指标卡），支持一键接入 LangSmith。

---

## 系统架构

```text
                      React 18 + TypeScript + Vite (Light / Dark)
 (SSE 流式中断 · Live DAG 步进条 · 知识图谱画布 · HITL 脱敏编辑 · MCP 工作台 · RAG 评测看板)
                                           │
                                           ▼
                              FastAPI + Uvicorn 后端 (uv)
          (双级鉴权 · Redis Lua 限流 · Metrics 中间件 · /api/graph · /api/mcp · /api/checkpoints)
                                           │
                     ┌─────────────────────┴─────────────────────┐
                     ▼                                           ▼
        LangGraph 主工作流 (PostgresSaver)              LangGraph HITL 治理子图
   ┌─────────────────┴─────────────────┐               (PostgresSaver + interrupt())
   ▼                                   ▼                           │
[Intent & Emotion]          [3-Way GraphRAG Retrieval]     敏感隐私候选记忆持久化暂停
(Pydantic Structured)       (BM25 + Qdrant + 2-Hop KG)             │
   └─────────────────┬─────────────────┘                   前端内联脱敏编辑 / 批准 / 拒绝
                     ▼                                     Command(resume=...) 跨重启恢复
          [Tool Planner (ReAct)] ◀──────┐
            /                \          │ (max 4 steps)
      (need tools)        (done)        │
          ▼                   │         │
   [Tool Executor] ───────────┼─────────┘
   (Builtin + External MCP)   │
                              ▼
       [Token Budget Manager (tiktoken)] → [Response Generator (SSE Stream + Abort)]
                              │
                              ▼
    单次结构化后置整合 (Facts + 矛盾演化 SUPERSEDE/UPDATE + KG Triples + Profile + WorkingMemory)
                              │
      ┌──────────────┬────────┴────────┬──────────────────┐
      ▼              ▼                 ▼                  ▼
  PostgreSQL       Qdrant            Redis            MCP 双向生态
(规范化表/图谱/   (过滤向量索引      (热缓存/Lua限流)  (Server 对外暴露 +
 PostgresSaver)   与同步删除)                          Client 热插拔工具)
```

---

## RAG 检索消融与端到端生成评测（实测数据）

基于 40 条多类别中文/双语长期记忆评测用例 + 10 条干扰项（[eval_dataset.json](backend/app/evaluation/eval_dataset.json)，完整报告见 [docs/eval_report.md](docs/eval_report.md)，同步驱动前端 LLMOps 评测图表）：

| 检索模式 | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 | 平均注入条数 | 平均延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25`（中文分词 + Lucene IDF） | 67.50% | 75.00% | 80.00% | 80.00% | 0.7196 | 0.7395 | 2.75 | 31.35 |
| `vector`（Qdrant / Dense Embedding） | 90.00% | 95.00% | 100.00% | 100.00% | 0.9321 | 0.9487 | 5.00 | 266.11 |
| `hybrid_rrf`（3-Way GraphRAG RRF） | 90.00% | 97.50% | 97.50% | 97.50% | 0.9333 | 0.9440 | 5.00 | 270.01 |
| `hybrid_rerank`（3-Way RRF + Rerank） | 95.00% | 97.50% | 97.50% | 97.50% | 0.9625 | 0.9658 | 5.00 | 265.03 |
| **`hybrid_rerank_cutoff`（v3.0 自适应截断）** | **95.00%** | **97.50%** | **97.50%** | **97.50%** | **0.9625** | **0.9658** | **1.30 (-74%)** | **271.33** |

端到端生成质量（LLM-as-a-Judge / RAGAS 风格，10 题抽样，`hybrid_rerank_cutoff`）：
- **Context Precision**: **`85.00%`**（较 v2.0 固定 Top-5 的 `45.00%` 提升 **+40.0pp**）
- **Context Recall**: **`90.00%`**
- **Faithfulness**: **`100.00%`**

> **两轮关键工程调优记录**：
> 1. **重排分差修复**：初版对 `k=60` 的 RRF 分数做 `rrf / max_rrf` 归一化，导致 Top-K 分差压缩在 `0.03` 内（Hit@1 仅 50%）；改为 **Min-Max RRF 归一化 + 稀疏/稠密通道融合重排** 后 Hit@1 跃升至 **95.00%**。
> 2. **GraphRAG 噪声抑制 + Adaptive Score Cutoff**：引入知识图谱初期因泛化关系词（如“喜欢/位于”）导致非相关记忆涌入 RRF；将图谱种子收敛为**命名实体 + 非泛化关系**并调优图谱权重（`0.35`），结合相对峰值/向量通道门控动态截断后，平均上下文注入量减少 **74%** 且 Hit@1/MRR/NDCG 零回退。

---

## 快速启动

完整 Windows / macOS / Linux 启动、Docker Compose 编排、MCP 双向接入与评测指南请阅读 **[docs/QUICKSTART.md](docs/QUICKSTART.md)**；详细功能与底层技术实现解析请阅读 **[docs/FEATURES_AND_IMPLEMENTATION.md](docs/FEATURES_AND_IMPLEMENTATION.md)**。

```bash
# 1. 准备环境变量
cp .env.example .env    # Windows: copy .env.example .env（填入 DEEPSEEK_API_KEY / ZHIPU_API_KEY）

# 2. 启动 PostgreSQL + Redis + Qdrant 基础设施组（Docker Desktop 自动归组为 memgraph）
docker compose up -d

# 3. 同步依赖并启动后端（uv 自动管理 Python 3.12 与 .venv，端口 8000）
uv sync
uv run --directory backend uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# 4. 启动前端（端口 3000）
cd frontend && npm install && npm run dev
```

或使用 Docker Compose 一键全栈部署（含 Nginx 前端与后端容器）：

```bash
docker compose --profile full up -d --build
```

---

## 项目结构

```text
MemGraph/
├── backend/
│   ├── server.py                       # 薄兼容 ASGI 入口（兼容 uvicorn server:app）
│   ├── app/
│   │   ├── main.py                     # FastAPI 应用工厂、Lifespan、中间件与 /api + /api/v1 路由挂载
│   │   ├── api/                        # 按业务领域拆分的 FastAPI Routers
│   │   │   ├── deps.py                 # 运行时服务容器（app_state）与启停生命周期
│   │   │   ├── chat.py                 # POST /api/chat/{user_id}（SSE 流式 + 断连中止）
│   │   │   ├── conversations.py        # 会话与多用户 CRUD 路由
│   │   │   ├── memory.py               # 长期记忆、演化历史、Hybrid 搜索与 HITL 审批路由
│   │   │   ├── graph.py                # 知识图谱导出与 2-Hop 查询路由
│   │   │   ├── workspace.py            # 结构化用户档案与持久化待办路由
│   │   │   ├── mcp.py                  # MCP 工具目录与外部 Server 热插拔路由
│   │   │   ├── ops.py                  # Health / Metrics / Traces / Checkpoints / Eval / Logs
│   │   │   └── config.py               # 动态模型与系统 Prompt 配置路由
│   │   ├── agent/                      # 多 Agent 编排层
│   │   │   ├── graph.py                # LangGraph 并行主图、ReAct 循环、HybridPostgresSaver & HITL 子图
│   │   │   ├── tools.py                # 用户作用域 LangChain 内置工具集（8 Tools）
│   │   │   └── token_budget.py         # tiktoken 上下文 Token 预算分配与历史裁剪
│   │   ├── memory/                     # 认知记忆与 3-Way GraphRAG 引擎
│   │   │   ├── manager.py              # 三层记忆、矛盾演化 (SUPERSEDE/UPDATE)、3-Way RRF 与 Adaptive Cutoff
│   │   │   ├── knowledge_graph.py      # 实体关系三元组存储、2-Hop BFS 遍历与图谱导出
│   │   │   ├── retriever.py            # jieba + Lucene-IDF BM25Okapi + 3-Way RRF 原语
│   │   │   ├── layers.py               # 艾宾浩斯遗忘曲线与核心/重要/常规分层
│   │   │   ├── temporal.py             # 时间元数据解析
│   │   │   ├── sensitivity.py          # PII / 凭证 / 隐私敏感检测守卫
│   │   │   ├── working_memory.py       # 跨会话工作记忆仓储
│   │   │   └── user_profile.py         # 结构化用户档案卡与白名单更新
│   │   ├── mcp/                        # MCP 双向协议层
│   │   │   ├── server.py               # MCP Server（兼容 SDK v2/v1，对外暴露记忆/图谱/档案/待办）
│   │   │   └── client.py               # 外部 MCP Server (Streamable HTTP / stdio) 热插拔桥接
│   │   ├── infra/                      # 基础设施适配层
│   │   │   ├── database.py             # psycopg_pool 连接池 + Schema v4 + SQLite 安全回退
│   │   │   ├── redis_cache.py          # Redis 原子 Lua 限流（自愈熔断）+ 热数据缓存
│   │   │   └── vector_store.py         # Qdrant 向量索引、Payload 过滤与同步删除
│   │   ├── repositories/               # 业务持久化仓储
│   │   │   ├── conversation.py         # 会话与消息仓储
│   │   │   └── todo.py                 # 持久化待办仓储（Web / Agent / MCP 共享）
│   │   ├── core/                       # 核心配置、LLM 工厂、安全与可观测
│   │   │   ├── paths.py                # 统一运行时文件路径定义
│   │   │   ├── llm.py                  # OpenAI 兼容多厂商 LLM 客户端工厂
│   │   │   ├── model_config.py         # 动态模型配置与 Provider 路由
│   │   │   ├── model_presets.py        # 预设模型清单
│   │   │   ├── media.py                # 多模态图片校验与预处理
│   │   │   ├── security.py             # 双级 API Key 鉴权、限流器与内存日志缓冲
│   │   │   └── observability.py        # Agent Trace、Token/TTFT Metrics 与 LangSmith 集成
│   │   ├── schemas/api.py              # Pydantic API 请求契约
│   │   └── evaluation/                 # RAG 消融与 LLM-as-a-Judge 评测套件
│   │       ├── eval_memory.py          # 40 题 5 模式评测 CLI
│   │       ├── eval_dataset.json       # 长期记忆基准评测集
│   │       └── eval_latest.json        # 最新实测结果快照（驱动前端评测看板）
│   └── tests/                          # pytest 单元测试与集成测试（38 tests）
├── frontend/src/                       # React 18 + TypeScript + Zustand + Vite（按功能域模块化）
│   ├── features/
│   │   ├── chat/                       # 对话主区、Live DAG 步进、流式中断、HITL 编辑、消息气泡
│   │   ├── sidebar/                    # 侧边栏、会话列表、用户切换、统计卡片与暗黑主题切换
│   │   ├── memory/                     # 记忆工作台、3-Way GraphRAG 调试、知识图谱画布、档案编辑、MCP 面板
│   │   ├── observability/              # LLMOps Trace/Metrics/Logs 与 RAG 消融评测图表组件
│   │   └── settings/                   # 模型配置弹窗与 System Prompt 编辑弹窗
│   ├── components/                     # 通用基础组件（ConfirmDialog / ErrorBoundary）
│   ├── services/api.ts                 # 统一 HTTP / SSE 客户端
│   ├── store/                          # Zustand 全局状态管理（useAppStore）
│   ├── types/index.ts                  # 全量领域 TypeScript 类型定义
│   └── __tests__/                      # Vitest 组件与状态交互测试（17 tests）
├── docs/
│   ├── FEATURES_AND_IMPLEMENTATION.md  # 功能全景与核心技术实现文档
│   ├── QUICKSTART.md                   # 启动、部署、MCP 双向接入与评测完整文档
│   └── eval_report.md                  # 最新实测 RAG 评测报告
├── pyproject.toml / uv.lock            # uv 依赖与 Python 3.12 锁定配置
├── docker-compose.yml                  # memgraph 统一编排栈（Infra 默认 + full profile 全栈）
├── Dockerfile.backend / Dockerfile.frontend
├── start.bat / start.sh                # Windows / Unix 一键启动脚本
└── .github/workflows/ci.yml            # GitHub Actions CI（uv Ruff + Pytest / ESLint + Vite + Vitest）
```

---

## License

MIT License
