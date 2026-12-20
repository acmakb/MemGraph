<div align="center">

# MemGraph

**基于 LangGraph 的长期记忆多 Agent AI 个人助手系统**

*Memory-Augmented Multi-Agent Assistant · Hybrid RAG (BM25 + Qdrant + RRF) · HITL `interrupt()` · MCP Server · LLMOps*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C?style=flat)](https://github.com/langchain-ai/langgraph)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5-3178C6?style=flat&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)](./docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

</div>

---

## 项目简介

**MemGraph** 是一个面向个性化对话与任务协作场景的**长期记忆多 Agent AI 个人助手系统**。系统针对传统大模型对话“跨会话失忆、单路向量检索召回不稳定、敏感隐私自动写入风险、黑盒调用难以观测和量化”等核心痛点，构建了完整的 **Agent 编排 + 混合 RAG + 记忆治理 + MCP 工具协议 + LLMOps 评测与可观测** 工程闭环。

### 核心工程亮点

- **LangGraph 真并行多 Agent 编排（[agent_graph.py](backend/agent_graph.py)）**：`START` 并行扇出至 `intent_emotion` 与 `memory_retrieval` 节点，汇聚进入具备 `bind_tools` 能力的 `tool_planner` / `tool_executor` 条件路由，最后由 `response_generator` 通过 `astream` 逐 Token 流式响应；流式与非流式共用同一套编译图。
- **Human-in-the-loop 敏感记忆治理（LangGraph `interrupt()` + `Command(resume=...)`）**：结合正则 PII 守卫（[sensitivity_guard.py](backend/sensitivity_guard.py)）与 LLM 敏感判定，对手机号、证件号、家庭住址、凭证密钥、财务/健康隐私等候选记忆自动暂停图执行并保存 Checkpoint，前端实时弹出审批卡片，经用户批准/修改后再持久化至 PostgreSQL 与 Qdrant。
- **三层认知记忆 + Hybrid RAG 检索引擎（[memory_manager.py](backend/memory_manager.py)、[retriever.py](backend/retriever.py)）**：
  - 跨会话工作记忆 + 结构化用户档案卡 + 三级长期记忆（核心/重要/常规，配合艾宾浩斯遗忘曲线差异化衰减与核心层保护）。
  - **Lucene IDF 平滑中文分词 BM25（`jieba` + `BM25Okapi`）+ Qdrant Payload 过滤向量召回** 双路检索 → **RRF 融合（`k=60`）** → **Min-Max 归一化通道融合多特征 Rerank** + 语义去重（余弦相似度 ≥ 0.92 自动合并强化）。
- **标准化 MCP Server 与共享工具层（[mcp_server.py](backend/mcp_server.py)、[agent_tools.py](backend/agent_tools.py)）**：通过 `FastMCP` 将长期记忆检索/写入、用户画像、持久化待办、敏感待审队列与对话摘要封装为标准 MCP Tools 与 Resources，与 FastAPI 后端共享同一套 PostgreSQL / Redis / Qdrant 仓储，跨进程实时一致。
- **规范化企业级数据底座（[database.py](backend/database.py)、[redis_backend.py](backend/redis_backend.py)、[vector_store.py](backend/vector_store.py)）**：
  - PostgreSQL 连接池（`psycopg_pool`）规范化建表（`users` / `conversations` / `messages` / `memories` / `memory_reviews` / `user_profiles` / `working_memory` / `todos` / `agent_traces`），向量不再冗余落 PG。
  - Redis 原子 Lua 脚本限流（带熔断自动恢复）+ 用户档案/工作记忆/会话热缓存与写失效。
  - Qdrant 自动建索引（`user_id`、`status`、`emotion`、`layer`、`importance`）并下推元数据过滤与同步删除。
  - 无外部依赖环境（如 CI / 单测）自动安全回退到本地 SQLite（WAL）与内存回退。
- **LLMOps 全链路可观测与 RAG 评测闭环（[observability.py](backend/observability.py)、[eval_memory.py](backend/eval_memory.py)）**：
  - 每轮生成唯一 `trace_id`，持久化记录节点耗时、TTFT、召回条数、工具调用明细与 Prompt/Completion Token，前端内置 **链路与指标看板**，支持一键开启 LangSmith。
  - 40 题 + 10 干扰项消融评测集（[eval_dataset.json](backend/eval_dataset.json)），量化对比 `bm25` / `vector` / `hybrid_rrf` / `hybrid_rerank`，并支持 LLM-as-a-Judge（Context Precision / Recall / Faithfulness）。

---

## 系统架构

```text
                    React 18 + TypeScript + Vite Web UI
         (SSE 流式对话 · 内联 Agent Trace · HITL 审批卡 · RAG 调试台 · LLMOps 看板)
                                     │
                                     ▼
                         FastAPI + Uvicorn 后端
          (双级鉴权 · Redis Lua 限流 · Metrics 中间件 · 动态模型切换 · /api/v1)
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
     LangGraph 主工作流 (StateGraph)            LangGraph HITL 治理子图
  ┌──────────────┴──────────────┐            (MemorySaver + interrupt())
  ▼                             ▼                        │
[Intent & Emotion]     [Hybrid RAG Retrieval]    敏感隐私候选记忆暂停
  └──────────────┬──────────────┘                        │
                 ▼                               前端批准/修改/拒绝
         [Tool Planner (ReAct)]               Command(resume=...) 恢复落库
           /                \
     (need tools)        (direct)
         ▼                   │
  [Tool Executor]            │
  (Memory/Profile/Todo)      │
           \                /
            ▼              ▼
     [Response Generator (SSE Stream)]
                 │
                 ▼
     单次结构化后置记忆整合（Facts + Profile + WorkingMemory + Temporal）
                 │
   ┌─────────────┼─────────────┬─────────────┐
   ▼             ▼             ▼             ▼
PostgreSQL     Qdrant        Redis      MCP Server
(规范化元数据)  (过滤向量索引)  (热缓存/限流) (FastMCP 标准接口)
```

---

## RAG 检索消融评测结果

基于 40 条多类别中文/双语长期记忆评测用例 + 10 条干扰记忆（[eval_dataset.json](backend/eval_dataset.json)，完整报告见 [docs/eval_report.md](docs/eval_report.md)）：

| 检索模式 | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25`（中文分词 + Lucene IDF） | 67.50% | 75.00% | 80.00% | 80.00% | 0.7196 | 0.7395 |
| `vector`（Qdrant / Dense Embedding） | 90.00% | 95.00% | 100.00% | 100.00% | 0.9321 | 0.9487 |
| `hybrid_rrf`（BM25 + Vector + RRF） | 90.00% | 97.50% | 97.50% | 97.50% | 0.9333 | 0.9440 |
| **`hybrid_rerank`（融合重排优化版）** | **95.00%** | **97.50%** | **97.50%** | **97.50%** | **0.9625** | **0.9658** |

端到端生成质量（LLM-as-a-Judge / RAGAS 风格，10 题抽样，`Top-K=5`）：
- **Context Recall**: `92.00%` · **Faithfulness**: `99.00%` · **Context Precision**: `45.00%`（单条真值在 Top-5 召回下的精度-召回权衡）

> 工程调优记录：初版重排直接对 `k=60` 的 RRF 分数做 `rrf / max_rrf` 归一化，导致 Top-K 分差被压缩在 `0.03` 以内、辅助特征反压相关性（Hit@1 仅 50%）；重构为 **Min-Max RRF 归一化 + 稀疏/稠密通道相似度融合重排** 后，Hit@1 跃升至 **95.00%**，MRR 达 **0.9625**。

---

## 快速启动

完整 Windows / macOS / Linux 启动、Docker Compose 编排与 MCP 接入指南请阅读 **[docs/QUICKSTART.md](docs/QUICKSTART.md)**。

```bash
# 1. 准备环境变量
cp .env.example .env    # Windows: copy .env.example .env（填入 DEEPSEEK_API_KEY / ZHIPU_API_KEY）

# 2. 启动 PostgreSQL + Redis + Qdrant 基础设施组（Docker Desktop 自动归组为 memgraph）
docker compose up -d

# 3. 同步依赖并启动后端（uv 自动管理虚拟环境，端口 8000）
uv sync
uv run --directory backend uvicorn server:app --host 127.0.0.1 --port 8000 --reload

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
│   ├── server.py               # FastAPI 主入口：SSE、鉴权、Metrics/RateLimit 中间件、REST API
│   ├── agent_graph.py          # LangGraph 并行多 Agent 主图 + HITL interrupt() 记忆治理子图
│   ├── agent_tools.py          # 用户作用域 LangChain Tools（Memory / Profile / Todo / Summary）
│   ├── mcp_server.py           # FastMCP 标准化 MCP Server（Tools + Resources）
│   ├── database.py             # psycopg_pool 连接池 + 规范化 Schema + SQLite 安全回退
│   ├── redis_backend.py        # Redis 原子 Lua 限流（自愈熔断）+ 热数据缓存层
│   ├── vector_store.py         # Qdrant 向量存储（自动 Payload 索引 + 过滤下推 + 同步删除）
│   ├── retriever.py            # jieba + Lucene-IDF BM25Okapi + RRF 融合原语
│   ├── memory_manager.py       # 三层认知记忆、遗忘曲线、语义去重、Hybrid RAG 与 HITL 队列
│   ├── sensitivity_guard.py    # PII / 凭证 / 隐私敏感检测守卫
│   ├── observability.py        # Agent Trace 持久化、Token/TTFT Metrics 与 LangSmith 集成
│   ├── conversation_store.py   # 规范化会话与消息仓储
│   ├── working_memory.py       # 跨会话工作记忆仓储
│   ├── user_profile.py         # 结构化用户档案卡与白名单增量更新
│   ├── todo_store.py           # 持久化待办仓储（Web / Agent / MCP 共享）
│   ├── eval_memory.py          # 40 题 RAG 消融 + LLM-as-a-Judge 评测脚本
│   ├── eval_dataset.json       # 长期记忆检索基准数据集
│   └── tests/                  # pytest 单元测试与 API/HITL 集成测试（30 tests）
├── frontend/                   # React 18 + TypeScript + Zustand + Vite + Vitest（15 tests）
│   ├── nginx.conf              # 生产 Nginx SPA + SSE 无缓冲反代配置
│   └── src/components/         # 对话区（含 HITL 审批卡）、Trace 胶囊、记忆调试台、LLMOps 看板
├── docs/
│   ├── QUICKSTART.md           # 启动、部署、MCP 与评测完整文档
│   └── eval_report.md          # 最新实测 RAG 评测报告
├── pyproject.toml              # uv 项目与依赖配置（PEP 621 + dependency-groups）
├── uv.lock                     # uv 锁定文件（可复现依赖解析）
├── .python-version             # 固定 Python 3.12
├── docker-compose.yml          # memgraph 统一编排栈（Infra 默认 + full profile 全栈）
├── Dockerfile.backend
├── Dockerfile.frontend
└── .github/workflows/ci.yml    # GitHub Actions CI（ruff + pytest + eval + eslint + build + vitest）
```

---

## License

[MIT License](./LICENSE)
