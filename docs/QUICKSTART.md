# MemGraph 启动与部署指南

本文档提供 **Windows / macOS / Linux** 下的本地开发启动、Docker Compose 一键编排、MCP Server 接入、RAG 评测与 LangSmith 可观测配置说明。

---

## 一、环境要求

- **uv**（Python 包与虚拟环境管理工具，自动管理 Python 3.12 与 `.venv`，无需手动配置 conda/pip）
- **Node.js** 18+（推荐 20 LTS）
- **Docker Desktop**（用于运行 PostgreSQL 15 + Redis 7 + Qdrant；未启动 Docker 时后端自动安全回退到本地 SQLite + 进程内缓存，不影响基础体验）

---

## 二、环境变量配置

在项目根目录复制模板并填写至少一个 LLM API Key：

```powershell
# Windows PowerShell
copy .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

关键配置项说明（`.env`）：

```env
# 1. 对话模型 API Key（至少配置一个）
DEEPSEEK_API_KEY=sk-your-deepseek-key
# OPENAI_API_KEY=sk-your-openai-key
# DASHSCOPE_API_KEY=sk-your-qwen-key

# 2. 语义向量 Embedding API Key（推荐配置，用于 Qdrant 向量召回）
ZHIPU_API_KEY=your-zhipu-key

# 3. 基础设施连接（与 docker-compose.yml 默认端口完全一致）
DATABASE_URL=postgresql://memgraph:memgraph123@localhost:5433/memgraph
REDIS_URL=redis://localhost:6380/0
QDRANT_URL=http://localhost:6337
QDRANT_COLLECTION=memgraph_memory

# 4. 可选：LangSmith 生产链路追踪
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=lsv2_pt_xxx
# LANGSMITH_PROJECT=memgraph-agent

# 5. 可选：访问鉴权
# MEMGRAPH_ACCESS_KEY=your-access-key
# MEMGRAPH_ADMIN_KEY=your-admin-key
```

> 端口已避开常见本地默认端口（PostgreSQL `5433`、Redis `6380`、Qdrant `6337/6338`），避免与其他本地项目冲突。

---

## 三、启动方式（推荐：基础设施 Docker + 前后端本地热重载）

### 1. 一键启动基础设施栈（PostgreSQL + Redis + Qdrant）

```powershell
docker compose up -d
docker compose ps
```

在 **Docker Desktop** 中，三个容器会自动归组在一个名为 **`memgraph`** 的可折叠 Stack 下，后续在 UI 中点一次启动/停止即可同时控制所有基础设施容器。

常用运维命令：

```powershell
# 停止但不删除持久化数据卷
docker compose stop

# 重新启动
docker compose start

# 销毁容器（保留数据卷）
docker compose down

# 彻底重置数据（慎用，会清空数据库和向量库）
docker compose down -v
```

### 2. 启动后端（FastAPI + LangGraph，使用 `uv`）

```powershell
# 自动创建 .venv 并按 uv.lock 精确同步依赖（包含开发工具）
uv sync

# 启动后端（自动使用项目 .venv，无需手动激活环境）
uv run --directory backend uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

验证后端与基础设施连接状态：访问 `http://127.0.0.1:8000/api/health` 或 Swagger 文档 `http://127.0.0.1:8000/docs`。

### 3. 启动前端（React + TypeScript + Vite）

新开一个终端：

```powershell
cd frontend
npm install
npm run dev
```

打开浏览器访问：**`http://localhost:3000`**

> Windows 也可直接双击或运行根目录的 `.\start.bat`（macOS/Linux 运行 `./start.sh`）一键启动全套服务。

---

## 四、全栈 Docker 一键部署（包含前后端容器）

如果你想用 Docker 一次性拉起 **PostgreSQL + Redis + Qdrant + Backend + Frontend(Nginx)** 全部 5 个服务：

```bash
docker compose --profile full up -d --build
```

启动完成后：
- Web 界面：`http://localhost:3000`（Nginx 自动反向代理 `/api/*` 并关闭 SSE 缓冲）
- Backend API：`http://localhost:8000/docs`
- Qdrant Dashboard：`http://localhost:6337/dashboard`

---

## 五、运行 MCP Server（标准化工具协议接入）

MemGraph 通过 `FastMCP` 将长期记忆、用户档案、持久化待办、待审核列表和对话摘要暴露为标准 MCP Tools & Resources，与 FastAPI 后端共享同一套 PostgreSQL + Redis + Qdrant 数据底座：

```powershell
cd E:\myprojects\giftia
uv run python backend/mcp_server.py
```

在支持 MCP 的客户端（如 Claude Desktop / Cursor / Antigravity）中添加 stdio 配置示例：

```json
{
  "mcpServers": {
    "memgraph-memory": {
      "command": "uv",
      "args": ["run", "--directory", "E:/myprojects/giftia", "python", "backend/mcp_server.py"]
    }
  }
}
```

暴露的 MCP 工具列表：
- `search_memory(user_id, query, limit, mode)`
- `add_memory(user_id, content, category, importance)`
- `get_profile(user_id)` / `update_profile(user_id, fields)`
- `create_todo(user_id, content, priority, due_date)` / `list_todos(user_id, status)` / `complete_todo(user_id, todo_id, done)`
- `list_pending_reviews(user_id)`
- `summarize_conversation(user_id, limit)`

---

## 六、运行 RAG 检索消融评测与自动化测试

### 1. 长期记忆 Hybrid RAG 消融评测（40 题 + 10 干扰项）

```powershell
# 离线 BM25 / Hybrid 评测
uv run python backend/eval_memory.py --k 5

# 开启真实 Embedding 对比 BM25 vs Vector vs Hybrid RRF vs Hybrid Rerank
uv run python backend/eval_memory.py --k 5 --with-embeddings --markdown docs/eval_report.md

# 追加 LLM-as-a-Judge（Context Precision / Recall / Faithfulness）
uv run python backend/eval_memory.py --k 5 --with-embeddings --llm-judge --judge-sample 10 --markdown docs/eval_report.md
```

### 2. 前后端代码检查与测试

```powershell
# 后端 Lint + 30 个单元测试
uv run ruff check backend
uv run pytest backend/tests/ -v

# 前端 ESLint + TypeScript 构建 + Vitest 测试
cd frontend && npm run lint && npm run build && npm run test
```
