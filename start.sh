#!/usr/bin/env bash
set -e

echo "============================================"
echo "   MemGraph - Multi-Agent Memory Assistant"
echo "============================================"
echo

if [ ! -f ".env" ]; then
    echo "[ERROR] .env not found. Run: cp .env.example .env"
    exit 1
fi

if command -v docker &> /dev/null; then
    echo "[1/4] Starting infrastructure stack (PostgreSQL + Redis + Qdrant)..."
    docker compose up -d
else
    echo "[1/4] Docker not found, backend will fall back to local SQLite/in-memory."
fi

if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python 3.11+ required."
    exit 1
fi

if ! command -v node &> /dev/null; then
    echo "[ERROR] Node.js 18+ required."
    exit 1
fi

echo "[2/4] Checking Python dependencies..."
if ! python3 -c "import fastapi, langgraph, rank_bm25" &> /dev/null; then
    pip3 install -r requirements.txt
fi

echo "[3/4] Checking frontend dependencies..."
if [ ! -d "frontend/node_modules" ]; then
    (cd frontend && npm install)
fi

echo "[4/4] Starting MemGraph Backend (8000) and Frontend (3000)..."
(cd backend && python3 -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload) &
BACKEND_PID=$!
(cd frontend && npm run dev) &
FRONTEND_PID=$!

echo
echo "============================================"
echo "   MemGraph Started!"
echo "   Frontend: http://localhost:3000"
echo "   Backend:  http://127.0.0.1:8000/docs"
echo "============================================"
echo

cleanup() {
    echo "Stopping MemGraph services..."
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM

wait
