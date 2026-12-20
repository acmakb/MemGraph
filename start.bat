@echo off
title MemGraph - Multi-Agent Memory Assistant

echo ============================================
echo    MemGraph - One-Click Local Start
echo ============================================
echo.

cd /d "%~dp0"

if not exist ".env" (
    echo [ERROR] .env not found. Run: copy .env.example .env
    pause
    exit /b 1
)

where docker >nul 2>&1
if %errorlevel% equ 0 (
    echo [1/4] Starting infrastructure stack (PostgreSQL + Redis + Qdrant)...
    docker compose up -d
) else (
    echo [1/4] Docker not found, backend will fall back to local SQLite/in-memory.
)

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Install Python 3.11+
    pause
    exit /b 1
)

where node >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Node.js not found. Install Node.js 18+
    pause
    exit /b 1
)

echo [2/4] Checking Python dependencies...
python -c "import fastapi, langgraph, rank_bm25" >nul 2>&1
if %errorlevel% neq 0 (
    echo       Installing Python dependencies...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install Python dependencies
        pause
        exit /b 1
    )
) else (
    echo       Python dependencies OK
)

echo [3/4] Checking frontend dependencies...
if not exist "frontend\node_modules" (
    echo       Installing frontend dependencies...
    cd /d "%~dp0frontend" && npm install && cd /d "%~dp0"
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install frontend dependencies
        pause
        exit /b 1
    )
) else (
    echo       Frontend dependencies OK
)

echo [4/4] Starting MemGraph Backend (8000) and Frontend (3000)...
start "MemGraph Backend" /d "%~dp0backend" cmd /k python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
start "MemGraph Frontend" /d "%~dp0frontend" cmd /k npm run dev

echo.
echo ============================================
echo    MemGraph Started!
echo    Frontend: http://localhost:3000
echo    Backend:  http://127.0.0.1:8000/docs
echo    Qdrant:   http://localhost:6337/dashboard
echo ============================================
echo.
pause
