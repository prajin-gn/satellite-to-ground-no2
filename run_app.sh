#!/usr/bin/env bash
# run_app.sh - Run both FastAPI backend and Vite frontend concurrently

set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=================================================================="
echo " Starting NO2 Downscaling Dashboard"
echo "=================================================================="

# Function to clean up background processes on exit
cleanup() {
    echo ""
    echo "Stopping NO2 Dashboard services..."
    kill $(jobs -p) 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# 1. Start FastAPI Backend
echo "[1/2] Starting FastAPI backend on http://127.0.0.1:8000..."
cd "$PROJECT_ROOT/backend"
"$PROJECT_ROOT/.venv/bin/uvicorn" app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

# Wait briefly for backend to initialize
sleep 2

# 2. Start Vite Frontend
echo "[2/2] Starting Vue.js frontend on http://localhost:5173..."
cd "$PROJECT_ROOT/frontend"
npm run dev &
FRONTEND_PID=$!

echo "=================================================================="
echo " Dashboard is ready!"
echo "   Frontend: http://localhost:5173"
echo "   API Docs: http://127.0.0.1:8000/docs"
echo " Press Ctrl+C to stop both servers."
echo "=================================================================="

wait
