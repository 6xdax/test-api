#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

STREAMLIT_HOST="${STREAMLIT_HOST:-0.0.0.0}"
STREAMLIT_PORT="${STREAMLIT_PORT:-8501}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8002}"

cleanup() {
  if [[ -n "${STREAMLIT_PID:-}" ]] && kill -0 "$STREAMLIT_PID" 2>/dev/null; then
    kill "$STREAMLIT_PID" 2>/dev/null || true
  fi
  if [[ -n "${API_PID:-}" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill "$API_PID" 2>/dev/null || true
  fi
}

trap cleanup INT TERM EXIT

echo "[start_all] Starting FastAPI on ${API_HOST}:${API_PORT} ..."
uv run uvicorn api_server:app --host "$API_HOST" --port "$API_PORT" --reload &
API_PID=$!

echo "[start_all] Starting Streamlit on ${STREAMLIT_HOST}:${STREAMLIT_PORT} ..."
uv run streamlit run app.py --server.address "$STREAMLIT_HOST" --server.port "$STREAMLIT_PORT" &
STREAMLIT_PID=$!

echo "[start_all] Streamlit: http://${STREAMLIT_HOST}:${STREAMLIT_PORT}"
echo "[start_all] FastAPI health: http://${API_HOST}:${API_PORT}/health"
echo "[start_all] Press Ctrl+C to stop both services."

set +e
wait -n "$API_PID" "$STREAMLIT_PID"
EXIT_CODE=$?
set -e

echo "[start_all] One process exited, stopping the other..."
cleanup
exit "$EXIT_CODE"