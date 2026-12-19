#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$PROJECT_DIR/data/privacyops.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "PrivacyOps Agent 当前没有 PID 记录。"
  exit 0
fi

SERVER_PID="$(tr -dc '0-9' < "$PID_FILE")"
if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
  kill "$SERVER_PID"
  for _ in {1..20}; do
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.1
  done
fi
rm -f "$PID_FILE"
echo "PrivacyOps Agent 已停止。"
