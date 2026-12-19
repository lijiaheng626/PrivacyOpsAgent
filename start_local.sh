#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"
PID_FILE="$PROJECT_DIR/data/privacyops.pid"
LOG_FILE="$PROJECT_DIR/data/server.out"
PORT="${PRIVACYOPS_PORT:-8877}"

case "${1:-}" in
  --agentops)
    export PRIVACYOPS_USE_AGENTOPS=1
    export PRIVACYOPS_PLANNER=rules  # Keep conversation context local.
    ;;
  --agentops-all)
    export PRIVACYOPS_USE_AGENTOPS=1
    export PRIVACYOPS_PLANNER=llm
    ;;
  "") ;;
  *) echo "用法: bash start_local.sh [--agentops | --agentops-all]" >&2; exit 2 ;;
esac

mkdir -p "$PROJECT_DIR/data" "$PROJECT_DIR/workspaces" "$PROJECT_DIR/benchmarks"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "缺少本地虚拟环境，请先创建 .venv 并安装 requirements.txt。"
  exit 1
fi

# Do not install dependencies or make network requests on every launch.
"$VENV_DIR/bin/python" -c 'import fastapi, uvicorn, multipart, PIL, cv2, numpy, pydantic'

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(tr -dc '0-9' < "$PID_FILE")"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "PrivacyOps Agent 已在运行：http://127.0.0.1:$PORT（未切换模式，切换前请先停止原服务）"
    exit 0
  fi
fi

cd "$PROJECT_DIR"
if [[ "${PRIVACYOPS_USE_AGENTOPS:-}" == 1 ]]; then
  "$VENV_DIR/bin/python" -c 'from app.model_gateway import agentops_key; agentops_key()'
  if [[ "${PRIVACYOPS_PLANNER:-rules}" == "llm" ]]; then
    echo "任务与多 Agent 对话均接入 DeepSeek（虚拟路径脱敏，目标文字与摘要将外发，按请求计费）。"
  else
    echo "图像任务接入 DeepSeek（目标文字和检测摘要将外发，按请求计费）；多 Agent 对话仍使用本地规则。"
  fi
elif [[ "${PRIVACYOPS_PLANNER:-rules}" == "llm" ]]; then
  if [[ -z "${PRIVACYOPS_LLM_API_KEY:-}" || -z "${PRIVACYOPS_LLM_MODEL:-}" ]]; then
    echo "错误：PRIVACYOPS_PLANNER=llm 需要同时设置 PRIVACYOPS_LLM_API_KEY 和 PRIVACYOPS_LLM_MODEL。" >&2
    exit 1
  fi
  echo "已启用自定义 LLM 模式（${PRIVACYOPS_LLM_MODEL}）：任务与多 Agent 对话均调用外部模型（按请求计费）。"
fi
nohup "$VENV_DIR/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" > "$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"

for _ in {1..40}; do
  if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    echo "PrivacyOps Agent 已启动：http://127.0.0.1:$PORT"
    echo "API 文档：http://127.0.0.1:$PORT/docs"
    exit 0
  fi
  sleep 0.25
done

echo "启动失败，请查看：$LOG_FILE"
exit 1
