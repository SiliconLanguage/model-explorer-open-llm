#!/usr/bin/env bash

set -euo pipefail

# Auto-activate the project venv when vllm is not already in PATH
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v vllm &>/dev/null && [[ -f "${SCRIPT_DIR}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/.venv/bin/activate"
fi

CONFIG_PATH="configs/local_vllm_config.yaml"
EXTRA_ARGS=()
CLI_MODEL_NAME=""
CLI_GPU_MEMORY_UTILIZATION=""
CLI_MAX_MODEL_LEN=""
CLI_KV_CACHE_DTYPE=""
CLI_HOST=""
CLI_PORT=""

usage() {
    cat <<'EOF'
Usage:
  ./start_vllm_server.sh [--config PATH] [additional vllm serve args]

Examples:
  ./start_vllm_server.sh --config configs/local_vllm_config.yaml
  ./start_vllm_server.sh --config configs/aws_distributed_config.yaml --port 8001
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            if [[ $# -lt 2 ]]; then
                echo "Error: --config requires a value" >&2
                exit 2
            fi
            CONFIG_PATH="$2"
            shift 2
            ;;
        --model)
            if [[ $# -lt 2 ]]; then
                echo "Error: --model requires a value" >&2
                exit 2
            fi
            CLI_MODEL_NAME="$2"
            shift 2
            ;;
        --gpu-memory-utilization)
            if [[ $# -lt 2 ]]; then
                echo "Error: --gpu-memory-utilization requires a value" >&2
                exit 2
            fi
            CLI_GPU_MEMORY_UTILIZATION="$2"
            shift 2
            ;;
        --max-model-len)
            if [[ $# -lt 2 ]]; then
                echo "Error: --max-model-len requires a value" >&2
                exit 2
            fi
            CLI_MAX_MODEL_LEN="$2"
            shift 2
            ;;
        --kv-cache-dtype)
            if [[ $# -lt 2 ]]; then
                echo "Error: --kv-cache-dtype requires a value" >&2
                exit 2
            fi
            CLI_KV_CACHE_DTYPE="$2"
            shift 2
            ;;
        --host)
            if [[ $# -lt 2 ]]; then
                echo "Error: --host requires a value" >&2
                exit 2
            fi
            CLI_HOST="$2"
            shift 2
            ;;
        --port)
            if [[ $# -lt 2 ]]; then
                echo "Error: --port requires a value" >&2
                exit 2
            fi
            CLI_PORT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "Error: config file not found: $CONFIG_PATH" >&2
    exit 1
fi

eval "$(python3 - "$CONFIG_PATH" <<'PY'
import shlex
import sys

import yaml


config_path = sys.argv[1]
with open(config_path, "r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh) or {}


def nested_get(data, keys, default=None):
    cur = data
    for key in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
        if cur is None:
            return default
    return cur


model_cfg = cfg.get("model", {})
if isinstance(model_cfg, dict):
    model_name = model_cfg.get("name") or model_cfg.get("model")
elif isinstance(model_cfg, str):
    model_name = model_cfg
else:
    model_name = None

values = {
    "MODEL_NAME": model_name or "meta-llama/Llama-3.2-3B-Instruct",
    "GPU_MEMORY_UTILIZATION": nested_get(cfg, ["engine", "gpu_memory_utilization"], 0.85),
    "MAX_MODEL_LEN": nested_get(cfg, ["engine", "max_model_len"], 4096),
    "KV_CACHE_DTYPE": nested_get(cfg, ["kv_cache", "dtype"], "fp8"),
    "HOST": nested_get(cfg, ["serving", "host"], "127.0.0.1"),
    "PORT": nested_get(cfg, ["serving", "port"], 8000),
}

for key, value in values.items():
    print(f"{key}={shlex.quote(str(value))}")
PY
)"

if [[ -n "$CLI_MODEL_NAME" ]]; then
    MODEL_NAME="$CLI_MODEL_NAME"
fi
if [[ -n "$CLI_GPU_MEMORY_UTILIZATION" ]]; then
    GPU_MEMORY_UTILIZATION="$CLI_GPU_MEMORY_UTILIZATION"
fi
if [[ -n "$CLI_MAX_MODEL_LEN" ]]; then
    MAX_MODEL_LEN="$CLI_MAX_MODEL_LEN"
fi
if [[ -n "$CLI_KV_CACHE_DTYPE" ]]; then
    KV_CACHE_DTYPE="$CLI_KV_CACHE_DTYPE"
fi
if [[ -n "$CLI_HOST" ]]; then
    HOST="$CLI_HOST"
fi
if [[ -n "$CLI_PORT" ]]; then
    PORT="$CLI_PORT"
fi

echo "Starting vLLM server..."
echo "Config: $CONFIG_PATH"
echo "Model: $MODEL_NAME"
echo "GPU Memory Utilization: $GPU_MEMORY_UTILIZATION"
echo "Max Model Length: $MAX_MODEL_LEN tokens"
echo "KV Cache DType: $KV_CACHE_DTYPE"
echo "Host: $HOST"
echo "Port: $PORT"
echo ""

vllm serve "$MODEL_NAME" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len "$MAX_MODEL_LEN" \
    --kv-cache-dtype "$KV_CACHE_DTYPE" \
    --host "$HOST" \
    --port "$PORT" \
    "${EXTRA_ARGS[@]}"