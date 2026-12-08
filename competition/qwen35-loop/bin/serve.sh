#!/bin/bash
# Serve one model for eval: bin/serve.sh <gpu> <port> <model path or id> <served name> [log tag]
# Same flags for base and looped: bf16, 64k window, thinking on, Qwen3 reasoning parser, prefix caching.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/../qwen35-loop-pi-rl/bin/local_env.sh" >/dev/null
GPU="$1"; PORT="$2"; MODEL="$3"; NAME="$4"; TAG="${5:-$NAME}"  # TAG names logs and pid (replicas share NAME)
LOG="$HERE/logs/vllm-$TAG.log"
CUDA_VISIBLE_DEVICES="$GPU" nohup "$HERE/../qwen35-loop-pi-rl/.venv-vllm/bin/vllm" serve "$MODEL" \
    --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-65536}" \
    --reasoning-parser qwen3 --enable-prefix-caching --max-num-seqs 128 --gpu-memory-utilization 0.90 \
    --default-chat-template-kwargs '{"enable_thinking": true}' > "$LOG" 2>&1 &
echo $! > "$HERE/logs/vllm-$TAG.pid"
until curl -sf -o /dev/null "http://127.0.0.1:$PORT/v1/models"; do
    kill -0 "$(cat "$HERE/logs/vllm-$TAG.pid")" 2>/dev/null || { echo "vLLM exited; tail of $LOG:"; tail -30 "$LOG"; exit 1; }
    sleep 5
done
echo "SERVED $NAME on :$PORT"
