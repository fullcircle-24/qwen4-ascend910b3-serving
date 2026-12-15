#!/usr/bin/env bash
# One TP2 replica. Launch the other with a separate port and device pair.
set -euo pipefail
umask 077

: "${MODEL_PATH:?Set MODEL_PATH to a local Qwen4-35B-A3B W4A8 directory}"
[[ -d "$MODEL_PATH" ]] || { echo "Missing model directory" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18001}"
[[ $PORT =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 63535 )) || exit 2
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
export MASTER_PORT="${MASTER_PORT:-$((PORT+1000))}"
export VLLM_PORT="${VLLM_PORT:-$((PORT+2000))}"

# Separate local caches and short-lived sockets. Run one launcher per port.
cache="${XDG_CACHE_HOME:-$HOME/.cache}/qwen4-reference/$PORT"
export VLLM_CACHE_ROOT="$cache/vllm"
export TRITON_CACHE_DIR="$cache/triton"
export ASCEND_CACHE_PATH="$cache/ascend"
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$ASCEND_CACHE_PATH"
TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/q4-$PORT.XXXXXXXX")
export TMPDIR VLLM_RPC_BASE_PATH="$TMPDIR"

case "${CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}" in
    FULL_AND_PIECEWISE) config=$(cat "${GRAPH_CONFIG:-$ROOT/configs/compilation_v13.json}") ;;
    FULL_DECODE_ONLY) config='{"cudagraph_mode":"FULL_DECODE_ONLY"}' ;;
    *) echo 'Unsupported CUDAGRAPH_MODE' >&2; exit 2 ;;
esac
interval="${GDN_CHECKPOINT_INTERVAL:-64512}"
args=(
    serve "$MODEL_PATH" --served-model-name "${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
    --host "$HOST" --port "$PORT" --quantization ascend
    --tensor-parallel-size 2 --enable-expert-parallel
    --max-model-len "${MAX_MODEL_LEN:-1048576}"
    --max-num-seqs "${MAX_NUM_SEQS:-48}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-9344}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}"
    --enable-chunked-prefill --long-prefill-token-threshold 4608
    --enable-prefix-caching --enable-prompt-tokens-details
    --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
    --compilation-config "$config"
)
if [[ "$interval" != 0 ]]; then
    args+=(--prefix-cache-retention-interval "$interval")
fi
if [[ "${TRUST_REMOTE_CODE:-0}" == 1 ]]; then
    args+=(--trust-remote-code)
fi
exec vllm "${args[@]}"
