#!/usr/bin/env bash
#
# Start an interactive console chat with a locally-saved model.
#
# Usage:
#   ./chat.sh                         # uses default save path from run_heretic.sh
#   ./chat.sh /path/to/model-dir      # explicit path
#   ./chat.sh --original              # load original (base) model, ignoring LoRA adapter
#   ./chat.sh --original /path/to/dir # combine with explicit path
#   ./chat.sh --thinking              # Qwen3.5+: long chain-of-thought (off by default)
#   MODEL_DIR=/path ./chat.sh         # via env var
#
# Extra environment variables:
#   SYSTEM_PROMPT     system prompt to inject
#   MAX_NEW_TOKENS    (512)
#   TEMPERATURE       (0.7)
#   TOP_P             (0.9)
#   DTYPE             bfloat16 | float16 | float32 | auto  (bfloat16)
#   DEVICE_MAP        auto | cuda | cpu | cuda:0           (auto)
#   VISIBLE_GPUS      CUDA_VISIBLE_DEVICES override
#
set -Eeuo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

ENV_NAME="af_latent_heretic"
if ! command -v micromamba >/dev/null 2>&1; then
    echo "ERROR: micromamba not found in PATH." >&2
    exit 1
fi
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME"

DEFAULT_MODEL_DIR="$SCRIPT_DIR/models/Qwen3.5-27B-heretic"

USE_ORIGINAL=0
USE_THINKING=0
MODEL_DIR_ARG=""
for arg in "$@"; do
    case "$arg" in
        --original)
            USE_ORIGINAL=1
            ;;
        --thinking)
            USE_THINKING=1
            ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *)
            MODEL_DIR_ARG="$arg"
            ;;
    esac
done

MODEL_DIR="${MODEL_DIR_ARG:-${MODEL_DIR:-$DEFAULT_MODEL_DIR}}"

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: model directory '$MODEL_DIR' does not exist." >&2
    echo "Run ./run_heretic.sh first, or pass a valid path as the first argument." >&2
    exit 1
fi

if [[ -n "${VISIBLE_GPUS:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$VISIBLE_GPUS"
fi
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-4096}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"

ARGS=(
    "$MODEL_DIR"
    "--max-new-tokens" "$MAX_NEW_TOKENS"
    "--temperature"    "$TEMPERATURE"
    "--top-p"          "$TOP_P"
    "--dtype"          "$DTYPE"
    "--device-map"     "$DEVICE_MAP"
)
if [[ -n "${SYSTEM_PROMPT:-}" ]]; then
    ARGS+=("--system" "$SYSTEM_PROMPT")
fi
if [[ "$USE_ORIGINAL" -eq 1 ]]; then
    ARGS+=("--original")
fi
if [[ "$USE_THINKING" -eq 1 ]]; then
    ARGS+=("--thinking")
fi

if [[ "$USE_ORIGINAL" -eq 1 ]]; then
    MODE_LABEL="original (base model)"
else
    MODE_LABEL="abliterated (with LoRA adapter if present)"
fi
if [[ "$USE_THINKING" -eq 1 ]]; then
    THINK_LABEL="on (--thinking)"
else
    THINK_LABEL="off (Qwen3.5+ default)"
fi

echo "=================================================================="
echo "  local chat"
echo "  mode      : $MODE_LABEL"
echo "  thinking  : $THINK_LABEL"
echo "  model_dir : $MODEL_DIR"
echo "  dtype     : $DTYPE   device_map: $DEVICE_MAP"
echo "  gpus      : ${CUDA_VISIBLE_DEVICES:-<all>}"
echo "=================================================================="

exec python "$SCRIPT_DIR/scripts/chat.py" "${ARGS[@]}"
