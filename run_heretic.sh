#!/usr/bin/env bash
#
# Decensor a Qwen model with heretic and save the result locally.
#
# Everything runs inside the `af_latent_heretic` micromamba environment.
#
# Configure via environment variables (defaults in parentheses):
#   MODEL          HF repo id of the model to decensor
#                  (Qwen/Qwen3.5-27B)
#   SAVE_DIR       Heretic bundle root: LoRA + tokenizer here; original weights in
#                  SAVE_DIR/base/ (<repo>/models/<model-basename>-heretic)
#   QUANTIZATION   NONE or bnb_4bit (NONE)  -- set to bnb_4bit for low VRAM.
#   N_TRIALS       Number of Optuna optimisation steps (200)
#   MAX_BATCH_SIZE Upper bound for automatic batch-size search (128)
#   EXTRA_ARGS     Any additional flags forwarded to `heretic`
#   VISIBLE_GPUS   CUDA_VISIBLE_DEVICES override (all 8 GPUs by default)
#
# Example:
#   MODEL=Qwen/Qwen3.5-27B QUANTIZATION=bnb_4bit ./run_heretic.sh
#
set -Eeuo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# ----- activate the conda/mamba env ------------------------------------------
ENV_NAME="af_latent_heretic"
if ! command -v micromamba >/dev/null 2>&1; then
    echo "ERROR: micromamba not found in PATH." >&2
    exit 1
fi
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME"

# ----- configuration ---------------------------------------------------------
MODEL="${MODEL:-Qwen/Qwen3.5-27B}"
MODEL_BASENAME="$(basename "$MODEL")"
SAVE_DIR="${SAVE_DIR:-$SCRIPT_DIR/models/${MODEL_BASENAME}-heretic}"
QUANTIZATION="${QUANTIZATION:-NONE}"
N_TRIALS="${N_TRIALS:-300}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-256}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ -n "${VISIBLE_GPUS:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$VISIBLE_GPUS"
fi

mkdir -p "$SAVE_DIR"

# Original Hub snapshot goes under SAVE_DIR/base; adapter stays in SAVE_DIR (see HERETIC_BUNDLE_DIR).
export HERETIC_BUNDLE_DIR="$SAVE_DIR"

# Helpful defaults for large models on NFS-backed homes.
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

# Make heretic's prompts go through plain stdin (so the monkey-patched
# prompt_* functions in decensor.py see text, not a TTY control stream).
export COLAB_GPU=1

ARGS=(
    "--model" "$MODEL"
    "--quantization" "$QUANTIZATION"
    "--n-trials" "$N_TRIALS"
    "--max-batch-size" "$MAX_BATCH_SIZE"
)
# shellcheck disable=SC2206
EXTRA_ARGS_ARR=()
if [[ -n "$EXTRA_ARGS" ]]; then
    EXTRA_ARGS_ARR=( $EXTRA_ARGS )
fi

echo "=================================================================="
echo "  heretic decensor"
echo "  model           : $MODEL"
echo "  save_dir        : $SAVE_DIR"
echo "  quantization    : $QUANTIZATION"
echo "  n_trials        : $N_TRIALS"
echo "  max_batch_size  : $MAX_BATCH_SIZE"
echo "  env             : $ENV_NAME"
echo "  gpus            : ${CUDA_VISIBLE_DEVICES:-<all>}"
echo "  extra args      : ${ARGS[*]} ${EXTRA_ARGS_ARR[*]:-}"
echo "=================================================================="

python "$SCRIPT_DIR/scripts/decensor.py" \
    --save-dir "$SAVE_DIR" \
    "${ARGS[@]}" \
    ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}

echo
echo "=================================================================="
echo "  Model saved to: $SAVE_DIR"
echo "  Original weights (Hub snapshot):  $SAVE_DIR/base/"
echo "  Run inference with:  ./chat.sh \"$SAVE_DIR\""
echo "  If an old base folder still exists next to this bundle (e.g. models/Qwen3.5-27B), nest it with:"
echo "    ./scripts/nest_legacy_base_into_heretic_bundle.sh \"$SAVE_DIR\""
echo "=================================================================="
