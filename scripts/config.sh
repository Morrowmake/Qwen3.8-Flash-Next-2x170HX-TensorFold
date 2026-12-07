# shellcheck shell=bash disable=SC2034
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Shared settings for start.sh, stop.sh and scripts/*.sh (2x CMP 170HX, 128 GB, sm_80, --tp 2 --vision).
# A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never executed)
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Model checkpoint (mounted read-only at /models/fn).
MODEL_REPO="${MODEL_REPO:-Morrowmake/Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Qwen3.8-Flash-Next-FITQ-3.90bpw}"
MODEL_LABEL="${MODEL_LABEL:-Qwen3.8-Flash-Next (FITQ 3.90 bpw)}"
MODEL_FILE="${MODEL_FILE:-Qwen3.8-Flash-Next-FITQ-3.90bpw-Morrowmake.fitq}"
MODEL_SHA256="${MODEL_SHA256:-1e9892b513254ac410f16de1d07c23e1172cbbf1b20c77e26601d10d4dfe509e}"
MODEL_MOUNT=/models/fn
MODEL_FETCH="${MODEL_FETCH:-1}"
QUANT_LABEL="FITQ 3.90 bpw (114.09 GB)"
CKPT_GIB=107

# Standalone DFlash2 drafter (mounted read-only at /models/draft).
DRAFTS="${DRAFTS:-1}"
DRAFTER_REPO="${DRAFTER_REPO:-Morrowmake/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake}"
DRAFTER_REV="${DRAFTER_REV:-main}"
DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw}"
DRAFTER_FILE="${DRAFTER_FILE:-Qwen3.8-Flash-Next-DFlash2-FITQ-6.00bpw-Morrowmake.fitq}"
DRAFTER_SHA256="${DRAFTER_SHA256:-d99e81612b4a834f7f9917d9422ef56e6f072104109a881e69ab5cf894f73b1b}"
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"
drafts_label() { if [[ "$DRAFTS" == 1 ]]; then echo DFlash2; else echo off; fi; }

# GPU selection and CUDA architecture (2x CMP 170HX / A100: GA100, sm_80, 2x 64-80 GB HBM2e).
GPU_IDS="${GPU_IDS:-0,1}"
CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
TP="${TP:-2}"
SM="${SM:-80}"
GPU_LABEL="${GPU_LABEL:-2x CMP 170HX}"
ZIG_CPU="${ZIG_CPU:-x86_64_v3}"

# Pinned upstream TensorFold 1.3.7 + patches/*.patch.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-420bd93fbec9b019e5c3b3f3b317e9169892e963}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
HOST_ARCH="$(uname -m)"
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
case "$HOST_ARCH" in
  x86_64|amd64)
    ZIG_ARCH="x86_64"
    ZIG_SHA256="${ZIG_SHA256:-1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026}"
    ;;
  aarch64|arm64)
    ZIG_ARCH="aarch64"
    ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
    ;;
  *) echo "unsupported host architecture: $HOST_ARCH" >&2; exit 1 ;;
esac
CUDA_VERSION="${CUDA_VERSION:-13.3.1}"
UBUNTU="${UBUNTU:-ubuntu24.04}"
BUILD_BASE_IMAGE="${BUILD_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU}}"
RUNTIME_BASE_IMAGE="${RUNTIME_BASE_IMAGE:-nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}}"
IMAGE="${IMAGE:-tensorfold-fitq-vision:${TF_REF:0:7}-sm${SM}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null
    sed -n "/<<'WRAP'/,/^WRAP\$/p" scripts/prepare.sh
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF sm-$SM cpu-$ZIG_CPU zig-$ZIG_VERSION-$ZIG_ARCH-$ZIG_SHA256 $BUILD_BASE_IMAGE $RUNTIME_BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF codecs-jpeg3.1.4.1-webp1.6.0"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-qwen38-flash-next-2x170hx-tf}"

# Serving defaults: --tp 2, dynamic per-request KV ledger (22.34 GiB/card), --vision, 8 GiB prompt cache.
SERVED_NAME="${SERVED_NAME:-qwen38-flash-next}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MASTER_PORT="${MASTER_PORT:-29551}"
CONTEXT="${CONTEXT:-262144}"
PARALLEL="${PARALLEL:-16}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
KV_DTYPE="${KV_DTYPE:-bf16}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
TEMPERATURE="${TEMPERATURE:-}"
TOP_P="${TOP_P:-}"
TOP_K="${TOP_K:-}"
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-8}"

export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-1}"

# Per-GPU VRAM: ~38.2 GiB weights/runtime + 22.34 GiB dynamic per-request KV pool on 64 GB HBM.
WEIGHTS_GIB="${WEIGHTS_GIB:-39}"
MEM_NEED_PER_GPU_GIB="${MEM_NEED_PER_GPU_GIB:-45}"
HOST_MEM_FLOOR_GIB="${HOST_MEM_FLOOR_GIB:-16}"

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-fitq}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/qwen38-flash-next-2x170hx-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-fitq/logs/qwen38-flash-next-2x170hx}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-18}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# Size and mtime of the weight files: a change makes prepare.sh re-verify SHA-256.
weights_stamp() {
  local f out=""
  local -a files=("$MODEL_DIR/$MODEL_FILE")
  [[ "$DRAFTS" == 1 ]] && files+=("$DRAFTER_DIR/$DRAFTER_FILE")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR drafts=$DRAFTS $(weights_stamp)image=$label patches=$(image_hash)"
}
