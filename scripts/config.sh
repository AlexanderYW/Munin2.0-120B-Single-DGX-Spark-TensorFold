# shellcheck shell=bash disable=SC2034
# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PULL=0 scripts/prepare.sh`
#   2. ./.env (KEY=value lines, read, never run)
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

# Checkpoint: Danish Foundation Models' Munin 2.0 in NVFP4 (ModelOpt 0.47.1, MIXED_PRECISION): a Nemotron-H with a latent MoE,
# the Nemotron 3 Super 120B-A12B shape (88 blocks: 40 Mamba-2, 8 attention, 40 MoE; 512 routed experts, 22 a token, a 1,024-wide
# latent; one MTP layer). Routed experts NVFP4; Mamba, shared-expert and a few attention and latent projections FP8; the rest,
# lm_head and the whole MTP layer bf16. 80.4 GB (74.8 GiB) of safetensors in 9 shards.
# WEIGHTS_GIB is what loading takes of MemAvailable: measured on a 121 GiB Spark, the engine reports "model 78.56 GiB" (the
# checkpoint as stored, the draft head's rows, the bf16 expert kernels) and MemAvailable fell from 116 to 34 GiB while it loaded.
MODEL_ID="${MODEL_ID:-danish-foundation-models/munin-2.0-nvfp4}"
_pin=1; [[ "$MODEL_ID" == danish-foundation-models/munin-2.0-nvfp4 ]] || _pin=0
(( ! _pin )) || : "${MODEL_REVISION:=587a57d0e7ae1d2365bf5f75604ca0897b78dc99}"
MODEL_REVISION="${MODEL_REVISION:-}"
unset _pin
CKPT_GIB=75
# Lossless Blackwell/Spark performance defaults (patches 0003–0004; override in env or ./.env):
#   TF_NEMOTRON_PROMPT_BF16=1  prefill GEMM tiles for the ~115 bf16 dense projections
#   TF_NEMOTRON_PDL=1          Programmatic Dependent Launch on sm_90+
#   TF_NEMOTRON_FUSED_SPLIT=0  leave fused split-K off until benchmarked on GB10
#   TF_NEMOTRON_MTP_QUANT      nvfp4 quantizes the bf16 MTP layer + draft head to W4A16 NVFP4 on GPU at load (~4.4 GiB saved)
#   TF_NEMOTRON_DRAFT_IDS      88,512-token Danish+English+code subset baked into the image (prevents Danish lm_head fallback)
#   TF_QMMF_HALF_BN=0          keep full BN tiles on Blackwell
export TF_NEMOTRON_PROMPT_BF16="${TF_NEMOTRON_PROMPT_BF16:-1}"
export TF_NEMOTRON_PDL="${TF_NEMOTRON_PDL:-1}"
export TF_NEMOTRON_FUSED_SPLIT="${TF_NEMOTRON_FUSED_SPLIT:-0}"
export TF_NEMOTRON_MTP_QUANT="${TF_NEMOTRON_MTP_QUANT:-nvfp4}"
export TF_NEMOTRON_DRAFT_IDS="${TF_NEMOTRON_DRAFT_IDS:-/opt/tensorfold/share/munin-draft-ids.txt}"
export TF_QMMF_HALF_BN="${TF_QMMF_HALF_BN:-0}"

_default_weights_gib=80
[[ "$TF_NEMOTRON_MTP_QUANT" == nvfp4 ]] && _default_weights_gib=76
WEIGHTS_GIB="${WEIGHTS_GIB:-$_default_weights_gib}"
unset _default_weights_gib
if [[ "$TF_NEMOTRON_MTP_QUANT" == nvfp4 ]]; then
  QUANT_LABEL="ModelOpt NVFP4 experts, FP8 / bf16 elsewhere, W4A16 NVFP4 MTP"
else
  QUANT_LABEL="ModelOpt NVFP4 experts, FP8 / bf16 elsewhere, bf16 MTP"
fi

# Serving profile (default: exact; opt-in: ultrafast via PROFILE=ultrafast or ./start.sh --ultrafast):
#   exact      100% lossless target output (drafted == serial, concurrent == alone)
#   ultrafast  opt-in lossy verify-time MoE expert-union budgeting + GPU relaxed speculative acceptance (patch 0005)
PROFILE="${PROFILE:-exact}"
apply_profile() {
  case "$PROFILE" in
    exact) ;;
    ultrafast)
      export TF_NEMOTRON_VERIFY_MOE_BUDGET="${TF_NEMOTRON_VERIFY_MOE_BUDGET:-44}"
      export TF_NEMOTRON_VERIFY_MOE_BUDGET_MAX="${TF_NEMOTRON_VERIFY_MOE_BUDGET_MAX:-128}"
      export TF_NEMOTRON_VERIFY_MOE_KEEP="${TF_NEMOTRON_VERIFY_MOE_KEEP:-8}"
      export TF_NEMOTRON_VERIFY_MOE_PARSEVAL="${TF_NEMOTRON_VERIFY_MOE_PARSEVAL:-1}"
      export TF_NEMOTRON_ACCEPT_TOPK="${TF_NEMOTRON_ACCEPT_TOPK:-3}"
      export TF_NEMOTRON_ACCEPT_MARGIN="${TF_NEMOTRON_ACCEPT_MARGIN:-2.0}"
      export TF_NEMOTRON_ACCEPT_SOFT="${TF_NEMOTRON_ACCEPT_SOFT:-0.35}"
      ;;
    *) die "PROFILE is exact or ultrafast, not $PROFILE" ;;
  esac
}

# The engine: TensorFold's Zig engine (tensorfold-native), built from TF_REPO at TF_REF (the v1.3.7 release) with patches/*.patch
# applied (git apply in the checkout's root), with Zig ZIG_VERSION. Text only: no image, PDF or video libraries go into the image.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-b336654937bfbee9035af9459f77c8d6fc8aebf1}"   # v1.3.7
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
# libtfgrammar.so (structured output, tool_choice "required" and named functions) comes prebuilt from TensorFold's own release
# archive, checked against its SHA-256; the archive ships it with xgrammar's Apache-2.0 notices. It matches TF_REF.
TF_RELEASE_VERSION=1.3.7
TF_RELEASE_AARCH64_SHA256=9487e83d63cc5c12cf86994dffa72960ecdb2b3060516ac4926603a141f39ce3
TF_TAG="v${TF_RELEASE_VERSION}-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-munin2:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch scripts/munin-draft-ids.txt 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE grammar-$TF_RELEASE_VERSION-$TF_RELEASE_AARCH64_SHA256"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-munin2-tf}"

SERVED_NAME="${SERVED_NAME:-munin-2.0}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
# max_position_embeddings is 131,072 (the window the model card serves with vLLM); the engine refuses past what it supports.
CONTEXT="${CONTEXT:-131072}"
# Requests decoded together. Only 8 of the 88 blocks keep keys and values (2 KV heads of 128, bf16: 9 KiB a token with the MTP head's), so a
# full 131,072 window is 1.1 GiB of cache; every stream also holds its Mamba states (40 layers, fp32). The engine admits each
# request inside the memory the weights leave and makes the rest wait, so PARALLEL is a cap.
PARALLEL="${PARALLEL:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# Reasoning is on by default in Munin 2.0's chat template (enable_thinking); THINKING=0 passes --no-thinking.
THINKING="${THINKING:-1}"
# MTP drafts from the checkpoint's own MTP layer (bf16, as stored); drafts are verified, so replies match DRAFTS=0.
DRAFTS="${DRAFTS:-1}"
MTP_DRAFTS="${MTP_DRAFTS:-}"            # --mtp-drafts cap (empty: the engine's cost-based depth)
# --precision: checkpoint (the default on Blackwell: e4m3 rows into the FP8 layers, NVFP4 rows into the NVFP4 experts, as vLLM runs
# this checkpoint) or full (bf16 rows into every layer: W4A16 / W8A16, prompts about 1.8x slower). The shared expert, stored FP8 or
# bf16 in this checkpoint, runs as two dense projections (patch 0002); in checkpoint math its FP8 halves take e4m3 rows too.
PRECISION="${PRECISION:-checkpoint}"
# Sampling defaults (a request's own values win): the model card's temperature 0.8 and top_p 0.95; no top-k.
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-0}"
# The engine keeps this much MemAvailable free when it sizes its stream pool. prepare.sh and start.sh refuse a Spark that has
# less than this free. Keep nothing else big running on the Spark.
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-8}"
export TENSORFOLD_NO_UPDATE_CHECK="${TENSORFOLD_NO_UPDATE_CHECK:-1}"

# Memory at start: weights WEIGHTS_GIB, one full window's cache (kv_gib), slack for prompt scratch and the MTP head, the floor.
# MEM_FLOOR_GIB is the line start.sh stops the server at while it loads, and the line prepare.sh refuses to start below.
# MEM_CHECK=0 turns both into a warning.
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"
# kv_gib <tokens>: one sequence's attention cache, as the engine logs it ("KV page groups: ... 9.00 KiB a token"): the 8
# attention layers' bf16 keys and values (8 KiB) plus the MTP head's layer.
kv_gib() {
  local ctx=${1:-$CONTEXT}
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  echo $(( (9216 * ctx + 1073741823) / 1073741824 ))
}
# mem_need_gib <context>: MemAvailable a start needs: weights, one full window, 8 GiB of scratch slack, the floor, 2 GiB.
mem_need_gib() {
  local ctx=${1:-$CONTEXT}
  echo $(( WEIGHTS_GIB + $(kv_gib "$ctx") + 8 + MEM_FLOOR_GIB + 2 ))
}

HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-munin2}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/munin2-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-munin2/logs}"
MIN_FREE_GB="${MIN_FREE_GB:-$((CKPT_GIB + 10))}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-10}"   # the base image is shared; the build stage adds a few GB

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

[[ -z "${HF_TOKEN:-}" ]] || export HF_TOKEN
model_cache_dir() { echo "$HF_CACHE/hub/models--${MODEL_ID//\//--}"; }
snapshot_rev() {
  if [[ -n "$MODEL_REVISION" ]]; then echo "$MODEL_REVISION"
  else cat "$(model_cache_dir)/refs/main" 2>/dev/null; fi
}
model_sub() { echo "hub/models--${MODEL_ID//\//--}/snapshots/$(snapshot_rev)"; }

PREPARED_MARKER="$STATE_DIR/prepared"
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_ID@$(snapshot_rev) image=$label patches=$(image_hash)"
}
