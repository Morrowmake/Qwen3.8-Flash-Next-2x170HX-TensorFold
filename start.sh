#!/usr/bin/env bash
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Serve Qwen3.8-Flash-Next (FITQ 3.90 bpw) with TensorFold 1.3.7 in Docker on 2x CMP 170HX
# (2x 64 GB, --tp 2 --vision): runs scripts/prepare.sh when the image or checkpoint check is not
# current, launches both TP=2 ranks inside one container with DFlash2 speculative decoding and
# dynamic per-request KV ledger, waits until /health answers, then runs a live chat smoke test.
# Stop it with ./stop.sh.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                                 # --tp 2 --vision, 16 parallel, 256K window, DFlash2, 8 GiB prompt cache
#   ./start.sh restart                         # stop, then start again (new args validated before stopping)
#   PROMPT_CACHE_GIB=auto ./start.sh restart   # scale host prompt cache per rank from available RAM (8..64 GiB/rank)
#   PROMPT_CACHE_GIB=0 ./start.sh restart      # cold-prefill benchmarking (zero host-RAM prompt-cache copies)
#   VISION=0 ./start.sh restart                # text-only (skip vision tower)
#   DRAFTS=0 ./start.sh restart                # disable drafting (--no-drafts)
#   DRY_RUN=1 ./start.sh                       # print the docker command and exit
# Extra arguments go to tensorfold-native serve after the defaults, so they win.
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving  CONTEXT, PARALLEL, MAX_TOKENS, KV_DTYPE (bf16), THINKING, REASONING_EFFORT, DRAFTS,
#            VISION, VISION_URLS, PROMPT_CACHE_GIB (GiB | auto | 0), TEMPERATURE, TOP_P, TOP_K, SERVED_NAME, HOST, PORT, MASTER_PORT
#   files    MODEL_DIR, DRAFTER_DIR, KERNEL_CACHE, STATE_DIR
#   image    IMAGE, TF_REPO, TF_REF, SM, ZIG_CPU, ZIG_VERSION, CONTAINER_NAME
#   setup    PREPARE (auto | 1 | 0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1, CUDA_DEVICE_ORDER, MEM_NEED_PER_GPU_GIB, MEM_CHECK=0
#   engine   TENSORFOLD_*, TF_INKLING2_*, TF_FLASHNEXT_*, TF_FITQ_*, TF_QMMF_*, TF_REASONING_*,
#            TF_TOOL_CALL_* pass into the container (TENSORFOLD_API_KEY by name only)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage; exit 0; }; done

[[ "$GPU_IDS" =~ ^[0-9]+,[0-9]+$ ]] || die "GPU_IDS must be two comma-separated GPU indices (e.g. 0,1), not $GPU_IDS"
IFS=',' read -r GPU0 GPU1 <<< "$GPU_IDS"
[[ "$GPU0" != "$GPU1" ]] || die "GPU_IDS must name two distinct GPUs, not $GPU_IDS"
[[ "$TP" == 2 ]] || die "qwen38-flash-next-2x170hx requires TP=2, not $TP"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT is a token count up to 1048576, not $CONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS is a token count, not $MAX_TOKENS"
for v in THINKING DRAFTS VISION VISION_URLS; do [[ "${!v}" =~ ^[01]$ ]] || die "$v is 0 or 1, not ${!v}"; done
[[ "$KV_DTYPE" == bf16 ]] || die "KV_DTYPE must be bf16 for --tp 2 Qwen3.8-Flash-Next, not $KV_DTYPE"
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(none|minimal|low|medium|high|xhigh|max|0(\.[0-9]+)?)$ ]] ||
  die "REASONING_EFFORT is none, minimal, low, medium, high, xhigh, max or a number in [0, 0.99], not $REASONING_EFFORT"
[[ -z "$PROMPT_CACHE_GIB" || "$PROMPT_CACHE_GIB" == auto || "$PROMPT_CACHE_GIB" =~ ^[0-9]+$ ]] ||
  die "PROMPT_CACHE_GIB must be a whole number of GiB, 0, or auto, not $PROMPT_CACHE_GIB"
if [[ "$PROMPT_CACHE_GIB" == auto ]]; then
  # Reserve ~52 GiB for the host n-gram table + HOST_MEM_FLOOR_GIB + 16 GiB OS headroom.
  # --prompt-cache-gib is per rank in TP=2, so allocate at most half the spare RAM across both ranks (8..64 GiB/rank).
  _host_avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  _spare_gb=$(( _host_avail_gb - 52 - HOST_MEM_FLOOR_GIB - 16 ))
  if (( _spare_gb <= 32 )); then
    PROMPT_CACHE_GIB=8
  else
    PROMPT_CACHE_GIB=$(( _spare_gb / (2 * TP) ))
    (( PROMPT_CACHE_GIB > 64 )) && PROMPT_CACHE_GIB=64
  fi
  unset _host_avail_gb _spare_gb
fi
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(--context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
[[ -z "$TEMPERATURE" ]] || SERVE_ARGS+=(--temperature "$TEMPERATURE")
[[ -z "$TOP_P" ]] || SERVE_ARGS+=(--top-p "$TOP_P")
[[ -z "$TOP_K" ]] || SERVE_ARGS+=(--top-k "$TOP_K")
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
if [[ "$DRAFTS" == 1 ]]; then SERVE_ARGS+=(--drafter "$DRAFTER_MOUNT"); else SERVE_ARGS+=(--no-drafts); fi
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision)
  [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  [[ -z "$VISION_MAX_IMAGES" ]] || SERVE_ARGS+=(--vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$VISION_IMAGE_TOKENS" ]] || SERVE_ARGS+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
fi
[[ -z "$PROMPT_CACHE_GIB" ]] || SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
USER_ARGS=("$@")

arg_value() {
  local flag=$1 value="" i
  local -a all=("${SERVE_ARGS[@]}" "${USER_ARGS[@]}")
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  FITQ TensorFold Start Script (%s)%s\n' "$M" "$GPU_LABEL" "$R"
printf '%s  %s · GPUs %s (sm_%s, --tp %s) · %s at once · %s-token window · %s KV · vision %s · drafts %s · port %s%s\n\n' \
  "$D" "$MODEL_LABEL" "$GPU_IDS" "$SM" "$TP" "$(arg_value --parallel)" "$(arg_value --context)" "$KV_DTYPE" \
  "$( [[ "$VISION" == 1 ]] && echo on || echo off )" "$(drafts_label)" "$PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and checkpoint"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (patches $(image_hash)) and $MODEL_DIR"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }
have_image=1
docker image inspect "$IMAGE" >/dev/null 2>&1 || { have_image=0; missing "image $IMAGE missing: $why build it"; }
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
fi
KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)
[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/$MODEL_FILE" ]] ||
  missing "$MODEL_DIR holds no FITQ checkpoint (config.json, $MODEL_FILE): scripts/fetch.sh or set MODEL_DIR"
DRAFT_MOUNT=()
if [[ "$DRAFTS" == 1 ]]; then
  [[ -f "$DRAFTER_DIR/config.json" && -f "$DRAFTER_DIR/$DRAFTER_FILE" ]] ||
    missing "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_FILE): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTS=0"
  DRAFT_MOUNT=(-v "$DRAFTER_DIR":"$DRAFTER_MOUNT":ro)
fi

step 2 "Checks: arguments, previous server, ports, memory"
if (( have_image )); then
  code=0
  docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" \
    --tp "$TP" --rank 0 --master 127.0.0.1 --master-port "$MASTER_PORT" \
    "${SERVE_ARGS[@]}" "${USER_ARGS[@]}" \
    >/dev/null 2>"$STATE_DIR/args.err" || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then warn "DRY_RUN: tensorfold-native rejects these arguments: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else cat "$STATE_DIR/args.err" >&2; die "tensorfold-native serve rejects these arguments; nothing was changed"; fi
  fi
fi
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
for pcheck in "$PORT" "$MASTER_PORT"; do
  if ss -ltn "sport = :$pcheck" 2>/dev/null | grep -q LISTEN; then
    if (( DRY )); then log "DRY_RUN: port $pcheck is in use"
    else die "port $pcheck is already in use: $(ss -ltnp "sport = :$pcheck" 2>/dev/null | tail -n +2)"; fi
  fi
done
host_avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
min_avail_gb=999999
gpu_summary=""
for gid in "$GPU0" "$GPU1"; do
  gfree_mib=$(nvidia-smi -i "$gid" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
  [[ -n "$gfree_mib" ]] || die "cannot query free VRAM on GPU $gid via nvidia-smi"
  gfree_gb=$(( gfree_mib / 1024 ))
  (( gfree_gb < min_avail_gb )) && min_avail_gb=$gfree_gb
  gpu_summary+="GPU $gid: ${gfree_gb} GiB free; "
  if (( gfree_gb < MEM_NEED_PER_GPU_GIB )); then
    msg="GPU $gid has only ${gfree_gb} GiB VRAM free; --tp 2 needs ~${MEM_NEED_PER_GPU_GIB} GiB/GPU"
    if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
  fi
done
log "Arguments OK, ports $PORT/$MASTER_PORT free, ${gpu_summary}host ${host_avail_gb} GiB free"

ENV_ARGS=()
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF_INKLING2|TF_FLASHNEXT|TF_FITQ|TF_QMMF|TF_REASONING|TF_TOOL_CALL)_[A-Z0-9_]+=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 3 "Launch: container $CONTAINER_NAME (GPUs $GPU_IDS, --tp $TP)"
log "tf-tp2-serve $MODEL_MOUNT --name $SERVED_NAME --host $HOST --port $PORT ${SERVE_ARGS[*]} ${USER_ARGS[*]}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus "\"device=${GPU_IDS}\"" --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          -e "CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
          -e "TF_TP=$TP" -e "TF_MASTER_PORT=$MASTER_PORT"
          ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ${KEY_ARGS[@]+"${KEY_ARGS[@]}"}
          -v "$MODEL_DIR":"$MODEL_MOUNT":ro
          ${DRAFT_MOUNT[@]+"${DRAFT_MOUNT[@]}"}
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          tf-tp2-serve "$MODEL_MOUNT" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~${WEIGHTS_GIB} GiB/GPU + host n-gram table and $(drafts_label) drafter"
NOISE='^\s*$|^=+$|^NVIDIA Release|Copyright|All rights reserved|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
loaded_gib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%.1f", s / 1024 }'
}
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < HOST_MEM_FLOOR_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB host memory left while loading (HOST_MEM_FLOOR_GIB $HOST_MEM_FLOOR_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    g0free=$(nvidia-smi -i "$GPU0" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%.1f", $1 / 1024}')
    g1free=$(nvidia-smi -i "$GPU1" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%.1f", $1 / 1024}')
    printf '  %s⋯ %ss elapsed, %s GiB total VRAM used (GPU %s: %s GiB free, GPU %s: %s GiB free, host: %s GiB free)%s\n' \
      "$D" "$((SECONDS - start))" "$(loaded_gib)" "$GPU0" "${g0free:-?}" "$GPU1" "${g1free:-?}" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Server answered after ${LOADED_S}s"

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$SERVED_NAME")
body="{\"model\": \"$SERVED\", \"max_tokens\": 256, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(curl -s --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); m = r["choices"][0]["message"]; c = (m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print(repr(c[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
[[ -n "$IP" ]] || IP=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '/src/ {for (i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}' || true)
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<host-address>}:$PORT/v1   (model: $SERVED)
    GPUs     GPUs $GPU_IDS ($GPU_LABEL, sm_$SM, --tp $TP) · min ${min_avail_gb} GiB VRAM/GPU was free
    Loaded   in ${LOADED_S}s
    Model    $MODEL_DIR ($QUANT_LABEL)
    Window   $(arg_value --context) tokens · $(arg_value --parallel) at once · $KV_DTYPE KV · vision $( [[ "$VISION" == 1 ]] && echo on || echo off ) · drafts $(drafts_label)
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
