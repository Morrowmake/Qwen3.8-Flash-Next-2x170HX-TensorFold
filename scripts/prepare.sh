#!/usr/bin/env bash
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Prepare this host (2x CMP 170HX, 128 GB, sm_80) to serve Qwen3.8-Flash-Next (FITQ 3.90 bpw)
# with TensorFold 1.3.7 (--tp 2 --vision) in Docker:
#   1. preflight: host RAM, Docker daemon, NVIDIA driver/GPUs, disk space
#   2. image: pinned TensorFold 1.3.7 (420bd93fbe) + patches/*.patch built with pinned Zig 0.17.0, embedded tp_mailbox.fatbin,
#      libtfgrammar.so (xgrammar v0.2.8), and vision codecs (libjpeg-turbo + libwebp)
#   3. checkpoints: fetch (if missing), validate FITQ magic + config.json + DFlash2 config,
#      and SHA-256 verify (cached by size and mtime in STATE_DIR)
# ./start.sh runs this automatically when needed. Safe to re-run.
# Pass --rebuild to rebuild the Docker image from scratch, --rehash to re-verify SHA-256.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
REHASH=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --rehash) REHASH=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks (GPUs $GPU_IDS, $GPU_LABEL, sm_$SM, TP=$TP, arch $HOST_ARCH)"
[[ "$GPU_IDS" =~ ^[0-9]+,[0-9]+$ ]] || die "GPU_IDS must be two comma-separated GPU indices (e.g. 0,1), not $GPU_IDS"
[[ "$TP" == 2 ]] || die "qwen38-flash-next-2x170hx requires TP=2, not $TP"
IFS=',' read -r _g0 _g1 <<< "$GPU_IDS"
[[ "$_g0" != "$_g1" ]] || die "GPU_IDS must name two distinct GPUs, not $GPU_IDS"

_mem_here=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( _mem_here < HOST_MEM_FLOOR_GIB )); then
  _msg="only ${_mem_here} GiB host MemAvailable (floor is HOST_MEM_FLOOR_GIB=$HOST_MEM_FLOOR_GIB): stop other work first"
  if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$_msg"; else die "$_msg (MEM_CHECK=0 continues anyway)"; fi
fi
(( _mem_here >= 64 )) || warn "only ${_mem_here} GiB host RAM free; Qwen3.8-Flash-Next's host n-gram table recommends >= 64 GiB free host RAM"
log "Host memory: ${_mem_here} GiB MemAvailable (floor $HOST_MEM_FLOOR_GIB)"

command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: is the NVIDIA driver installed?"
for _gid in "$_g0" "$_g1"; do
  if ! _gpu_row=$(nvidia-smi -i "$_gid" --query-gpu=name,memory.total,memory.free,memory.used --format=csv,noheader,nounits 2>/dev/null); then
    die "nvidia-smi cannot query GPU $_gid: check the NVIDIA driver and GPU_IDS"
  fi
  log "GPU $_gid: $_gpu_row MiB (name, total, free, used)"
done
docker info 2>/dev/null | grep -qi nvidia || warn "docker does not list an nvidia runtime; --gpus device=$GPU_IDS may fail"

PATCHES_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
need_img=0; [[ $REBUILD -eq 0 && "$built_hash" == "$PATCHES_HASH" ]] || need_img=$IMAGE_FREE_GB
have=$(free_gb "$DOCKER_ROOT"); have=${have:-0}
(( have >= need_img )) || die "only ${have} GB free under Docker's root ($DOCKER_ROOT); the image needs ~${need_img} GB"
log "Disk: ${have} GB free under Docker's root"

if [[ $REBUILD -eq 1 || "$built_hash" != "$PATCHES_HASH" ]]; then
  log "Building $IMAGE (TensorFold ${TF_REF:0:12}, Zig $ZIG_VERSION ($ZIG_ARCH), sm_$SM, cpu=$ZIG_CPU, patches $PATCHES_HASH)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  mkdir -p "$ctx/patches"
  cp -- patches/*.patch "$ctx/patches/"
  cat <<'WRAP' > "$ctx/tf-tp2-serve"
#!/usr/bin/env bash
set -euo pipefail
MASTER_PORT="${TF_MASTER_PORT:-29551}"
TP="${TF_TP:-2}"
tensorfold-native serve "$@" --device 1 --tp "$TP" --rank 1 --master 127.0.0.1 --master-port "$MASTER_PORT" &
P1=$!
tensorfold-native serve "$@" --device 0 --tp "$TP" --rank 0 --master 127.0.0.1 --master-port "$MASTER_PORT" &
P0=$!
stop_both() {
  kill -TERM "$P0" "$P1" 2>/dev/null || true
  wait "$P0" 2>/dev/null || true
  wait "$P1" 2>/dev/null || true
}
trap 'stop_both; exit 0' TERM INT
set +e
wait -n "$P0" "$P1"
RC=$?
kill -TERM "$P0" "$P1" 2>/dev/null || true
wait "$P0" 2>/dev/null
wait "$P1" 2>/dev/null
exit "$RC"
WRAP
  chmod +x "$ctx/tf-tp2-serve"
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  cat <<'DOCKERFILE' > "$ctx/Dockerfile"
ARG BUILD_BASE_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
ARG RUNTIME_BASE_IMAGE=nvidia/cuda:13.3.1-runtime-ubuntu24.04

FROM ${BUILD_BASE_IMAGE} AS toolchain
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils && \
    rm -rf /var/lib/apt/lists/*

FROM toolchain AS codecs
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake make nasm && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /opt/codecs/lib /opt/codecs/doc && \
    curl -fsSL --retry 3 -o /tmp/libjpeg-turbo.tar.gz "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz" && \
    tar -xzf /tmp/libjpeg-turbo.tar.gz -C /tmp && \
    cmake -S /tmp/libjpeg-turbo-3.1.4.1 -B /tmp/build-jpeg -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON && \
    cmake --build /tmp/build-jpeg --target turbojpeg -j"$(nproc)" && \
    cp -a /tmp/build-jpeg/libturbojpeg.so.0* /opt/codecs/lib/ && \
    cp /tmp/libjpeg-turbo-3.1.4.1/LICENSE.md /opt/codecs/doc/libjpeg-turbo-LICENSE.md && \
    curl -fsSL --retry 3 -o /tmp/libwebp.tar.gz "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz" && \
    tar -xzf /tmp/libwebp.tar.gz -C /tmp && \
    cmake -S /tmp/libwebp-1.6.0 -B /tmp/build-webp -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF && \
    cmake --build /tmp/build-webp --target webpdecoder -j"$(nproc)" && \
    cp -a /tmp/build-webp/libwebpdecoder.so.3* /opt/codecs/lib/ && \
    cp /tmp/libwebp-1.6.0/COPYING /opt/codecs/doc/libwebp-BSD-3-Clause.txt && \
    rm -rf /tmp/libjpeg-turbo* /tmp/build-jpeg /tmp/libwebp* /tmp/build-webp

FROM toolchain AS build
ARG ZIG_VERSION
ARG ZIG_ARCH
ARG ZIG_SHA256
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
COPY patches /opt/tf-patches
RUN cd /tensorfold && \
    for p in $(LC_ALL=C ls /opt/tf-patches/*.patch); do \
      echo "applying $p"; \
      git apply --check "$p" && git apply --whitespace=nowarn "$p" || exit 1; \
    done
ARG SM=80
ARG ZIG_CPU=x86_64_v3
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    cd /tensorfold && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc \
      -Dsm="${SM}" -Dcpu="${ZIG_CPU}" -Doptimize=fast -Dstrip=true --prefix /opt/tensorfold \
      -j"$(nproc)" native && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /tensorfold && /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=fast --prefix /opt/tensorfold -j"$(nproc)" && \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/dlpack-Apache-2.0.txt
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done

FROM ${RUNTIME_BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/lib/ /opt/tensorfold/native/lib/
COPY --from=codecs /opt/codecs/doc/ /opt/tensorfold/share/doc/tensorfold/LICENSES-codecs/
COPY tf-tp2-serve /usr/local/bin/tf-tp2-serve
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    ln -sfn /cache /root/.cache && \
    chmod +x /usr/local/bin/tf-tp2-serve && test -s /usr/local/bin/tf-tp2-serve && \
    tensorfold-native --version
ARG PATCHES_HASH
ARG SM=80
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded tf.sm=${SM} tf.vision=codecs
ENV CUDA_CACHE_PATH=/cache/nv XDG_CACHE_HOME=/cache
WORKDIR /workspace
DOCKERFILE
  if docker buildx version >/dev/null 2>&1; then
    _bk=1
  else
    _bk=0
    log "docker buildx plugin not installed; using classic docker build (DOCKER_BUILDKIT=0)"
    sed -i 's/^RUN --mount=[^ ]* \\$/RUN true \&\& \\/' "$ctx/Dockerfile"
  fi
  # shellcheck disable=SC2086
  DOCKER_BUILDKIT="$_bk" docker build ${DOCKER_BUILD_ARGS:-} "${nocache[@]}" -t "$IMAGE" \
    --build-arg BUILD_BASE_IMAGE="$BUILD_BASE_IMAGE" \
    --build-arg RUNTIME_BASE_IMAGE="$RUNTIME_BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" \
    --build-arg SM="$SM" --build-arg ZIG_CPU="$ZIG_CPU" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_ARCH="$ZIG_ARCH" --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg XGRAMMAR_REPO="$XGRAMMAR_REPO" --build-arg XGRAMMAR_TAG="$XGRAMMAR_TAG" --build-arg XGRAMMAR_REF="$XGRAMMAR_REF" \
    --build-arg PATCHES_HASH="$PATCHES_HASH" \
    -f "$ctx/Dockerfile" "$ctx"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with patches $PATCHES_HASH"
fi
docker run --rm --network none --entrypoint test "$IMAGE" -x /opt/tensorfold/native/bin/tensorfold-native ||
  die "$IMAGE has no tensorfold-native"
docker run --rm --network none --entrypoint test "$IMAGE" -s /usr/local/bin/tf-tp2-serve ||
  die "$IMAGE has no /usr/local/bin/tf-tp2-serve"
log "Image $IMAGE: tensorfold-native, embedded sm_$SM + tp_mailbox kernels, libtfgrammar, vision codecs present"

if [[ "${MODEL_FETCH:-0}" == 1 ]] && ! [[ -s "$MODEL_DIR/$MODEL_FILE" && -s "$MODEL_DIR/config.json" ]]; then
  log "$MODEL_LABEL is not complete in $MODEL_DIR: fetching it (~$CKPT_GIB GiB, resumable)"
  ./scripts/fetch.sh "$MODEL_DIR"
fi
if [[ "$DRAFTS" == 1 && "${DRAFTER_FETCH:-0}" == 1 ]] && ! [[ -s "$DRAFTER_DIR/$DRAFTER_FILE" && -s "$DRAFTER_DIR/config.json" ]]; then
  log "The DFlash2 draft model is not complete in $DRAFTER_DIR: fetching it (~612 MB, resumable)"
  ./scripts/fetch.sh drafter "$DRAFTER_DIR"
fi

log "Verifying checkpoint at $MODEL_DIR ($MODEL_LABEL)"
[[ -d "$MODEL_DIR" ]] || die "MODEL_DIR=$MODEL_DIR is not a directory: point it at the $MODEL_LABEL folder"
CHECK_PY='
import json, os, sys
d, fname = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(d, "config.json")))
mtype = cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type")
if not mtype:
    sys.exit("config.json has no model_type")
fpath = os.path.join(d, fname)
if not os.path.isfile(fpath) or os.path.getsize(fpath) == 0:
    sys.exit("missing or empty %s" % fname)
with open(fpath, "rb") as fh:
    magic = fh.read(4)
if magic != b"FITQ":
    sys.exit("%s magic is %r, expected b\"FITQ\"" % (fname, magic))
print("%s, FITQ (%s, %.2f GiB)" % (mtype, fname, os.path.getsize(fpath) / (1024**3)))'
info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" "$MODEL_FILE" 2>&1) || die "checkpoint at $MODEL_DIR is not ready: $info"
log "Checkpoint OK: $info"

if [[ "$DRAFTS" == 1 ]]; then
  [[ -s "$DRAFTER_DIR/$DRAFTER_FILE" && -s "$DRAFTER_DIR/config.json" ]] ||
    die "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_FILE): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTS=0"
  DCHECK_PY='
import json, os, sys
d, fname = sys.argv[1], sys.argv[2]
c = json.load(open(os.path.join(d, "config.json")))
if not c.get("dflash_config"):
    sys.exit("no dflash_config in drafter config.json")
fpath = os.path.join(d, fname)
with open(fpath, "rb") as fh:
    magic = fh.read(4)
if magic != b"FITQ":
    sys.exit("%s magic is %r, expected b\"FITQ\"" % (fname, magic))'
  dinfo=$(python3 -I -c "$DCHECK_PY" "$DRAFTER_DIR" "$DRAFTER_FILE" 2>&1) || die "DFlash2 drafter check failed: $dinfo"
  log "DFlash2 draft OK: $DRAFTER_DIR ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
fi

stamp=$(weights_stamp)
if [[ $REHASH -eq 0 && "$(cat "$VERIFIED_MARKER" 2>/dev/null)" == "$stamp" ]]; then
  log "SHA-256 already verified for these files (same size and mtime; --rehash checks again)"
else
  log "Hashing $MODEL_FILE (~114 GB)$( [[ "$DRAFTS" == 1 ]] && echo " and $DRAFTER_FILE"); this takes a couple of minutes"
  got=$(sha256sum "$MODEL_DIR/$MODEL_FILE" | cut -d' ' -f1)
  [[ "$got" == "$MODEL_SHA256" ]] || die "$MODEL_FILE SHA-256 is $got, not $MODEL_SHA256 (pinned for $MODEL_LABEL)"
  if [[ "$DRAFTS" == 1 ]]; then
    got=$(sha256sum "$DRAFTER_DIR/$DRAFTER_FILE" | cut -d' ' -f1)
    [[ "$got" == "$DRAFTER_SHA256" ]] || die "$DRAFTER_FILE SHA-256 is $got, not $DRAFTER_SHA256 ($DRAFTER_REPO)"
  fi
  printf '%s' "$stamp" > "$VERIFIED_MARKER"
  log "SHA-256 OK: target ${MODEL_SHA256:0:12}$( [[ "$DRAFTS" == 1 ]] && echo ", DFlash2 ${DRAFTER_SHA256:0:12}")"
fi

prepared_state > "$PREPARED_MARKER"
log "Done. Start the server with ./start.sh (port $PORT)."
