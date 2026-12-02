#!/usr/bin/env bash
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Stop the --tp 2 server started by ./start.sh and remove its container, freeing both GPUs.
# Gives STOP_TIMEOUT seconds (default 30) for clean SIGTERM shutdown of both ranks.
# Usage: ./stop.sh      Env: CONTAINER_NAME, PORT (see scripts/config.sh), STOP_TIMEOUT
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "No container named $CONTAINER_NAME: nothing to stop"
  exit 0
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" == true ]]; then
  api_host="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && api_host=127.0.0.1
  [[ "$api_host" == *:* ]] && api_host="[$api_host]"
  busy=$(curl -s --max-time 3 "http://$api_host:$PORT/health" 2>/dev/null |
         python3 -c 'import json,sys; h=json.load(sys.stdin); n=h.get("running", h.get("requests_running", 0)); print(n if type(n) is int and n >= 0 else 0)' 2>/dev/null || echo 0)
  [[ "$busy" =~ ^[0-9]+$ ]] || busy=0
  (( busy == 0 )) || warn "$busy request(s) still running will be cut off"
  log "Stopping $CONTAINER_NAME (up to ${STOP_TIMEOUT:-30}s)"
  docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null
fi
docker rm -f "$CONTAINER_NAME" >/dev/null
log "Stopped and removed $CONTAINER_NAME; both GPUs' memory is free again"
