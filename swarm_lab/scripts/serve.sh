#!/usr/bin/env bash
# Serve an open-weight GGUF on an OpenAI-compatible endpoint (CPU), restarting on a crash.
# Usage: serve.sh <model.gguf> [slots] [ctx_total]
# Defaults fit gpt-oss-20b in about 12.5 GB: repacked weights, 12k tokens per slot, q8 K-cache, no RAM prompt cache.
set -uo pipefail
LLAMA_SERVER="${LLAMA_SERVER:-/home/user/ggml-org/llama.cpp/build/bin/llama-server}"
trap 'kill "${pid:-}" 2>/dev/null; exit 0' TERM INT
while true; do
  "$LLAMA_SERVER" -m "$1" --host 127.0.0.1 --port "${PORT:-8099}" -np "${2:-4}" -c "${3:-49152}" -t "$(nproc)" \
    --jinja --no-webui --cache-ram 0 -ctk q8_0 & pid=$!
  wait "$pid"; echo "server exited $?; restarting"; sleep 2
done
