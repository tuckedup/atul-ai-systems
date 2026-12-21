#!/usr/bin/env bash
# Serve an open-weight GGUF on an OpenAI-compatible endpoint (CPU). Usage: serve.sh <model.gguf> [slots] [ctx_total]
set -euo pipefail
LLAMA_SERVER="${LLAMA_SERVER:-/home/user/ggml-org/llama.cpp/build/bin/llama-server}"
exec "$LLAMA_SERVER" -m "$1" --host 127.0.0.1 --port "${PORT:-8099}" -np "${2:-4}" -c "${3:-98304}" -t "$(nproc)" --jinja --no-webui
