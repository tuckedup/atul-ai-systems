#!/usr/bin/env bash
# Pre-registered order under one hard compute cap. Everything resumes: finished runs and reviews are skipped.
#   CAP_START  epoch second when model time started counting (default: now)
#   CAP_HOURS  total model hours allowed (default: 6)
# A run is started only if a typical run (RUN_MIN minutes) still fits, so an incomplete block stays visibly incomplete.
set -uo pipefail
cd "$(dirname "$0")/.."
FRANK="${FRANK:-$HOME/.cache/swarmlab/frank}"
MODELS="${MODELS:-$HOME/.cache/swarmlab/models}"
RUN_MIN="${RUN_MIN:-27}"
end=$(( ${CAP_START:-$(date +%s)} + $(python3 -c "print(int(3600*float('${CAP_HOURS:-6}')))") ))
server=""
serve() {      # replace our own server; both models do not fit in memory together
  [ -n "$server" ] && kill "$server" 2>/dev/null && wait "$server" 2>/dev/null
  until ! curl -sf http://127.0.0.1:8099/health >/dev/null; do sleep 1; done
  scripts/serve.sh "$MODELS/$1" >> .work/server.log 2>&1 & server=$!
  until curl -sf http://127.0.0.1:8099/health >/dev/null; do sleep 1; done
}
trap '[ -n "$server" ] && kill "$server"' EXIT
hours() { python3 -c "import time; print(max(0.0, ($end - time.time())/3600 - $RUN_MIN/60))"; }
stage() { echo "[$(date -u +%H:%M:%S)] $*"; }

mkdir -p .work
stage "cap ends $(date -u -d "@$end" +%H:%M:%S) UTC"
serve gpt-oss-20B-MXFP4.gguf
stage "patient zero, block 1"
python3 scripts/make_matrices.py
python3 - <<'PY'
import json
m = json.load(open("configs/patient_zero.json"))
m["groups"] = m["groups"][:4]
json.dump(m, open("configs/.block1.json", "w"))
PY
python3 experiments/run.py matrix configs/.block1.json --hours "$(hours)"
stage "consensus, first model"
python3 experiments/consensus/run.py --frank "$FRANK" --n 60 --out results/consensus/reviews.jsonl
stage "consensus, second model"
serve qwen3.5-9b-q4_K_M.gguf
python3 experiments/consensus/run.py --frank "$FRANK" --n 60 --roles qwen --model qwen3.5-9b --extra '{"chat_template_kwargs":{"enable_thinking":false}}' \
  --out results/consensus/reviews_qwen.jsonl
serve gpt-oss-20B-MXFP4.gguf
stage "solo versus swarm"
RUN_MIN=40
python3 experiments/run.py matrix configs/solo_vs_swarm.json --hours "$(hours)"
stage "patient zero, blocks 2 and 3"
RUN_MIN=27
python3 experiments/run.py matrix configs/patient_zero.json --hours "$(hours)"
stage "queue finished"
