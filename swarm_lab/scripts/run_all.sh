#!/usr/bin/env bash
# Pre-registered execution order. Everything resumes: finished runs and reviews are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
FRANK="${FRANK:-/home/user/artidoro/frank}"
until curl -sf http://127.0.0.1:8099/health >/dev/null; do sleep 1; done
python3 scripts/make_matrices.py
python3 - <<'PY'
import json
m = json.load(open("configs/patient_zero.json"))
m["groups"] = m["groups"][:4]
json.dump(m, open("configs/.block1.json", "w"))
PY
python3 experiments/run.py matrix configs/.block1.json --hours 3
python3 experiments/consensus/run.py --frank "$FRANK" --n 60 --out results/consensus/reviews.jsonl
python3 experiments/run.py matrix configs/solo_vs_swarm.json --hours 3
python3 experiments/run.py matrix configs/patient_zero.json --hours "${PZ_HOURS:-2.5}"
