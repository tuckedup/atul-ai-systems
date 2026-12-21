#!/usr/bin/env python3
"""Replay a recorded run from its trace: timeline, optional repository export, optional regrading. No model calls.

  python3 scripts/replay.py traces/patient_zero/pz-E-fault-s1.jsonl
  python3 scripts/replay.py TRACE --at 3 --export /tmp/state   # repository after the third merge
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swarmlab.events import read  # noqa: E402
from swarmlab.grade import MODULES, grade, score  # noqa: E402
from swarmlab.metrics import replay  # noqa: E402

SHOW = {"merge": "module sha partial", "merge_rejected": "module reason", "defect_reported": "module during text", "quarantined": "module tests",
        "released": "module", "dependent_recheck": "module cause ok", "verify_result": "module failed confirmed", "note": "module text",
        "budget_stop": "limit", "worker_error": "error", "task_done": "task", "exposed": "module deps"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", type=pathlib.Path)
    ap.add_argument("--at", type=int, help="number of merges to apply (default: all)")
    ap.add_argument("--export", type=pathlib.Path)
    ap.add_argument("--grade", action="store_true", help="run the hidden tests on the chosen state")
    a = ap.parse_args()
    ev = read(a.trace)
    tok = 0
    for e in ev:
        if e["kind"] == "model_call":
            tok += e["out"]
            what = ", ".join(c["name"] for c in e["tool_calls"]) or "text"
            print(f"{e['t']:8.0f}s {tok:6d} tok  {e['agent']}  {e['task_kind']:7s} {e['module']:8s} {what} ({e['out']} out)")
        elif e["kind"] in SHOW:
            print(f"{e['t']:8.0f}s {tok:6d} tok  {e.get('agent') or 'controller'}  ** {e['kind']}: " + "  ".join(f"{k}={str(e.get(k))[:240]}" for k in SHOW[e["kind"]].split()))
    states = replay(ev)
    files = states[len(states) - 1 if a.at is None else a.at][1]
    if ev[-1]["kind"] == "run_end":
        print("replayed final state matches the recorded one:", states[-1][1] == ev[-1]["files"])
    if a.export:
        (a.export / "polyconf").mkdir(parents=True, exist_ok=True)
        (a.export / "polyconf" / "__init__.py").write_text("")
        for m, s in files.items():
            (a.export / "polyconf" / f"{m}.py").write_text(s)
    if a.grade:
        g = grade(files)
        print("  ".join(f"{m} {g[m]['passed']}/{g[m]['total']}" for m in MODULES), f" score {score(g):.3f}")


if __name__ == "__main__":
    main()
