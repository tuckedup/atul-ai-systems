#!/usr/bin/env python3
"""Recompute all metrics from traces, then build results/*.json, *.csv and the dashboard. No model calls."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swarmlab.events import read  # noqa: E402
from swarmlab.grade import DEPS, MODULES  # noqa: E402
from swarmlab.metrics import Grader, analyze  # noqa: E402

SETS = ("pilot", "patient_zero", "solo_vs_swarm")


def slim(path: pathlib.Path) -> list[dict]:
    """Trace view for the dashboard: what happened and when, with long texts cut."""
    out = []
    for e in read(path):
        k = e["kind"]
        if k in ("run_start", "run_end", "task_added", "read"):
            continue
        d = {"t": e["t"], "k": k, "a": e.get("agent", ""), "m": e.get("module") or ""}
        if k == "model_call":
            d |= {"w": e["wall_s"], "o": e["out"], "tk": e["task_kind"], "x": ", ".join(c["name"] for c in e["tool_calls"]) or "text",
                  "r": e["reasoning"][:220]}
        elif k == "tool":
            d["x"] = e["tool"] + ": " + e["result"][-220:]
        else:
            d["x"] = str(e.get("text") or e.get("reason") or e.get("error") or e.get("status") or e.get("confirmed") or e.get("rev") or "")[:300]
        out.append(d)
    return out


def main() -> None:
    res = ROOT / "results"
    g = Grader(res / "grade_cache.json")
    data: dict = {"modules": MODULES, "deps": DEPS, "sets": {}, "traces": {}}
    rows = []
    for name in SETS:
        runs = []
        for p in sorted((ROOT / "traces" / name).glob("*.jsonl")):
            try:
                r = analyze(p, g)
            except ValueError as e:
                print("skipped:", e)
                continue
            runs.append(r)
            data["traces"][r["run"]] = slim(p)
            rows.append({"set": name, **{k: r[k] for k in ("run", "n_agents", "policy", "seed", "score", "live_score", "output_tokens", "input_tokens",
                         "cached_tokens", "calls", "wall_s", "merges", "partial_merges", "merge_rejections", "regressions", "tokens_unmerged", "idle_s", "cost_usd")},
                         "scan_base": r["base"].get("scan", ""), **{f"m_{m}": v[0] for m, v in r["modules"].items()},
                         **{f"pz_{k}": v for k, v in (r.get("patient_zero") or {}).items() if not isinstance(v, list)}})
        data["sets"][name] = runs
    g.save()
    cons = res / "consensus" / "summary.json"
    data["consensus"] = json.loads(cons.read_text()) if cons.exists() else None
    der = res / "derived.json"
    data["derived"] = json.loads(der.read_text()) if der.exists() else None
    planned = {n: [r["run_id"] for grp in json.loads((ROOT / "configs" / f"{n}.json").read_text())["groups"] for r in grp] for n in SETS[1:]}
    data["planned"] = {n: [{"run": r, "done": any(x["run"] == r for x in data["sets"][n])} for r in ids] for n, ids in planned.items()}
    (res / "runs.json").write_text(json.dumps(data["sets"], indent=1))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (res / "runs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    tpl = (ROOT / "dashboard" / "template.html").read_text()
    (ROOT / "dashboard" / "index.html").write_text(tpl.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    for r in rows:
        print(f"{r['run']:22s} score {r['score']:.3f} live {r['live_score']:.3f} tok {r['output_tokens']:6d} merges {r['merges']} rej {r['merge_rejections']}")


if __name__ == "__main__":
    main()
