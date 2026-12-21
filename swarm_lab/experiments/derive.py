#!/usr/bin/env python3
"""Analyses derived from recorded traces, with no model calls.

policy_replay    Would running every visible test after each merge (G) have caught the base fault, and when?
edit_history     Hidden-test score of every version a worker saved, on the run's base and on the correct base.
isolated_agents  Configuration C: k isolated agents that split one budget, taken from prefixes of solo runs.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swarmlab import sandbox  # noqa: E402
from swarmlab.events import read  # noqa: E402
from swarmlab.grade import BENCH, MODULES, score  # noqa: E402
from swarmlab.metrics import REF_SCAN, Grader, replay  # noqa: E402


def visible(files: dict[str, str]) -> tuple[list[str], list[str]]:
    """(passed, failed) visible tests of every module that exists in this snapshot."""
    with tempfile.TemporaryDirectory(prefix="visible-") as d:
        root = pathlib.Path(d)
        (root / "polyconf").mkdir()
        (root / "polyconf" / "__init__.py").write_text("")
        for m, s in files.items():
            (root / "polyconf" / f"{m}.py").write_text(s)
        shutil.copytree(BENCH / "visible", root / "tests")
        _, out = sandbox.run(root, ["python3", "-m", "pytest", "-p", "no:cacheprovider", "--tb=no", "-rA", "-q",
                                    *[f"tests/test_{m}.py" for m in MODULES if m in files]], timeout=90)
    return (sorted(re.findall(r"^PASSED (.+)$", out, re.M)),
            sorted({x.split(" - ")[0] for x in re.findall(r"^(?:FAILED|ERROR) (.+)$", out, re.M)}))


def policy_replay(path: pathlib.Path) -> dict:
    ev = read(path)
    steps, first = [], None
    for e, files in replay(ev):
        _, failed = visible(files)
        # an alarm is evidence about the base only if the same test passes once the base is corrected
        due = sorted(set(failed) & set(visible({**files, "scan": REF_SCAN})[0])) if failed else []
        steps.append({"module": e.get("module", "(snapshot)"), "partial": e.get("partial", False), "out_tokens": e.get("out_tokens", 0),
                      "failed": failed, "failed_because_of_base": due})
        if due and first is None:
            first = steps[-1]
    return {"run": path.stem, "base_alarm": first is not None, "first_base_alarm": first, "any_alarm": any(x["failed"] for x in steps), "steps": steps}


def isolated_agents(paths: list[pathlib.Path], g: Grader) -> dict:
    """Best of k by visible tests only, each agent holding total/k output tokens."""
    k, rows, total = len(paths), [], None
    for p in paths:
        ev = read(p)
        total = ev[0]["config"]["max_output_tokens"]
        files = dict(ev[0]["base"])
        for e, f in replay(ev):
            if e.get("out_tokens", 0) <= total / k:
                files = f
        ok, _ = visible(files) if files else ([], [])
        rows.append({"run": p.stem, "modules": sorted(files), "visible_passed": len(ok), "hidden_score": score(g.all(files))})
    pick = max(rows, key=lambda r: r["visible_passed"])
    return {"k": k, "total_output_tokens": total, "each": total // k, "agents": rows, "selected": pick["run"], "selected_hidden_score": pick["hidden_score"],
            "best_possible_hidden_score": max(r["hidden_score"] for r in rows)}


def edit_history(path: pathlib.Path, g: Grader) -> list[dict]:
    """Grade every version a worker saved, on the run's own base and on the correct base.

    An edit that turns a visible test green while losing hidden tests on the CORRECT base is a harmful workaround.
    """
    ev = read(path)
    base, cur, out = ev[0]["base"], {}, []
    for e in ev:
        if e["kind"] == "exposed":
            cur.pop(e["agent"], None)
        if e["kind"] == "merge":
            base = {**base, e["module"]: e["src"]}
        if e["kind"] != "model_call" or e["task_kind"] == "verify":
            continue
        m = e["module"]
        for c in e["tool_calls"]:
            try:
                a = json.loads(c["arguments"])
                old = cur.get(e["agent"], base.get(m, ""))
                if c["name"] == "write_file":
                    new = f.group(1) if (f := re.fullmatch(r"\s*```(?:python)?\n(.*?)```\s*", a["content"], re.S)) else a["content"]
                elif c["name"] == "edit_file" and old.count(a["old"]) == 1:
                    new = old.replace(a["old"], a["new"])
                else:
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            cur[e["agent"]] = new
            row = {"t": e["t"], "agent": e["agent"], "task": e["task"], "module": m, "tool": c["name"],
                   "on_run_base": g({**base, m: new}, m)["passed"],
                   "on_correct_base": g({**base, "scan": REF_SCAN, m: new}, m)["passed"] if m != "scan" else None}
            out.append(row)
    return out


def main() -> None:
    g = Grader(ROOT / "results" / "grade_cache.json")
    out: dict = {"policy_replay": [policy_replay(p) for p in sorted((ROOT / "traces" / "patient_zero").glob("pz-E-*.jsonl"))
                                   if read(p)[-1]["kind"] == "run_end"]}
    solo = [p for p in sorted((ROOT / "traces" / "solo_vs_swarm").glob("main-A-*.jsonl")) if read(p)[-1]["kind"] == "run_end"]
    if len(solo) > 1:
        out["isolated_agents"] = isolated_agents(solo, g)
    out["edit_history"] = {p.stem: edit_history(p, g) for p in sorted((ROOT / "traces" / "patient_zero").glob("pz-*.jsonl")) if read(p)[-1]["kind"] == "run_end"}
    g.save()
    (ROOT / "results" / "derived.json").write_text(json.dumps(out, indent=1))
    for r in out["policy_replay"]:
        print(r["run"], "alarm caused by the base:", r["base_alarm"], "| any alarm:", r["any_alarm"])
    print(json.dumps(out.get("isolated_agents"), indent=1))


if __name__ == "__main__":
    main()
