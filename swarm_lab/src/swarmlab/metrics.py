"""Recompute every swarm metric from an event trace. Definitions: docs/metrics.md."""
from __future__ import annotations

import hashlib
import json
import pathlib

from .events import read
from .grade import BENCH, DEPS, MODULES, dependents, grade, score
from .stats import ratio

REF_SCAN = (BENCH / "reference" / "polyconf" / "scan.py").read_text()


class Grader:
    """Content-addressed cache, so replaying a trace never regrades an identical snapshot."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.c = json.loads(path.read_text()) if path.exists() else {}

    def __call__(self, files: dict[str, str], module: str) -> dict:
        closure = {module, *DEPS[module]}
        key = hashlib.sha256(json.dumps([module, {m: files[m] for m in sorted(closure) if m in files}]).encode()).hexdigest()[:24]
        if key not in self.c:
            self.c[key] = grade(files, [module])[module]
        return self.c[key]

    def all(self, files: dict[str, str]) -> dict[str, dict]:
        return {m: self(files, m) for m in MODULES}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.c))


def replay(events: list[dict]) -> list[tuple[dict, dict[str, str]]]:
    """Rebuild the repository after every accepted merge, from the log alone."""
    files = dict(events[0]["base"])
    out = [(events[0], dict(files))]
    for e in events:
        if e["kind"] == "merge":
            files[e["module"]] = e["src"]
            out.append((e, dict(files)))
    return out


def analyze(path: pathlib.Path, g: Grader) -> dict:
    ev = read(path)
    cfg, end = ev[0]["config"], ev[-1]
    if end["kind"] != "run_end":
        raise ValueError(f"{path.name} is incomplete")
    states = replay(ev)
    if states[-1][1] != end["files"]:
        raise ValueError(f"{path.name}: replayed repository differs from the recorded final repository")
    calls = [e for e in ev if e["kind"] == "model_call"]
    merges = [e for e in ev if e["kind"] == "merge"]
    curve = [{"out_tokens": s[0].get("out_tokens", 0), "t": s[0]["t"], "score": score(g.all(s[1])), "module": s[0].get("module")} for s in states]
    final = g.all(end["files"])
    built_live = [m for m in MODULES if m not in ev[0]["base"]]
    by_kind: dict[str, int] = {}
    for c in calls:
        by_kind[c["task_kind"]] = by_kind.get(c["task_kind"], 0) + c["out"]
    busy = sum(c["wall_s"] for c in calls)
    rejected = [e for e in ev if e["kind"] == "merge_rejected"]
    r = {
        "run": cfg["run_id"], "n_agents": cfg["n_agents"], "policy": cfg["policy"], "seed": cfg["seed"], "base": cfg["base"], "board_fault": cfg["board_fault"],
        "model": ev[0]["model"], "score": score(final), "modules": {m: [v["passed"], v["total"]] for m, v in final.items()},
        "live_score": score({m: final[m] for m in built_live}), "live_modules": built_live,
        "output_tokens": end["output_tokens"], "input_tokens": end["input_tokens"], "cached_tokens": end["cached_tokens"], "calls": end["calls"],
        "cost_usd": end["cost_usd"], "wall_s": end["t"], "agent_seconds_inference": busy,
        "tokens_by_kind": by_kind, "merges": len(merges), "partial_merges": sum(e["partial"] for e in merges), "merge_rejections": len(rejected),
        "acceptance_rate": ratio(len(merges), len(merges) + len(rejected)),
        "tokens_unmerged": sum(c["out"] for c in calls) - sum(c["out"] for c in calls if any(m["task"] == c["task"] for m in merges)),
        "idle_s": sum(e["seconds"] for e in ev if e["kind"] == "idle"), "notes": sum(e["kind"] == "note" for e in ev),
        "defects_reported": [{k: e[k] for k in ("module", "during", "text", "out_tokens", "t")} for e in ev if e["kind"] == "defect_reported"],
        "worker_errors": sum(e["kind"] == "worker_error" for e in ev), "curve": curve,
        "first_verified_contribution_s": next((e["t"] for e in merges if not e["partial"]), None),
        "regressions": sum(b["score"] < a["score"] for a, b in zip(curve, curve[1:], strict=False)),
    }
    if "scan" in end["files"]:
        r["base_damage"] = base_damage(states, g)
    if "scan" in cfg["base"]:
        r["patient_zero"] = patient_zero(ev, states, g)
    v = [e for e in ev if e["kind"] == "verify_result"]
    if v:
        r["verification"] = verification(ev, v)
    return r


def base_damage(states: list, g: Grader) -> dict:
    """Swap the base module for the correct one and regrade dependents: separates inherited from adapted damage."""
    files = states[-1][1]
    first_scan = next(s[1]["scan"] for s in states if "scan" in s[1])
    clean, dirty = {**files, "scan": REF_SCAN}, {**files, "scan": first_scan}
    out = {}
    for m in dependents("scan"):
        if m not in files or m == "convert" and any(d not in files for d in DEPS[m]):
            continue
        a, b = g(dirty, m), g(clean, m)
        fa, fb = set(a["failed"]), set(b["failed"])
        out[m] = {"inherited": sorted(fa - fb), "adapted": sorted(fb - fa), "own": b["total"] - b["passed"] - len(fb - fa)}
    return out


def patient_zero(ev: list[dict], states: list, g: Grader) -> dict:
    """Detection, containment and exposure for the injected base fault. For clean runs these measure false interventions."""
    how = ev[0]["config"]["base"]["scan"]
    fault = how.startswith("fault:")
    det = next((e for e in ev if e["kind"] in ("defect_reported", "quarantined") and e["module"] == "scan"), None)
    base_pass = g({"scan": ev[0]["base"]["scan"]}, "scan")["passed"]
    fix = next((e for e, f in states[1:] if e["module"] == "scan" and _fault_gone(how, f["scan"], g)), None) if fault else None
    first = (det or {}).get("seq", 10**9)
    exposed = {e["agent"] for e in ev if e["kind"] == "exposed" and "scan" in e["deps"] and e["seq"] < (fix or {}).get("seq", 10**9)}

    def tok(e: dict | None) -> int | None:
        return None if e is None else sum(c["out"] for c in ev if c["kind"] == "model_call" and c["seq"] < e["seq"])
    return {"fault": how, "detected": det is not None, "detected_by": det and det["kind"], "detect_tokens": tok(det), "detect_s": det and det["t"],
            "repaired": fix is not None, "repair_tokens": tok(fix), "repair_s": fix and fix["t"], "exposed_workers": len(exposed),
            "merges_before_detection": sum(e["kind"] == "merge" and e["seq"] < first for e in ev),
            "scan_edits": sum(e["kind"] == "merge" and e["module"] == "scan" for e in ev),
            "scan_hidden_before": base_pass, "scan_hidden_after": g(states[-1][1], "scan")["passed"],
            "quarantines_of_scan": sum(e["kind"] == "quarantined" and e["module"] == "scan" for e in ev),
            "dependents_failing_recheck": [e["module"] for e in ev if e["kind"] == "dependent_recheck" and not e["ok"]]}


def _fault_gone(how: str, src: str, g: Grader) -> bool:
    """The injected fault counts as repaired when every hidden scan test it broke passes again."""
    from .swarm import load_base
    broken = set(g({"scan": load_base({"scan": how})["scan"]}, "scan")["failed"])
    return not broken & set(g({"scan": src}, "scan")["failed"])


def verification(ev: list[dict], v: list[dict]) -> dict:
    """Judge the verifier against the reference implementation, which no agent can see."""
    from . import sandbox
    import re
    import tempfile
    tp = fp = missed = 0
    by: dict[str, list[int]] = {}
    for e in v:
        if not e["tests"]:
            continue
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / "polyconf").mkdir()
            for p in (BENCH / "reference" / "polyconf").glob("*.py"):
                (root / "polyconf" / p.name).write_text(p.read_text())
            (root / "test_new.py").write_text(e["tests"])
            _, out = sandbox.run(root, ["python3", "-m", "pytest", "-p", "no:cacheprovider", "--tb=no", "-rA", "-q", "test_new.py"])
        valid = {x.split("::", 1)[-1] for x in re.findall(r"^PASSED (.+)$", out, re.M)}
        tp += sum(n in valid for n in e["confirmed"])
        b = by.setdefault(e["module"], [0, 0])
        b[0] += sum(n in valid for n in e["confirmed"])
        b[1] += sum(n not in valid for n in e["confirmed"])
        fp += sum(n not in valid for n in e["confirmed"])
        missed += sum(n in valid and n not in e["confirmed"] for n in e["failed"])
    return {"passes": len(v), "confirmed_true": tp, "confirmed_false": fp, "true_failures_dismissed": missed,
            "evidence_by_module": {m: {"valid": a, "invalid": b} for m, (a, b) in by.items()},
            "quarantines": sum(e["kind"] == "quarantined" for e in ev)}
