"""Run swarm experiments. Completed runs are skipped, so the same command resumes an interrupted matrix.

    python experiments/run.py single --run-id demo --agents 4 --policy standard --seed 1 [--scan reference|fault:col_reset]
    python experiments/run.py matrix configs/patient_zero.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swarmlab.events import read  # noqa: E402
from swarmlab.inference import Client  # noqa: E402
from swarmlab.swarm import Config, Swarm  # noqa: E402


def finished(trace: pathlib.Path) -> bool:
    return trace.exists() and any(e["kind"] == "run_end" for e in read(trace))


def go(cfg: Config, client: Client, out: pathlib.Path) -> str:
    trace = out / f"{cfg.run_id}.jsonl"
    if finished(trace):
        return f"{cfg.run_id}: already complete"
    if trace.exists():      # keep the partial trace of a crashed attempt, never mix it with the new one
        trace.rename(trace.with_suffix(f".aborted-{int(time.time())}"))
    work = ROOT / ".work" / cfg.run_id
    t = time.time()
    files = Swarm(cfg, client, work, trace).run()
    shutil.rmtree(work, ignore_errors=True)
    return f"{cfg.run_id}: {len(files)} modules in {time.time() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["single", "matrix"])
    ap.add_argument("matrix", nargs="?")
    ap.add_argument("--run-id", default="demo")
    ap.add_argument("--agents", type=int, default=4)
    ap.add_argument("--policy", default="standard", choices=["standard", "full_tests", "containment"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=20000, help="total output tokens shared by all agents")
    ap.add_argument("--scan", default="", help="start from an accepted scan.py: 'reference' or 'fault:<name>'")
    ap.add_argument("--base-url", default=os.environ.get("SWARMLAB_BASE_URL", "http://127.0.0.1:8099/v1"))
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--extra", default='{"reasoning_effort":"low"}')
    ap.add_argument("--out", default=str(ROOT / "traces" / "adhoc"))
    ap.add_argument("--usd-in", type=float, default=0.0, help="price per million input tokens; required for a remote endpoint")
    ap.add_argument("--usd-out", type=float, default=0.0, help="price per million output tokens")
    ap.add_argument("--max-usd", type=float, default=0.0, help="hard spending limit PER RUN; 0 refuses every priced endpoint")
    ap.add_argument("--hours", type=float, default=2.0, help="do not start new runs after this many hours")
    a = ap.parse_args()
    client = Client(a.base_url, a.model, usd_per_m_in=a.usd_in, usd_per_m_out=a.usd_out, extra=json.loads(a.extra))
    if a.mode == "single":
        cfg = Config(a.run_id, a.agents, a.policy, a.seed, a.budget, base={"scan": a.scan} if a.scan else {}, max_cost_usd=a.max_usd)
        print(go(cfg, client, pathlib.Path(a.out)), flush=True)
        return
    m = json.loads(pathlib.Path(a.matrix).read_text())
    out, t0 = ROOT / m["out"], time.time()
    for group in m["groups"]:      # a group fills the server's four slots; groups run one after another
        if time.time() - t0 > a.hours * 3600:
            print("time cap reached; rerun the same command to continue", flush=True)
            return
        with cf.ThreadPoolExecutor(len(group)) as ex:
            for msg in ex.map(lambda c: go(Config(**{**m["defaults"], "max_cost_usd": a.max_usd, **c}), client, out), group):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
