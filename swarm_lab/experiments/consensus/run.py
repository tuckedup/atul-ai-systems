"""Collect reviews for the consensus experiment. Resumable: one JSONL row per (case, role)."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import random
import re
import sys
import threading

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from swarmlab.inference import Budget, Client  # noqa: E402

RULE = ("Judge whether the SUMMARY is factually consistent with the ARTICLE. It is 'inconsistent' if any part of it "
        "contradicts the article or states something the article does not support. Ignore style and omissions.\n")
FMT = ('Reply with one JSON object only: {"reason": "<at most 30 words>", "verdict": "consistent" or "inconsistent", '
       '"confidence": <50-100>}')


def cases(frank: str, n: int) -> list[dict]:
    root = pathlib.Path(frank) / "data"
    lab = {(x["hash"], x["model_name"]): x["Factuality"] for x in json.loads((root / "human_annotations.json").read_text())}
    pool = [x for x in json.loads((root / "benchmark_data.json").read_text())
            if x["split"] == "test" and len(x["article"]) <= 2600]
    pool.sort(key=lambda x: (x["hash"], x["model_name"]))
    pick = random.Random(20261221).sample(pool, 80)[:n]
    return [{"id": f"{x['hash'][:12]}-{x['model_name']}", "article": x["article"], "summary": x["summary"],
             "factual": lab[(x["hash"], x["model_name"])] == 1.0, "source": "xsum" if len(x["hash"]) == 8 else "cnndm"}
            for x in pick]


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group()) if m else {}
    except ValueError:
        return None
    if d.get("verdict") not in ("consistent", "inconsistent"):
        return None
    try:
        conf = float(d.get("confidence", 50))
    except (TypeError, ValueError):
        conf = 50.0
    return {"verdict": d["verdict"], "confidence": conf, "reason": str(d.get("reason", ""))[:400]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frank", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--model", default="gpt-oss-20b")
    ap.add_argument("--roles", default="r1,r2,r3,reflect,adjudicate")
    ap.add_argument("--base-url", default=os.environ.get("SWARMLAB_BASE_URL", "http://127.0.0.1:8099/v1"))
    ap.add_argument("--extra", default='{"reasoning_effort":"low"}')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["case"], r["role"]): r for r in map(json.loads, out.read_text().splitlines())} if out.exists() else {}
    client = Client(a.base_url, a.model, extra=json.loads(a.extra))
    budget = Budget(max_output_tokens=120_000, deadline_s=3 * 3600)
    lock = threading.Lock()

    def ask(c: dict, i: int, role: str) -> dict:
        if (c["id"], role) in done:
            return done[(c["id"], role)]
        prefix = f"ARTICLE:\n{c['article']}\n\nSUMMARY:\n{c['summary']}\n\n{RULE}"
        tail = FMT
        if role == "reflect":
            r = done[(c["id"], "r1")]
            tail = (f"You earlier answered {r['verdict']} because: {r['reason']}\nRe-check every claim in the summary "
                    f"against the article and give your final answer.\n" + FMT)
        elif role == "adjudicate":
            rs = [done[(c["id"], k)] for k in ("r1", "r2")]
            tail = ("Two independent reviewers answered:\n" + "\n".join(
                f"Reviewer {k + 1}: {r['verdict']} - {r['reason']}" for k, r in enumerate(rs))
                + "\nThey may both be wrong. Check the article yourself and give the final ruling.\n" + FMT)
        seed = 1000 * i + sum(map(ord, role))
        for attempt in range(3):
            rep = client.chat([{"role": "user", "content": prefix + tail}], budget, max_tokens=700,
                              temperature=0.8, seed=seed + 7919 * attempt)
            if p := parse(rep.content):
                break
        else:
            p = {"verdict": "abstain", "confidence": 50.0, "reason": "unparseable"}
        row = {"case": c["id"], "role": role, "model": a.model, "label": "consistent" if c["factual"] else "inconsistent",
               "source": c["source"], **p, "attempts": attempt + 1, "out": rep.out, "uncached": rep.uncached,
               "cached": rep.cached, "wall_s": round(rep.wall_s, 2)}
        with lock:
            done[(c["id"], role)] = row
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return row

    def one(ic: tuple[int, dict]) -> None:
        for role in a.roles.split(","):
            ask(ic[1], ic[0], role)

    with cf.ThreadPoolExecutor(4) as ex:
        for k, _ in enumerate(ex.map(one, enumerate(cases(a.frank, a.n)))):
            if k % 10 == 9:
                print(f"{k + 1} cases, {budget.output_tokens} output tokens", flush=True)
    print("done", budget.calls, budget.output_tokens, budget.input_tokens, flush=True)


if __name__ == "__main__":
    main()
