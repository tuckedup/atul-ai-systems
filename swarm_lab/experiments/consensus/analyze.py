"""Replay review policies over recorded reviews. No model calls. Writes results/consensus/summary.json."""
from __future__ import annotations

import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from swarmlab.stats import bootstrap, kappa, mean, n_eff, phi, ratio, wilson  # noqa: E402

FLIP = {"consistent": "inconsistent", "inconsistent": "consistent"}


def load(paths: list[pathlib.Path]) -> list[dict]:
    by: dict[str, dict] = {}
    for p in paths:
        for r in map(json.loads, p.read_text().splitlines()):
            by.setdefault(r["case"], {"case": r["case"], "label": r["label"], "source": r["source"]})[r["role"]] = r
    need = {"r1", "r2", "r3", "reflect", "adjudicate"}
    return [c for c in by.values() if need <= set(c)]


def cost(c: dict, roles: list[str]) -> int:
    return sum(c[r]["out"] for r in roles)


def policies(cases: list[dict]) -> dict[str, list[tuple[str, int]]]:
    """policy -> [(verdict, output tokens)] aligned with cases."""
    agree = [i for i, c in enumerate(cases) if c["r1"]["verdict"] == c["r2"]["verdict"]]
    disagree = set(range(len(cases))) - set(agree)
    conf = {i: min(cases[i]["r1"]["confidence"], cases[i]["r2"]["confidence"]) for i in agree}
    k = len(agree) // 3
    risky = set(sorted(agree, key=lambda i: (conf[i], cases[i]["case"]))[:k])

    def adjudicated(which: set[int]) -> list[tuple[str, int]]:
        return [(c["adjudicate"]["verdict"], cost(c, ["r1", "r2", "adjudicate"])) if i in which
                else (c["r1"]["verdict"], cost(c, ["r1", "r2"])) for i, c in enumerate(cases)]
    out = {
        "single": [(c["r1"]["verdict"], cost(c, ["r1"])) for c in cases],
        "reflection": [(c["reflect"]["verdict"], cost(c, ["r1", "reflect"])) for c in cases],
        "majority_of_3": [(max(FLIP, key=[c[r]["verdict"] for r in ("r1", "r2", "r3")].count), cost(c, ["r1", "r2", "r3"])) for c in cases],
        "adjudicate_all": adjudicated(set(range(len(cases)))),
        "disagreement_only": adjudicated(disagree),
        "disagreement_plus_risky_third_of_agreements": adjudicated(disagree | risky),
    }
    for s in range(200):        # the random audit is averaged over many draws of which agreements get audited
        out[f"_random_{s}"] = adjudicated(disagree | set(random.Random(s).sample(agree, k)))
    if all("qwen" in c for c in cases):
        out["heterogeneous_pair_adjudicated"] = [
            (c["r1"]["verdict"], cost(c, ["r1", "qwen"])) if c["r1"]["verdict"] == c["qwen"]["verdict"]
            else (c["adjudicate"]["verdict"], cost(c, ["r1", "qwen", "adjudicate"])) for c in cases]
    return out


def balanced(verdicts: list[str], lab: list[str]) -> float | None:
    per = [[v == y for v, y in zip(verdicts, lab, strict=True) if y == k] for k in FLIP]
    return mean([mean(p) for p in per]) if all(per) else None


def selective(cases: list[dict]) -> dict:
    """H5. Gross corrections and new errors of each policy relative to the single review, not only the net change."""
    lab, pol = [c["label"] for c in cases], policies(cases)
    one = [v for v, _ in pol["single"]]
    out = {}
    for name in ("adjudicate_all", "disagreement_only", "disagreement_plus_risky_third_of_agreements"):
        v = [x for x, _ in pol[name]]
        out[name] = {"corrected": sum(a != y == b for a, b, y in zip(one, v, lab, strict=True)),
                     "broken": sum(a == y != b for a, b, y in zip(one, v, lab, strict=True)),
                     "output_tokens": sum(t for _, t in pol[name])}
    full = out["adjudicate_all"]
    for d in out.values():
        d["share_of_full_corrections"] = ratio(d["corrected"], full["corrected"])
        d["share_of_full_tokens"] = ratio(d["output_tokens"], full["output_tokens"])
    return out


def summarize(cases: list[dict]) -> dict:
    lab = [c["label"] for c in cases]
    pol = policies(cases)

    def acc(v: list[tuple[str, int]]) -> float:
        return sum(x == y for (x, _), y in zip(v, lab, strict=True)) / len(lab)
    table = {}
    for name, v in pol.items():
        if name.startswith("_"):
            continue
        ok = [x == y for (x, _), y in zip(v, lab, strict=True)]
        table[name] = {"accuracy": acc(v), "ci95": bootstrap(ok, mean), "balanced_accuracy": balanced([x for x, _ in v], lab),
                       "errors": len(ok) - sum(ok), "output_tokens": sum(t for _, t in v)}
    base = ["inconsistent"] * len(lab)      # no model: what the class balance alone gives
    table["always_inconsistent_baseline"] = {"accuracy": lab.count("inconsistent") / len(lab), "ci95": None,
                                             "balanced_accuracy": balanced(base, lab), "errors": lab.count("consistent"), "output_tokens": 0}
    rnd = [v for n, v in pol.items() if n.startswith("_")]
    table["disagreement_plus_random_third_of_agreements"] = {
        "accuracy": mean([acc(v) for v in rnd]), "ci95": None, "errors": mean([sum(x != y for (x, _), y in zip(v, lab, strict=True)) for v in rnd]),
        "output_tokens": mean([sum(t for _, t in v) for v in rnd]), "note": "mean of 200 audit draws over the same recorded reviews"}

    def pair(a: str, b: str) -> dict:
        va, vb = [c[a]["verdict"] for c in cases], [c[b]["verdict"] for c in cases]
        ea, eb = [int(x != y) for x, y in zip(va, lab, strict=True)], [int(x != y) for x, y in zip(vb, lab, strict=True)]
        agree = [i for i in range(len(cases)) if va[i] == vb[i]]
        shared = [i for i in agree if ea[i]]
        rho = phi(ea, eb)
        rows = list(zip(ea, eb, strict=True))
        d = {"n": len(cases), "agreements": len(agree), "shared_errors": len(shared), "error_rate": [mean(ea), mean(eb)],
             "error_given_agreement": ratio(len(shared), len(agree)), "error_given_agreement_wilson95": wilson(len(shared), len(agree)),
             "expected_shared_errors_if_independent": mean(ea) * mean(eb) * len(cases),
             "error_phi": rho, "error_phi_ci95": bootstrap(rows, lambda r: phi([x for x, _ in r], [y for _, y in r])),
             "verdict_kappa": kappa(va, vb), "effective_reviewers_of_2": n_eff(2, rho)}
        if (a, b) == ("r1", "r2"):
            adj = [c["adjudicate"]["verdict"] for c in cases]
            good = [i for i in agree if not ea[i]]
            d["adjudication_of_agreements"] = {
                "wrong_consensus_corrected": sum(adj[i] == lab[i] for i in shared), "wrong_consensus_total": len(shared),
                "right_consensus_overturned": sum(adj[i] != lab[i] for i in good), "right_consensus_total": len(good)}
            dis = [i for i in range(len(cases)) if i not in agree]
            d["adjudication_of_disagreements"] = {"correct": sum(adj[i] == lab[i] for i in dis), "total": len(dis)}
        return d
    pairs = {"gptoss_r1_r2": pair("r1", "r2"), "gptoss_r1_r3": pair("r1", "r3"), "gptoss_r2_r3": pair("r2", "r3")}
    if all("qwen" in c for c in cases):
        pairs["gptoss_r1_qwen"] = pair("r1", "qwen")
    unanimous = [i for i, c in enumerate(cases) if len({c[r]["verdict"] for r in ("r1", "r2", "r3")}) == 1]
    wrong = sum(cases[i]["r1"]["verdict"] != lab[i] for i in unanimous)
    return {"cases": len(cases), "label_inconsistent": lab.count("inconsistent"), "policies": table, "pairs": pairs, "selective_review": selective(cases),
            "unanimous_of_3": {"cases": len(unanimous), "wrong": wrong, "wilson95": wilson(wrong, len(unanimous))},
            "abstentions": sum(c[r]["verdict"] == "abstain" for c in cases for r in ("r1", "r2", "r3", "reflect", "adjudicate"))}


def main() -> None:
    d = ROOT / "results" / "consensus"
    cases = load(sorted(d.glob("reviews*.jsonl")))
    out = {"all": summarize(cases), "by_source": {s: summarize(sub) for s in ("xsum", "cnndm") if len(sub := [c for c in cases if c["source"] == s]) >= 10}}
    votes = json.loads((d / "label_votes.json").read_text())
    out["by_annotators"] = {k: summarize([c for c in cases if votes[c["case"]]["unanimous"] == u]) for k, u in (("unanimous", True), ("split", False))}
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    a = out["all"]
    print(a["cases"], "cases;", a["label_inconsistent"], "labelled inconsistent")
    for k, v in a["policies"].items():
        print(f"{k:48s} acc {v['accuracy']:.3f} balanced {v.get('balanced_accuracy') or float('nan'):.3f} errors {v['errors']:.1f} tokens {v['output_tokens']:.0f}")
    for k, v in (("all", a), *out["by_annotators"].items(), *out["by_source"].items()):
        p = v["pairs"]["gptoss_r1_r2"]
        lo, hi = p["error_given_agreement_wilson95"]
        print(f"{k:10s} n {v['cases']} wrong agreements {p['shared_errors']}/{p['agreements']} ({lo:.3f} to {hi:.3f}) phi {p['error_phi']}")
    print(json.dumps(a["selective_review"]))


if __name__ == "__main__":
    main()
