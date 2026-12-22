"""Export how many FRANK annotators found no error in each summary sentence, for the sampled cases. No model calls.

Only counts are written, no article or summary text. `unanimous` means every sentence got the same answer from all
of its annotators, so the reference label does not depend on how votes are combined.
"""
from __future__ import annotations

import argparse
import json
import pathlib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frank", required=True)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2] / "results" / "consensus"
    want = {json.loads(line)["case"] for line in (root / "reviews.jsonl").read_text().splitlines()}
    out = {}
    for x in json.loads((pathlib.Path(a.frank) / "data" / "human_annotations_sentence.json").read_text()):
        case = f"{x['hash'][:12]}-{x['model_name']}"
        if case in want:
            v = [[sum("NoE" in e for e in s.values()), len(s)] for s in x["summary_sentences_annotations"]]
            out[case] = {"no_error_votes": v, "unanimous": all(k in (0, n) for k, n in v)}
    if set(out) != want:
        raise SystemExit(f"{len(want - set(out))} sampled cases have no sentence annotations")
    (root / "label_votes.json").write_text(json.dumps(dict(sorted(out.items())), indent=0) + "\n")
    print(len(out), "cases,", sum(v["unanimous"] for v in out.values()), "with unanimous annotators")


if __name__ == "__main__":
    main()
