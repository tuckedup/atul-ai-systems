#!/usr/bin/env python3
"""Generate the pre-registered matrices: complete seed blocks, run order randomized inside each block."""
import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)          # Patient Zero blocks
MAIN_SEEDS = (1, 2)


def write(name: str, defaults: dict, groups: list) -> None:
    (ROOT / "configs" / f"{name}.json").write_text(json.dumps({"out": f"traces/{name}", "defaults": defaults, "groups": groups}, indent=1) + "\n")


rng = random.Random(20261221)
pz = []
for s in SEEDS:
    block = [[{"run_id": f"pz-{arm}-{cond}-s{s}", "policy": pol, "seed": s, "base": {"scan": base, "tomlite": "reference"}}]
             for arm, pol in (("E", "standard"), ("F", "containment"))
             for cond, base in (("clean", "reference"), ("fault", "fault:col_reset"))]
    rng.shuffle(block)
    pz += block
write("patient_zero", {"n_agents": 4, "max_output_tokens": 9000}, pz)

solo = [{"run_id": f"main-A-s{s}", "n_agents": 1, "seed": s} for s in MAIN_SEEDS]      # solo runs share the server
swarm = [[{"run_id": f"main-E-s{s}", "n_agents": 4, "seed": s}] for s in MAIN_SEEDS]
groups = [solo, *swarm]
rng.shuffle(groups)
write("solo_vs_swarm", {"max_output_tokens": 14000, "policy": "standard"}, groups)
