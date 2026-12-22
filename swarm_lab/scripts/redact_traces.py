#!/usr/bin/env python3
"""Prepare finished traces for sharing: raw model reasoning is replaced by its length and SHA-256.

The untouched trace is kept in .work/raw_traces/ (never committed). No metric reads the reasoning text, so every number is
unchanged; the hash lets someone who holds the raw file prove it is the same one.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY|[\w.+-]+@(?:gmail|outlook|yahoo|icloud)\.\w+)")


def redact(p: pathlib.Path) -> str:
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    if not any(r.get("reasoning") for r in rows):
        return "already clean"
    raw = ROOT / ".work" / "raw_traces" / p.relative_to(ROOT / "traces")
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        shutil.copy2(p, raw)
    for r in rows:
        if t := r.pop("reasoning", None):
            r["reasoning_chars"], r["reasoning_sha256"] = len(t), hashlib.sha256(t.encode()).hexdigest()
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return "redacted"


def main() -> None:
    bad = 0
    for p in sorted((ROOT / "traces").rglob("*")):
        if p.is_file() and p.suffix in (".jsonl", ".txt"):
            t = p.read_text()
            if p.suffix == ".jsonl" and '"kind": "run_end"' not in t:
                print(p.name, "still running, left alone")
                continue
            print(p.name, redact(p))
            if m := SECRET.search(p.read_text()):
                print("  LOOKS LIKE A SECRET OR PERSONAL DATA:", m.group()[:12] + "...")
                bad = 1
    sys.exit(bad)


if __name__ == "__main__":
    main()
