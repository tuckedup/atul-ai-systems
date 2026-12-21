"""Hidden-test grading. Runs outside the agents' reach; only the controller process can see hidden tests."""
from __future__ import annotations

import pathlib
import re
import shutil
import tempfile

from . import sandbox

BENCH = pathlib.Path(__file__).resolve().parents[2] / "benchmarks" / "polyconf"
MODULES = ["scan", "jsonc", "ini", "tomlite", "query", "interp", "convert"]
DEPS = {"scan": [], "jsonc": ["scan"], "ini": ["scan"], "tomlite": ["scan"], "query": ["scan"],
        "interp": ["scan", "query"], "convert": ["scan", "jsonc", "ini", "tomlite", "interp", "query"]}
TOTALS = {"scan": 49, "jsonc": 51, "ini": 55, "tomlite": 49, "query": 50, "interp": 31, "convert": 33}


def dependents(module: str) -> list[str]:
    """Transitive dependents, in build order."""
    out: set[str] = set()
    for m in MODULES:
        if module in DEPS[m] or out & set(DEPS[m]):
            out.add(m)
    return [m for m in MODULES if m in out]


def grade(files: dict[str, str], modules: list[str] | None = None) -> dict[str, dict]:
    """Return {module: {passed, total, failed: [...]}} for a {module: source} snapshot."""
    result = {}
    with tempfile.TemporaryDirectory(prefix="grade-") as d:
        root = pathlib.Path(d)
        (root / "polyconf").mkdir()
        (root / "polyconf" / "__init__.py").write_text("")
        for m, src in files.items():
            (root / "polyconf" / f"{m}.py").write_text(src)
        shutil.copytree(BENCH / "hidden", root / "tests")
        for m in modules or MODULES:
            if m not in files:
                result[m] = {"passed": 0, "total": TOTALS[m], "failed": None}
                continue
            _, out = sandbox.run(root, ["python3", "-m", "pytest", "-p", "no:cacheprovider", "--tb=no", "-rA", "-q",
                                        f"tests/test_{m}.py"], timeout=90)
            passed = set(re.findall(r"^PASSED (.+)$", out, re.M))
            failed = sorted({x.split(" - ")[0].split("::", 1)[-1] for x in re.findall(r"^(?:FAILED|ERROR) (.+)$", out, re.M)})
            result[m] = {"passed": len(passed), "total": TOTALS[m], "failed": failed}
    return result


def score(g: dict[str, dict]) -> float:
    return sum(v["passed"] for v in g.values()) / sum(v["total"] for v in g.values())
