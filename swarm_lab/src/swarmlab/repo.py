"""Git-backed shared repository with one isolated worktree per claim."""
from __future__ import annotations

import pathlib
import shutil
import subprocess

from .grade import BENCH, MODULES


def _git(cwd: pathlib.Path, *a: str) -> str:
    p = subprocess.run(["git", "-c", "user.name=swarm", "-c", "user.email=swarm@localhost", "-c", "commit.gpgsign=false",
                        "-c", "core.hooksPath=/dev/null", *a], cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"git {a[0]}: {p.stderr.strip()[:300]}")
    return p.stdout.strip()


class Repo:
    def __init__(self, root: pathlib.Path, base: dict[str, str] | None = None):
        self.root, self.main = root, root / "main"
        shutil.rmtree(root, ignore_errors=True)
        (self.main / "polyconf").mkdir(parents=True)
        (self.main / "polyconf" / "__init__.py").write_text("")
        shutil.copytree(BENCH / "visible", self.main / "tests")
        shutil.copytree(BENCH / "spec", self.main / "spec")
        for m, src in (base or {}).items():
            (self.main / "polyconf" / f"{m}.py").write_text(src)
        _git(self.main, "init", "-q", "-b", "main")
        _git(self.main, "add", "-A")
        _git(self.main, "commit", "-qm", "base")
        self._n = 0

    def head(self) -> str:
        return _git(self.main, "rev-parse", "--short=10", "HEAD")

    def worktree(self, name: str) -> pathlib.Path:
        self._n += 1
        path = self.root / f"wt-{self._n}-{name}"
        _git(self.main, "worktree", "add", "-q", "--detach", str(path))
        return path

    def drop(self, path: pathlib.Path) -> None:
        _git(self.main, "worktree", "remove", "--force", str(path))

    def source(self, module: str) -> str | None:
        p = self.main / "polyconf" / f"{module}.py"
        return p.read_text() if p.exists() else None

    def files(self) -> dict[str, str]:
        return {m: s for m in MODULES if (s := self.source(m)) is not None}

    def commit(self, module: str, src: str, message: str) -> str:
        (self.main / "polyconf" / f"{module}.py").write_text(src)
        _git(self.main, "add", "-A")
        _git(self.main, "commit", "-qm", message, "--allow-empty")
        return self.head()
