"""Run untrusted agent code with no network, no host files, and CPU/memory/time limits (bubblewrap)."""
from __future__ import annotations

import pathlib
import resource
import subprocess

_BASE = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr",
         "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
         "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--clearenv",
         "--setenv", "PATH", "/usr/local/bin:/usr/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
         "--setenv", "PYTHONPATH", "/work", "--setenv", "LANG", "C.UTF-8"]


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (40, 40))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))


def run(work: pathlib.Path, argv: list[str], *, stdin: str = "", timeout: float = 60, writable: bool = False,
        extra_ro: dict[str, pathlib.Path] | None = None) -> tuple[int, str]:
    cmd = [*_BASE, "--bind" if writable else "--ro-bind", str(work), "/work"]
    for dst, src in (extra_ro or {}).items():
        cmd += ["--ro-bind", str(src), dst]
    cmd += ["--chdir", "/work", *argv]
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, errors="replace",
                           timeout=timeout, preexec_fn=_limits)
        return p.returncode, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        return 124, (out.decode(errors="replace") if isinstance(out, bytes) else out) + "\n[timed out]"


def pytest(work: pathlib.Path, targets: list[str], *, tb: str = "short", timeout: float = 60,
           extra_ro: dict[str, pathlib.Path] | None = None) -> tuple[bool, str]:
    code, out = run(work, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--tb={tb}", "-x" if tb == "short" else "-q",
                           *targets], timeout=timeout, extra_ro=extra_ro)
    return code == 0, out
