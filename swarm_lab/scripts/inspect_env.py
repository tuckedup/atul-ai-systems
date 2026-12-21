#!/usr/bin/env python3
"""What can this machine actually run? Prints JSON. Shows the names of credentials that are set, never their values."""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import urllib.error
import urllib.request

HOSTS = ["https://huggingface.co", "https://openrouter.ai", "https://api.together.xyz", "https://hub.docker.com", "https://pypi.org", "https://github.com",
         "https://arxiv.org", "https://acyclic.dev"]
KEYS = ["OPENAI_API_KEY", "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "FIREWORKS_API_KEY", "GROQ_API_KEY", "DEEPSEEK_API_KEY", "HF_TOKEN", "SWARMLAB_API_KEY"]


def reach(url: str) -> str:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=6) as r:
            return f"reachable ({r.status})"
    except urllib.error.HTTPError as e:
        return f"answered {e.code} (the site or a proxy)"
    except Exception as e:
        return f"blocked ({str(e)[:70]})"


def out(*cmd: str) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def main() -> None:
    mem = {k: int(v.split()[0]) // 1024 for k, v in (x.split(":") for x in pathlib.Path("/proc/meminfo").read_text().splitlines()) if k in ("MemTotal", "MemAvailable")}
    cache = pathlib.Path(os.environ.get("SWARMLAB_MODELS", "~/.cache/swarmlab/models")).expanduser()
    url = os.environ.get("SWARMLAB_BASE_URL", "http://127.0.0.1:8099/v1")
    print(json.dumps({
        "cpus": os.cpu_count(), "memory_mb": mem, "disk_free_gb": shutil.disk_usage(".").free // 2**30,
        "gpu": out("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"),
        "tools": {t: shutil.which(t) is not None for t in ("bwrap", "git", "uv", "docker", "node", "systemctl")},
        "cgroup_v2": pathlib.Path("/sys/fs/cgroup/cgroup.controllers").exists(),
        "network": {h: reach(h) for h in HOSTS},
        "inference_credentials_set": [k for k in KEYS if os.environ.get(k)],
        "local_models": sorted(p.name for p in cache.glob("*.gguf")) if cache.exists() else [],
        "model_endpoint": {"url": url, "status": reach(url.removesuffix("/v1") + "/health")},
    }, indent=1))


if __name__ == "__main__":
    main()
