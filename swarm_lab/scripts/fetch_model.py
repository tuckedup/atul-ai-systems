#!/usr/bin/env python3
"""Fetch an open-weight GGUF from Docker Hub's official `ai/` namespace, verified by sha256.

Used because huggingface.co may be blocked by the sandbox network policy while
registry-1.docker.io is allowed. No credentials are needed or read.

    python fetch_model.py ai/gpt-oss 20B-MXFP4 --out ~/.cache/swarmlab/models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.request

ACCEPT = ("application/vnd.oci.image.manifest.v1+json,"
          "application/vnd.docker.distribution.manifest.v2+json")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # keep the bearer token off the CDN host
        return None


def token(repo: str) -> str:
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    return json.load(urllib.request.urlopen(url, timeout=30))["token"]


def manifest(repo: str, tag: str) -> dict:
    req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}",
                                 headers={"Authorization": f"Bearer {token(repo)}", "Accept": ACCEPT})
    return json.load(urllib.request.urlopen(req, timeout=30))


def blob_url(repo: str, digest: str) -> str:
    req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/blobs/{digest}",
                                 headers={"Authorization": f"Bearer {token(repo)}"})
    try:
        return urllib.request.build_opener(_NoRedirect).open(req, timeout=30).geturl()
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 307):
            return e.headers["Location"]
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("tag")
    ap.add_argument("--out", default="~/.cache/swarmlab/models")
    a = ap.parse_args()
    out = pathlib.Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    layer = max(manifest(a.repo, a.tag)["layers"], key=lambda x: x["size"])
    dst = out / f"{a.repo.split('/')[-1]}-{a.tag}.gguf"
    part = dst.with_suffix(".part")
    if dst.exists() and dst.stat().st_size == layer["size"]:
        print("already present", dst)
        return
    for _ in range(20):  # resume with Range on dropped transfers
        have = part.stat().st_size if part.exists() else 0
        if have >= layer["size"]:
            break
        req = urllib.request.Request(blob_url(a.repo, layer["digest"]), headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if r.status == 206 else "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
        except OSError as e:
            print("retry after", repr(e), flush=True)
            time.sleep(3)
    h = hashlib.sha256()
    with part.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if "sha256:" + h.hexdigest() != layer["digest"]:
        raise SystemExit(f"digest mismatch for {part}")
    part.rename(dst)
    record = {"repo": a.repo, "tag": a.tag, "digest": layer["digest"], "bytes": layer["size"], "file": dst.name}
    dst.with_suffix(".json").write_text(json.dumps(record, indent=2))
    print("ok", json.dumps(record))


if __name__ == "__main__":
    main()
