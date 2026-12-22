"""Append-only JSONL event log. It is the single source of truth for metrics and replay."""
from __future__ import annotations

import json
import pathlib
import threading
import time


class EventLog:
    def __init__(self, path: pathlib.Path, **common):
        self.path, self.common = path, common
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = path.open("a")
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._n = 0

    def emit(self, kind: str, **data) -> dict:
        with self._lock:
            e = {"seq": self._n, "t": round(time.monotonic() - self._t0, 3), "ts": round(time.time(), 3),
                 "kind": kind, **self.common, **data}
            self._n += 1
            self._f.write(json.dumps(e, ensure_ascii=False) + "\n")
            self._f.flush()
            return e

    def close(self) -> None:
        self._f.close()


def read(path: str | pathlib.Path) -> list[dict]:
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:      # torn final line after a crash
            break
    return out
