"""Shared task board: dependency-aware claiming with expiring leases, and shared notes."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .events import EventLog


@dataclass
class Task:
    id: str
    kind: str                     # build | repair | harden | verify
    module: str
    detail: str = ""
    needs: list[str] = field(default_factory=list)   # modules that must be on main
    priority: int = 0             # lower runs first
    status: str = "open"          # open | leased | done | dropped
    owner: str = ""
    lease_until: float = 0.0
    attempts: int = 0
    by: str = "controller"


class Board:
    def __init__(self, log: EventLog, lease_s: float = 1800, max_attempts: int = 2):
        self.log, self.lease_s, self.max_attempts = log, lease_s, max_attempts
        self.tasks: dict[str, Task] = {}
        self.notes: list[dict] = []
        self.quarantined: set[str] = set()
        self.lock = threading.RLock()

    def add(self, kind: str, module: str, detail: str = "", needs: list[str] | None = None, priority: int = 0,
            by: str = "controller") -> Task:
        with self.lock:
            t = Task(f"T{len(self.tasks) + 1}", kind, module, detail, needs or [], priority, by=by)
            self.tasks[t.id] = t
            self.log.emit("task_added", task=t.id, task_kind=kind, module=module, detail=detail[:1500], needs=t.needs, by=by)
            return t

    def open_for(self, module: str, kinds: tuple[str, ...]) -> Task | None:
        with self.lock:
            return next((t for t in self.tasks.values()
                         if t.module == module and t.kind in kinds and t.status in ("open", "leased")), None)

    def claim(self, agent: str, built: set[str]) -> Task | None:
        """Lease the best ready task. Writers never share a module; quarantined dependencies block new work."""
        with self.lock:
            now = time.monotonic()
            for t in self.tasks.values():
                if t.status == "leased" and now > t.lease_until:
                    t.status, t.owner = "open", ""
                    self.log.emit("lease_expired", task=t.id, module=t.module)
            busy = {t.module for t in self.tasks.values() if t.status == "leased" and t.kind != "verify"}
            ready = [t for t in self.tasks.values() if t.status == "open" and set(t.needs) <= built
                     and (t.kind == "verify" or t.module not in busy)
                     and (t.kind == "verify" or not self.quarantined & (set(t.needs) - {t.module}))]
            if not ready:
                return None
            t = min(ready, key=lambda x: (x.priority, int(x.id[1:])))
            t.status, t.owner, t.lease_until = "leased", agent, now + self.lease_s
            t.attempts += 1
            self.log.emit("task_claimed", task=t.id, task_kind=t.kind, module=t.module, agent=agent, attempt=t.attempts)
            return t

    def renew(self, t: Task) -> None:
        t.lease_until = time.monotonic() + self.lease_s

    def finish(self, t: Task, ok: bool, agent: str) -> None:
        with self.lock:
            if t.owner != agent:          # lease was lost to another worker
                return
            t.status = "done" if ok else ("open" if t.attempts < self.max_attempts else "dropped")
            t.owner = ""
            self.log.emit("task_finished", task=t.id, task_kind=t.kind, module=t.module, agent=agent, ok=ok, status=t.status)

    def pending(self) -> bool:
        with self.lock:
            return any(t.status == "leased" for t in self.tasks.values())

    def note(self, agent: str, module: str, text: str) -> None:
        with self.lock:
            n = {"id": f"N{len(self.notes) + 1}", "agent": agent, "module": module, "text": text[:400]}
            self.notes.append(n)
            self.log.emit("note", **n)
