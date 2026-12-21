"""Provider-neutral OpenAI-compatible chat client with hard budgets.

The API key is read from an environment variable at call time and never logged.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    """A hard token, money, call or deadline limit was reached."""


@dataclass
class Budget:
    """Shared by every agent in a run, so N agents never receive N times the compute."""

    max_output_tokens: int
    max_input_tokens: int = 10**9      # uncached prompt tokens
    max_cost_usd: float = 0.0          # 0.0 means only zero-cost endpoints may be used
    deadline_s: float = 7200.0
    output_tokens: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0
    cost_usd: float = 0.0
    started: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self) -> None:
        if self.output_tokens >= self.max_output_tokens:
            raise BudgetExceeded("output tokens")
        if self.input_tokens >= self.max_input_tokens:
            raise BudgetExceeded("input tokens")
        if self.cost_usd > self.max_cost_usd:
            raise BudgetExceeded("cost")
        if time.monotonic() - self.started > self.deadline_s:
            raise BudgetExceeded("deadline")

    def add(self, uncached: int, cached: int, out: int, cost: float) -> None:
        with self._lock:
            self.input_tokens += uncached
            self.cached_tokens += cached
            self.output_tokens += out
            self.cost_usd += cost
            self.calls += 1

    def remaining_output(self) -> int:
        return max(0, self.max_output_tokens - self.output_tokens)


@dataclass
class Reply:
    content: str
    reasoning: str
    tool_calls: list[dict]
    finish: str
    uncached: int
    cached: int
    out: int
    wall_s: float
    timings: dict


LOCAL = ("127.0.0.1", "localhost", "::1")


@dataclass
class Client:
    base_url: str
    model: str
    api_key_env: str = "SWARMLAB_API_KEY"
    usd_per_m_in: float = 0.0
    usd_per_m_out: float = 0.0
    extra: dict = field(default_factory=dict)
    timeout_s: float = 1500.0
    retries: int = 6

    def chat(self, messages: list[dict], budget: Budget, *, tools: list[dict] | None = None,
             max_tokens: int = 1024, temperature: float = 0.7, seed: int | None = None) -> Reply:
        budget.check()
        if (self.usd_per_m_in or self.usd_per_m_out) and budget.max_cost_usd <= 0:
            raise BudgetExceeded("priced endpoint configured but spending limit is $0")
        if not (self.usd_per_m_in or self.usd_per_m_out) and urllib.parse.urlparse(self.base_url).hostname not in LOCAL:
            raise BudgetExceeded("remote endpoint without token prices: spending could not be measured, so it is refused")
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": max(16, min(max_tokens, budget.remaining_output())), **self.extra}
        if seed is not None:
            body["seed"] = seed
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {key}"
        data = json.dumps(body).encode()
        t0 = time.monotonic()
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", data, headers)
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    d = json.load(r)
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code not in (408, 429, 500, 502, 503) or attempt == self.retries:
                    raise RuntimeError(f"HTTP {e.code}: {detail}") from None
            except OSError:
                if attempt == self.retries:
                    raise
            time.sleep(min(30, 2 ** (attempt + 1)))
        u, ch = d["usage"], d["choices"][0]
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        uncached, out = u["prompt_tokens"] - cached, u["completion_tokens"]
        budget.add(uncached, cached, out, (uncached * self.usd_per_m_in + out * self.usd_per_m_out) / 1e6)
        m = ch["message"]
        return Reply(m.get("content") or "", m.get("reasoning_content") or "", m.get("tool_calls") or [],
                     ch.get("finish_reason") or "", uncached, cached, out, time.monotonic() - t0, d.get("timings") or {})
