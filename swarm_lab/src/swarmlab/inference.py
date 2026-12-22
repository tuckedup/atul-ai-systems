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


MIN_CALL = 256      # a smaller allowance would only buy a truncated answer


@dataclass
class Budget:
    """Shared by every agent in a run, so N agents never receive N times the compute.

    A call reserves its worst case before it starts and settles its real use afterwards, so calls running in
    parallel cannot pass the output-token or spending limit together. Runs recorded with
    engine v2 only checked the limit before each call and overshot it.
    """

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
    reserved_tokens: int = 0
    reserved_usd: float = 0.0
    _lock: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def check(self) -> None:
        if self.output_tokens >= self.max_output_tokens:
            raise BudgetExceeded("output tokens")
        if self.input_tokens >= self.max_input_tokens:
            raise BudgetExceeded("input tokens")
        if self.cost_usd > self.max_cost_usd:
            raise BudgetExceeded("cost")
        if time.monotonic() - self.started > self.deadline_s:
            raise BudgetExceeded("deadline")

    def reserve(self, want: int, input_usd: float = 0.0, usd_per_token: float = 0.0) -> int:
        """Set aside up to `want` output tokens and their worst-case cost. Waits while other calls hold the rest."""
        least = min(want, MIN_CALL)
        with self._lock:
            while True:
                self.check()
                n = min(want, self.max_output_tokens - self.output_tokens - self.reserved_tokens)
                if usd_per_token > 0:
                    n = min(n, int((self.max_cost_usd - self.cost_usd - self.reserved_usd - input_usd) / usd_per_token))
                fits = self.cost_usd + self.reserved_usd + input_usd + n * usd_per_token <= self.max_cost_usd
                if n >= least and fits:
                    self.reserved_tokens += n
                    self.reserved_usd += input_usd + n * usd_per_token
                    return n
                if not self.reserved_tokens:
                    raise BudgetExceeded("what is left is too small for another call")
                self._lock.wait(1.0)

    def release(self, n: int, usd: float = 0.0) -> None:
        with self._lock:
            self.reserved_tokens -= n
            self.reserved_usd = self.reserved_usd - usd if self.reserved_tokens else 0.0
            self._lock.notify_all()

    def add(self, uncached: int, cached: int, out: int, cost: float) -> None:
        with self._lock:
            self.input_tokens += uncached
            self.cached_tokens += cached
            self.output_tokens += out
            self.cost_usd += cost
            self.calls += 1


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
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, **self.extra}
        if seed is not None:
            body["seed"] = seed
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get(self.api_key_env):
            headers["Authorization"] = f"Bearer {key}"
        # A token is at least one byte, so the request size bounds the prompt tokens.
        input_usd, usd_out = len(json.dumps(body).encode()) * self.usd_per_m_in / 1e6, self.usd_per_m_out / 1e6
        granted = budget.reserve(max_tokens, input_usd, usd_out)
        body["max_tokens"] = granted
        try:
            return self._send(body, headers, budget)
        finally:
            budget.release(granted, input_usd + granted * usd_out)

    def _send(self, body: dict, headers: dict, budget: Budget) -> Reply:
        priced = bool(self.usd_per_m_in or self.usd_per_m_out)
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
                if priced:      # the provider may have billed a call we never heard back from: charge the worst case, do not repeat it
                    budget.add(0, 0, 0, (len(data) * self.usd_per_m_in + body["max_tokens"] * self.usd_per_m_out) / 1e6)
                if priced or attempt == self.retries:
                    raise
            time.sleep(min(30, 2 ** (attempt + 1)))
        u, ch = d["usage"], d["choices"][0]
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        uncached, out = u["prompt_tokens"] - cached, u["completion_tokens"]
        budget.add(uncached, cached, out, (uncached * self.usd_per_m_in + out * self.usd_per_m_out) / 1e6)
        m = ch["message"]
        return Reply(m.get("content") or "", m.get("reasoning_content") or "", m.get("tool_calls") or [],
                     ch.get("finish_reason") or "", uncached, cached, out, time.monotonic() - t0, d.get("timings") or {})
