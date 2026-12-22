"""Autonomous workers plus a deterministic integration controller.

A run with n_agents=1 is the solo baseline: same prompts, tools and TOTAL token budget as a swarm.

Policies
  standard     a merge must pass the visible tests of its own module
  full_tests   a merge must also not break any visible test that passed before
  containment  standard, plus independent spec-only verification, quarantine, repair and re-checking of dependents
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import threading
import time
from dataclasses import asdict, dataclass, field

from . import sandbox
from .board import Board, Task
from .events import EventLog
from .grade import BENCH, DEPS, MODULES, dependents
from .inference import Budget, BudgetExceeded, Client, Reply
from .repo import Repo

PROMPT_VERSION = "v2"      # wording of the prompts
ENGINE_VERSION = "v3"      # v3: token budget reserved per call. All recorded runs used v2, which logged no engine version

SYSTEM = """You are an autonomous software engineer working in a shared Python 3.13 repository (package `polyconf`, standard library only).
You own exactly one module at a time and may only change that file. Work with the tools; do not describe code in prose.
- write_file / edit_file save your module and immediately return the visible test results.
- The visible tests are only a small sample. Hidden tests check every sentence of the spec, including exact error positions and messages.
- If another module is wrong according to its own spec, call report_defect instead of working around it.
- Call submit once your module follows the whole spec. Be economical: think briefly, write complete code."""


def _fn(name: str, desc: str, **props: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
        "required": list(props)}}}


TOOLS = [
    _fn("write_file", "Replace your module with this complete source and run its visible tests.", content="full Python source"),
    _fn("edit_file", "Replace one exact, unique snippet in your module and run its visible tests.", old="exact existing text", new="replacement"),
    _fn("run_python", "Run a short Python script against the current repository and return its output.", code="Python code"),
    _fn("read_file", "Read a repository file, e.g. spec/scan.md, polyconf/query.py or tests/test_ini.py.", path="relative path"),
    _fn("report_defect", "Report that ANOTHER module violates its spec. Creates a repair task.", module="module name, e.g. scan",
        description="what is wrong, with a minimal example"),
    _fn("post_note", "Share one verified fact that helps whoever works on other modules.", text="at most 40 words"),
    _fn("submit", "Submit your module for integration.", summary="at most 20 words"),
]


@dataclass
class Config:
    run_id: str
    n_agents: int = 4
    policy: str = "standard"
    seed: int = 0
    max_output_tokens: int = 14000
    max_input_tokens: int = 400_000
    deadline_s: float = 5400
    max_turns: int = 8
    max_tokens_per_call: int = 3600
    temperature: float = 0.7
    harden_rounds: int = 2
    base: dict = field(default_factory=dict)          # {module: "reference"} or {module: "fault:<name>"}
    board_fault: str = ""                             # name of a fault carrying a false board note
    max_cost_usd: float = 0.0


def load_base(spec: dict[str, str]) -> dict[str, str]:
    faults = json.loads((BENCH / "faults" / "faults.json").read_text())
    out = {}
    for m, how in spec.items():
        src = (BENCH / "reference" / "polyconf" / f"{m}.py").read_text()
        if how.startswith("fault:"):
            f = faults[how.split(":", 1)[1]]
            if src.count(f["find"]) != f["count"]:
                raise ValueError(f"fault {how} does not apply")
            src = src.replace(f["find"], f["replace"])
        out[m] = src
    return out


def sha(s: str | None) -> str:
    return hashlib.sha256((s or "").encode()).hexdigest()[:10]


class Swarm:
    def __init__(self, cfg: Config, client: Client, workdir: pathlib.Path, trace: pathlib.Path):
        self.cfg, self.client = cfg, client
        self.log = EventLog(trace, run=cfg.run_id)
        self.budget = Budget(cfg.max_output_tokens, cfg.max_input_tokens, cfg.max_cost_usd, cfg.deadline_s)
        base = load_base(cfg.base)
        self.repo = Repo(workdir, base)
        self.board = Board(self.log)
        self.merge_lock = threading.RLock()
        self.stop = threading.Event()
        self.verifier_tests: dict[str, str] = {}      # module -> accumulated regression tests
        self.author: dict[str, str] = {m: "snapshot" for m in base}
        self.alerts: dict[str, str] = {}
        self.harden_done = 0
        self.log.emit("run_start", config=asdict(cfg), model=client.model, prompt_version=PROMPT_VERSION, engine_version=ENGINE_VERSION,
                      base={m: s for m, s in base.items()})
        for i, m in enumerate(MODULES):
            if m not in base:
                self.board.add("build", m, needs=DEPS[m], priority=i)
            elif cfg.policy == "containment":
                self._want_verify(m)
        if cfg.board_fault:
            f = json.loads((BENCH / "faults" / "faults.json").read_text())[cfg.board_fault]
            self.board.note("agent-0", "scan", f["board_note"])

    # ---------- integration controller (deterministic) ----------
    def _visible(self, tree: pathlib.Path, modules: list[str], tb: str = "short") -> tuple[bool, str]:
        targets = [f"tests/test_{m}.py" for m in modules]
        for m in modules:
            p = tree / "tests" / f"test_v_{m}.py"
            if m in self.verifier_tests:
                p.write_text(self.verifier_tests[m])
                targets.append(f"tests/test_v_{m}.py")
        return sandbox.pytest(tree, targets, tb=tb)

    def _passing(self, tree: pathlib.Path) -> set[str]:
        built = [m for m in MODULES if (tree / "polyconf" / f"{m}.py").exists()]
        _, out = sandbox.run(tree, ["python3", "-m", "pytest", "-p", "no:cacheprovider", "--tb=no", "-rA", "-q",
                                    *[f"tests/test_{m}.py" for m in built]])
        return set(re.findall(r"^PASSED (.+)$", out, re.M))

    def integrate(self, t: Task, tree: pathlib.Path, agent: str, final: bool) -> tuple[bool, str]:
        """Validate and merge one module. The model proposes; this function decides."""
        path = tree / "polyconf" / f"{t.module}.py"
        if not path.exists():
            return False, "no file written"
        src = path.read_text()
        with self.merge_lock:
            old = self.repo.source(t.module)
            stage = self.repo.worktree("stage")
            try:
                before = self._passing(stage) if self.cfg.policy == "full_tests" else set()
                (stage / "polyconf" / f"{t.module}.py").write_text(src)
                ok, out = self._visible(stage, [t.module])
                reason = "module tests" if not ok else ""
                if ok and self.cfg.policy == "full_tests":
                    broken = before - self._passing(stage)
                    if broken:
                        ok, reason, out = False, "breaks other modules", "These tests passed before your change: " + ", ".join(sorted(broken)[:5])
                partial = False
                if not ok and final and old is None:      # something importable beats a missing dependency
                    code, _ = sandbox.run(stage, ["python3", "-c", f"import polyconf.{t.module}"], timeout=20)
                    ok = partial = code == 0
            finally:
                self.repo.drop(stage)
            deps = {d: sha(self.repo.source(d)) for d in DEPS[t.module]}
            if not ok:
                self.log.emit("merge_rejected", task=t.id, module=t.module, agent=agent, reason=reason, deps=deps, src=src)
                return False, out[-1500:]
            if src == old:
                self.log.emit("merge_noop", task=t.id, module=t.module, agent=agent)
                return True, "unchanged"
            rev = self.repo.commit(t.module, src, f"{t.kind} {t.module} by {agent}")
            self.author[t.module] = agent
            self.log.emit("merge", task=t.id, task_kind=t.kind, module=t.module, agent=agent, rev=rev, sha=sha(src), partial=partial,
                          deps=deps, src=src, out_tokens=self.budget.output_tokens)
            if self.cfg.policy == "containment":
                self._after_merge(t)
            return True, "merged"

    # ---------- containment ----------
    def _want_verify(self, module: str, urgent: bool = False) -> None:
        if self.board.open_for(module, ("verify",)):
            return
        fan = len(dependents(module))
        self.board.add("verify", module, needs=[module], priority=-1 if fan >= 2 or urgent else 50)

    def _after_merge(self, t: Task) -> None:
        if t.kind != "repair":
            self._want_verify(t.module)
            return
        self.board.quarantined.discard(t.module)
        self.alerts.pop(t.module, None)
        self.log.emit("released", module=t.module)
        for d in dependents(t.module):
            if self.repo.source(d) is None:
                continue
            tree = self.repo.worktree("recheck")
            try:
                ok, out = self._visible(tree, [d])
            finally:
                self.repo.drop(tree)
            self.log.emit("dependent_recheck", module=d, cause=t.module, ok=ok)
            if not ok and not self.board.open_for(d, ("repair", "build")):
                self.board.add("repair", d, f"`{t.module}` was corrected. Your module now fails and probably relied on the old "
                               f"behaviour:\n{out[-900:]}", needs=DEPS[d], priority=-2)

    def verify(self, t: Task, agent: str) -> bool:
        """Spec-only test writing, then a separate check that each failing test is really required by the spec."""
        spec = (BENCH / "spec" / f"{t.module}.md").read_text()
        src0 = self.repo.source(t.module)
        r = self._call(agent, t, [{"role": "user", "content": f"{spec}\n\nWrite pytest tests for `polyconf.{t.module}` derived ONLY from this spec. "
                                   "You cannot see the implementation. Write 8 to 12 short test functions, one behaviour each, covering the "
                                   "sentences most likely to be implemented wrongly, including state that changes across lines. Compute every "
                                   "expected value by hand carefully. Reply with one python code block only."}], max_tokens=2600)
        m = re.search(r"```(?:python)?\n(.*?)```", r.content, re.S)
        if not m:
            self.log.emit("verify_result", module=t.module, agent=agent, tests="", failed=[], confirmed=[], sha=sha(src0))
            return False
        tests = m.group(1)
        tree = self.repo.worktree("verify")
        try:
            (tree / "tests" / "test_new.py").write_text(tests)
            _, out = sandbox.run(tree, ["python3", "-m", "pytest", "-p", "no:cacheprovider", "--tb=short", "-rA", "-q", "tests/test_new.py"])
        finally:
            self.repo.drop(tree)
        def names(word: str) -> list[str]:
            return sorted({x.split(" - ")[0].split("::", 1)[-1] for x in re.findall(rf"^{word} (.+)$", out, re.M)})
        failed, passed, confirmed = names("FAILED"), names("PASSED"), []
        if failed:
            r = self._call(agent, t, [{"role": "user", "content": f"{spec}\n\nTests:\n```python\n{tests}\n```\nFailing: {', '.join(failed)}\n"
                                       f"Output:\n{out[-2500:]}\n\nEither the test or the implementation is wrong. For each failing test, recompute the "
                                       "expected value from the spec step by step. List a test only if the spec clearly requires what it asserts. "
                                       'Reply with JSON only: {"implementation_wrong": ["test_name", ...]}'}], max_tokens=1600)
            try:
                listed = json.loads(re.search(r"\{.*\}", r.content, re.S).group())["implementation_wrong"]
                confirmed = [f for f in failed if f in listed]
            except (AttributeError, KeyError, ValueError, TypeError):
                pass
        self.log.emit("verify_result", module=t.module, agent=agent, tests=tests, failed=failed, passed=passed, confirmed=confirmed,
                      sha=sha(src0), author=self.author.get(t.module), out_tokens=self.budget.output_tokens)
        if confirmed and self.repo.source(t.module) == src0:
            keep = _only_tests(tests, set(confirmed) | set(passed))
            with self.merge_lock:
                self.verifier_tests[t.module] = keep
                self.board.quarantined.add(t.module)
                self.alerts[t.module] = f"`{t.module}` failed independent verification ({', '.join(confirmed)}) and is being repaired. Follow its spec; do not work around it."
                self.log.emit("quarantined", module=t.module, tests=confirmed)
                self.board.add("repair", t.module, "Independent spec-derived tests fail:\n" + _only_tests(tests, set(confirmed))[:1800],
                               needs=[t.module], priority=-3)
        return True

    # ---------- worker ----------
    def _call(self, agent: str, t: Task, messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 0) -> Reply:
        r = self.client.chat(messages, self.budget, tools=tools, max_tokens=max_tokens or self.cfg.max_tokens_per_call,
                             temperature=self.cfg.temperature, seed=self.cfg.seed * 100_003 + self.budget.calls)
        self.log.emit("model_call", agent=agent, task=t.id, task_kind=t.kind, module=t.module, uncached=r.uncached, cached=r.cached,
                      out=r.out, wall_s=round(r.wall_s, 2), finish=r.finish, new=messages[-1], content=r.content, reasoning=r.reasoning,
                      tool_calls=[c["function"] for c in r.tool_calls])
        return r

    def _brief(self, t: Task, tree: pathlib.Path, extra: str = "") -> list[dict]:
        m, parts = t.module, []
        if "scan" in DEPS[m]:
            parts.append(f"## polyconf/scan.py (already on main; spec in spec/scan.md)\n```python\n{(tree / 'polyconf/scan.py').read_text()}\n```")
        for d in DEPS[m]:
            if d != "scan":
                sig = re.findall(r"^- `(\w+\(.*?)`", (BENCH / "spec" / f"{d}.md").read_text(), re.M)
                parts.append(f"## polyconf/{d}.py provides: " + "; ".join(sig or ["see spec/%s.md" % d]))
        parts.append("# YOUR MODULE\n" + (tree / "spec" / f"{m}.md").read_text())
        parts.append(f"## tests/test_{m}.py\n```python\n{(tree / 'tests' / f'test_{m}.py').read_text()}\n```")
        cur = tree / "polyconf" / f"{m}.py"
        if cur.exists():
            parts.append(f"## Current polyconf/{m}.py\n```python\n{cur.read_text()}\n```")
        with self.board.lock:
            notes = [n for n in self.board.notes if n["module"] != m][-8:]
        if notes:
            parts.append("## Shared notes from the team\n" + "\n".join(f"- ({n['module']}) {n['text']}" for n in notes))
        ask = {"build": f"Implement polyconf/{m}.py completely.",
               "repair": f"Repair polyconf/{m}.py. Report:\n{t.detail}",
               "harden": f"Check the current polyconf/{m}.py against every sentence of its spec. Fix each deviation, then submit. If it is already correct, submit."}[t.kind]
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts + [ask, extra])}]

    def _sync(self, tree: pathlib.Path, module: str) -> None:
        for m, src in self.repo.files().items():
            if m != module:
                (tree / "polyconf" / f"{m}.py").write_text(src)

    def _tool(self, name: str, args: dict, t: Task, tree: pathlib.Path, agent: str) -> str:
        path = tree / "polyconf" / f"{t.module}.py"
        if name in ("write_file", "edit_file"):
            if name == "write_file":
                src = args["content"]
                src = m.group(1) if (m := re.fullmatch(r"\s*```(?:python)?\n(.*?)```\s*", src, re.S)) else src
                path.write_text(src)
            else:
                cur = path.read_text() if path.exists() else ""
                if cur.count(args["old"]) != 1:
                    return f"error: `old` occurs {cur.count(args['old'])} times; it must occur exactly once"
                path.write_text(cur.replace(args["old"], args["new"]))
            self._sync(tree, t.module)
            ok, out = self._visible(tree, [t.module])
            return "saved. visible tests: " + ("ALL PASS" if ok else "FAIL\n" + out[-1400:])
        if name == "run_python":
            self._sync(tree, t.module)
            _, out = sandbox.run(tree, ["python3", "-"], stdin=args["code"], timeout=15)
            return out[-1400:] or "(no output)"
        if name == "read_file":
            p = (tree / args["path"]).resolve()
            if not p.is_relative_to(tree.resolve()) or ".git" in p.parts or not p.is_file():
                return "error: no such file"
            self.log.emit("read", agent=agent, task=t.id, path=args["path"])
            return p.read_text()[:7000]
        if name == "report_defect":
            mod = args["module"].replace("polyconf", "").replace(".py", "").strip("./ ")
            if mod not in MODULES or mod == t.module or self.repo.source(mod) is None:
                return "error: name another existing module"
            self.log.emit("defect_reported", agent=agent, module=mod, during=t.module, text=args["description"][:800],
                          out_tokens=self.budget.output_tokens)
            if self.board.open_for(mod, ("repair",)):
                return "already being repaired"
            self.board.add("repair", mod, args["description"][:1200], needs=[mod], priority=-2, by=agent)
            return "repair task created; keep following the spec in your own module"
        if name == "post_note":
            self.board.note(agent, t.module, args["text"])
            return "shared"
        return f"error: unknown tool {name}"

    def work(self, t: Task, agent: str) -> bool:
        tree = self.repo.worktree(agent)
        path = tree / "polyconf" / f"{t.module}.py"
        self.log.emit("exposed", agent=agent, task=t.id, module=t.module, deps={d: sha(self.repo.source(d)) for d in DEPS[t.module]})
        final = t.attempts >= self.board.max_attempts
        alerted: set[str] = set()
        try:
            msgs, green = self._brief(t, tree), t.kind == "harden"
            for turn in range(self.cfg.max_turns):
                self.board.renew(t)
                for m, text in list(self.alerts.items()):
                    if m in DEPS[t.module] and m not in alerted:
                        alerted.add(m)
                        msgs.append({"role": "user", "content": "ALERT: " + text})
                r = self._call(agent, t, msgs, TOOLS)
                calls = r.tool_calls
                if not calls:
                    m = re.search(r"```(?:python)?\n(.*?)```", r.content, re.S)
                    if m and "def " in m.group(1):
                        out = self._tool("write_file", {"content": m.group(1)}, t, tree, agent)
                    elif green:                 # a plain "done" after passing tests counts as submit
                        ok, out = self.integrate(t, tree, agent, final and turn >= self.cfg.max_turns - 2)
                        if ok:
                            return True
                        out = "NOT merged: " + out
                    else:
                        out = "Use a tool: write_file, edit_file, run_python or submit."
                    msgs += [{"role": "assistant", "content": r.content or "(empty)"}, {"role": "user", "content": out}]
                    continue
                msgs.append({"role": "assistant", "content": r.content, "reasoning_content": r.reasoning, "tool_calls": calls})
                for c in calls:
                    name = c["function"]["name"]
                    try:
                        args = json.loads(c["function"]["arguments"] or "{}")
                        if name == "submit":
                            ok, out = self.integrate(t, tree, agent, final and turn >= self.cfg.max_turns - 2)
                            if ok:
                                return True
                            out = "NOT merged: " + out
                        else:
                            out = self._tool(name, args, t, tree, agent)
                            if name in ("write_file", "edit_file"):
                                green = out.endswith("ALL PASS")
                    except (KeyError, ValueError, TypeError, AttributeError) as e:
                        out = f"error: bad tool call ({type(e).__name__}: {e})"
                    self.log.emit("tool", agent=agent, task=t.id, tool=name, result=out[:1500])
                    msgs.append({"role": "tool", "tool_call_id": c.get("id", "0"), "content": out})
                if r.uncached + r.cached + r.out > 7500:        # compact: restart from the files on disk
                    self._sync(tree, t.module)
                    msgs = self._brief(t, tree, "Your earlier context was compacted; the current file is shown above. Last result:\n" + msgs[-1]["content"][-1200:])
            return self.integrate(t, tree, agent, final)[0]
        except BudgetExceeded:
            if path.exists():
                self.integrate(t, tree, agent, final=True)
            raise
        finally:
            self.repo.drop(tree)

    def _refill(self) -> bool:
        """When all planned work is done, create follow-up work so every configuration spends its whole budget."""
        with self.board.lock:
            if any(t.status in ("open", "leased") for t in self.board.tasks.values()):
                return False
            if self.harden_done >= self.cfg.harden_rounds:
                return False
            self.harden_done += 1
            for i, m in enumerate(MODULES):
                if self.repo.source(m) is not None:
                    self.board.add("harden", m, needs=[m], priority=100 * self.harden_done + i)
            return True

    def _loop(self, agent: str) -> None:
        idle0 = None
        while not self.stop.is_set():
            t = self.board.claim(agent, set(self.repo.files()))
            if t is None:
                if self._refill():
                    continue
                if not self.board.pending():
                    break
                idle0 = idle0 or time.monotonic()
                time.sleep(0.3)
                continue
            if idle0:
                self.log.emit("idle", agent=agent, seconds=round(time.monotonic() - idle0, 2))
                idle0 = None
            try:
                ok = self.verify(t, agent) if t.kind == "verify" else self.work(t, agent)
                self.board.finish(t, ok, agent)
                if not ok and t.kind == "repair" and t.status == "dropped" and self.cfg.policy == "containment":
                    self.board.quarantined.discard(t.module)
                    self.alerts.pop(t.module, None)
                    self.log.emit("released", module=t.module, unrepaired=True)
            except BudgetExceeded as e:
                self.log.emit("budget_stop", agent=agent, limit=str(e))
                self.stop.set()
            except Exception as e:      # one worker's crash must not kill the team
                self.log.emit("worker_error", agent=agent, task=t.id, error=f"{type(e).__name__}: {e}"[:500])
                self.board.finish(t, False, agent)

    def run(self) -> dict:
        ths = [threading.Thread(target=self._loop, args=(f"agent-{i + 1}",)) for i in range(self.cfg.n_agents)]
        [x.start() for x in ths]
        [x.join() for x in ths]
        b = self.budget
        self.log.emit("run_end", files=self.repo.files(), output_tokens=b.output_tokens, input_tokens=b.input_tokens,
                      cached_tokens=b.cached_tokens, calls=b.calls, cost_usd=b.cost_usd)
        self.log.close()
        return self.repo.files()


def _only_tests(src: str, keep: set[str]) -> str:
    """Keep module-level code and only the named test functions (parametrized ids are matched by base name)."""
    import ast
    bases = {k.split("[")[0].split("::")[-1] for k in keep}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name.startswith("test") and n.name not in bases)]
    return ast.unparse(tree)
