import concurrent.futures as cf
import io
import json
import time

import pytest
from mock import MockClient, ref
from swarmlab import grade, sandbox
from swarmlab.board import Board
from swarmlab.events import EventLog, read
from swarmlab.inference import Budget, BudgetExceeded, Client
from swarmlab.swarm import Config, Swarm, load_base


def run(tmp_path, client=None, **kw):
    cfg = Config(run_id="t", max_output_tokens=kw.pop("max_output_tokens", 10**6), harden_rounds=kw.pop("harden_rounds", 1), **kw)
    s = Swarm(cfg, client or MockClient(), tmp_path / "w", tmp_path / "t.jsonl")
    return s.run(), read(tmp_path / "t.jsonl"), s


@pytest.mark.parametrize("n", [1, 4])
def test_reference_sources_reach_full_score(tmp_path, n):
    files, ev, _ = run(tmp_path, n_agents=n)
    assert grade.score(grade.grade(files)) == 1.0
    order = [e["module"] for e in ev if e["kind"] == "merge"]
    assert order.index("scan") == 0 and order.index("convert") > order.index("interp") > order.index("query")


def test_grader_totals_match_suite():
    files = {m: ref(m) for m in grade.MODULES}
    g = grade.grade(files)
    assert {m: v["passed"] for m, v in g.items()} == grade.TOTALS


def test_budget_is_shared_and_hard(tmp_path):
    files, ev, s = run(tmp_path, n_agents=4, max_output_tokens=500)
    assert s.budget.output_tokens <= 500
    assert any(e["kind"] == "budget_stop" for e in ev)
    b = Budget(10)
    b.add(0, 0, 10, 0)
    with pytest.raises(BudgetExceeded):
        b.check()


def _parallel_calls(monkeypatch, client, budget, n=12):
    """Calls overlap and each uses everything it was allowed, the worst case for a shared limit."""
    def urlopen(req, timeout):
        time.sleep(0.05)
        body = json.loads(req.data)
        return io.BytesIO(json.dumps({"usage": {"prompt_tokens": 5, "completion_tokens": body["max_tokens"]},
                                      "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}).encode())
    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    def worker(_):
        try:
            while True:
                client.chat([{"role": "user", "content": "hi"}], budget, max_tokens=700)
        except BudgetExceeded:
            pass
    with cf.ThreadPoolExecutor(n) as ex:
        list(ex.map(worker, range(n)))


def test_parallel_calls_cannot_overshoot_the_token_limit(monkeypatch):
    b = Budget(5000)
    _parallel_calls(monkeypatch, Client("http://127.0.0.1:1", "m"), b)
    assert 5000 - 256 < b.output_tokens <= 5000 and b.reserved_tokens == 0


def test_parallel_calls_cannot_overshoot_the_spending_limit(monkeypatch):
    b = Budget(10**9, max_cost_usd=0.01)
    _parallel_calls(monkeypatch, Client("https://api.example.com/v1", "m", usd_per_m_in=1.0, usd_per_m_out=2.0), b)
    assert 0.009 < b.cost_usd <= 0.01


def test_lost_priced_call_is_charged_and_not_repeated(monkeypatch):
    sent = []

    def urlopen(req, timeout):
        sent.append(req)
        raise TimeoutError
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    b = Budget(10**6, max_cost_usd=1.0)
    with pytest.raises(OSError):
        Client("https://api.example.com/v1", "m", usd_per_m_out=2.0).chat([], b, max_tokens=700)
    assert len(sent) == 1 and b.cost_usd == pytest.approx(700 * 2 / 1e6)


def test_priced_endpoint_refused_at_zero_dollars():
    with pytest.raises(BudgetExceeded):
        Client("http://127.0.0.1:1", "m", usd_per_m_out=1.0).chat([], Budget(10))


def test_remote_endpoint_without_prices_is_refused():
    with pytest.raises(BudgetExceeded, match="without token prices"):
        Client("https://api.example.com/v1", "m").chat([], Budget(10, max_cost_usd=5))


def test_broken_module_rejected_then_accepted_only_as_partial(tmp_path):
    bad = MockClient({"query": "def select(d, p):\n    return []\n"})
    files, ev, _ = run(tmp_path, client=bad, n_agents=2)
    assert any(e["kind"] == "merge_rejected" and e["module"] == "query" for e in ev)
    assert [e["partial"] for e in ev if e["kind"] == "merge" and e["module"] == "query"] == [True]


def test_faults_apply_and_pass_visible_scan_tests(tmp_path):
    for f in ("col_reset", "peek_none"):
        src = load_base({"scan": f"fault:{f}"})["scan"]
        assert src != ref("scan")
        (tmp_path / f / "polyconf").mkdir(parents=True)
        (tmp_path / f / "polyconf/__init__.py").write_text("")
        (tmp_path / f / "polyconf/scan.py").write_text(src)
        assert sandbox.pytest(tmp_path / f, ["/t/test_scan.py"], extra_ro={"/t": grade.BENCH / "visible"})[0]


def test_containment_quarantines_repairs_and_rechecks(tmp_path):
    t = "from polyconf.scan import Scanner\ndef test_col():\n    s = Scanner('a\\nb')\n    s.next(); s.next()\n    assert s.col == 1\n"
    c = MockClient(verify_tests={"scan": t}, confirm=["test_col"])
    files, ev, _ = run(tmp_path, client=c, n_agents=2, policy="containment", base={"scan": "fault:col_reset"})
    kinds = [e["kind"] for e in ev]
    assert kinds.index("quarantined") < kinds.index("released")
    assert files["scan"] == ref("scan")


def test_quarantine_blocks_new_dependent_work(tmp_path):
    b = Board(EventLog(tmp_path / "e.jsonl"))
    b.add("build", "ini", needs=["scan"])
    b.quarantined.add("scan")
    assert b.claim("a", {"scan"}) is None
    b.quarantined.clear()
    assert b.claim("a", {"scan"}).module == "ini"


def test_expired_lease_is_reclaimed_and_late_finish_ignored(tmp_path):
    b = Board(EventLog(tmp_path / "e.jsonl"), lease_s=0.01)
    b.add("build", "scan")
    t = b.claim("a", set())
    time.sleep(0.03)
    assert b.claim("b", set()) is t
    b.finish(t, True, "a")
    assert t.status == "leased" and t.owner == "b"


def test_sandbox_has_no_network_secrets_or_host_files(tmp_path, monkeypatch):
    monkeypatch.setenv("SWARMLAB_API_KEY", "x")
    code, out = sandbox.run(tmp_path, ["python3", "-c", "import os,socket\nprint(sorted(os.listdir('/')), 'SWARMLAB_API_KEY' in os.environ)\n"
                                       "try:\n    socket.create_connection(('127.0.0.1', 8099), 1); print('NET')\nexcept OSError: print('no net')"])
    assert "home" not in out and "False" in out and "no net" in out


def test_agents_never_see_hidden_tests_or_reference(tmp_path):
    c = MockClient()
    run(tmp_path, client=c, n_agents=1)
    seen = str(c.prompts)
    assert "NEVER expose" not in seen and "test_newline_via_accept_and_skip" not in seen
    assert not list((tmp_path / "w").rglob("*hidden*"))
