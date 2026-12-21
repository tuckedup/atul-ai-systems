from mock import MockClient
from swarmlab.metrics import Grader, analyze
from swarmlab.swarm import Config, Swarm


def make(tmp_path, client, **kw):
    cfg = Config(run_id="t", max_output_tokens=10**6, harden_rounds=0, **kw)
    Swarm(cfg, client, tmp_path / "w", tmp_path / "t.jsonl").run()
    return analyze(tmp_path / "t.jsonl", Grader(tmp_path / "g.json"))


def test_fault_without_detection_is_censored_and_inherited(tmp_path):
    from mock import ref
    # a worker that never notices: its jsonc passes the visible line-2 test only by compensating for the fault
    hack = ref("jsonc").replace('raise s.error("unexpected token")', 'raise s.error("unexpected token", s.line, s.col + (s.line > 1))')
    r = make(tmp_path, MockClient({"jsonc": hack}), n_agents=2, base={"scan": "fault:col_reset"})
    pz = r["patient_zero"]
    assert not pz["detected"] and pz["detect_tokens"] is None and not pz["repaired"] and pz["exposed_workers"] >= 1
    assert r["base_damage"]["ini"]["inherited"] and not r["base_damage"]["ini"]["adapted"]
    assert r["base_damage"]["jsonc"]["adapted"]


def test_clean_control_has_no_damage(tmp_path):
    r = make(tmp_path, MockClient(), n_agents=2, base={"scan": "reference"})
    assert r["score"] == 1.0 and not any(d["inherited"] or d["adapted"] for d in r["base_damage"].values())
    assert r["patient_zero"]["scan_edits"] == 0
