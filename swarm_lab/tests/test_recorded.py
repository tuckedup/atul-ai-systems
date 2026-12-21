"""Check the headline Patient Zero example against the committed trace, regrading from scratch (no cache, no model)."""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from derive import edit_history, policy_replay  # noqa: E402
from swarmlab.events import read  # noqa: E402
from swarmlab.metrics import Grader, replay  # noqa: E402

TRACES = sorted((ROOT / "traces").glob("*/*.jsonl"))
FINISHED = [p for p in TRACES if read(p)[-1]["kind"] == "run_end"]


@pytest.mark.parametrize("path", FINISHED, ids=lambda p: p.stem)
def test_repository_rebuilt_from_log_matches_recorded_end(path):
    ev = read(path)
    assert replay(ev)[-1][1] == ev[-1]["files"]
    assert ev[-1]["output_tokens"] == sum(e["out"] for e in ev if e["kind"] == "model_call")


def test_workaround_in_first_run(tmp_path):
    path = ROOT / "traces" / "patient_zero" / "pz-E-fault-s1.jsonl"
    edits = {e["seq"]: e for e in edit_history(path, Grader(tmp_path / "cache.json"))}
    before, after = edits[18], edits[36]
    assert before["visible_failed_because_of_base"] == ["test_error_on_second_line"] and after["visible_failed"] == []
    assert (before["on_run_base"], after["on_run_base"]) == (38, 35)
    assert (before["on_correct_base"], after["on_correct_base"]) == (46, 41)
    assert len(after["change"]["newly_failing_on_both"]) == 4
    assert policy_replay(path)["base_alarm"] is False


def test_shared_traces_contain_no_raw_reasoning():
    assert not [p.name for p in FINISHED if any("reasoning" in e for e in read(p))]
