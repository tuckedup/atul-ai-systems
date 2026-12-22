"""Scripted model used ONLY to test the harness. Its output is never reported as an experimental result."""
import json
import re

from swarmlab.grade import BENCH
from swarmlab.inference import Reply


def ref(m):
    return (BENCH / "reference" / "polyconf" / f"{m}.py").read_text()


class MockClient:
    model = "mock"

    def __init__(self, sources=None, tokens=100, verify_tests=None, confirm=()):
        self.sources, self.tokens, self.verify_tests, self.confirm = sources or {}, tokens, verify_tests or {}, list(confirm)
        self.prompts = []

    def chat(self, messages, budget, *, tools=None, max_tokens=0, temperature=0, seed=None):
        granted = budget.reserve(self.tokens)
        budget.add(10, 0, self.tokens, 0.0)
        budget.release(granted)
        self.prompts.append(messages)
        text = messages[-1]["content"]
        calls, content = [], ""
        if tools is None:
            if "implementation_wrong" in text:
                content = json.dumps({"implementation_wrong": self.confirm})
            else:
                m = re.search(r"tests for `polyconf\.(\w+)`", text).group(1)
                content = "```python\n" + self.verify_tests.get(m, "def test_ok():\n    assert True\n") + "```"
        else:
            brief = messages[1]["content"]
            m = re.search(r"(?:Implement|Repair|Check the current) polyconf/(\w+)\.py", brief)
            last = messages[-1]
            if last["role"] == "tool" or "Check the current" in brief:
                name, args = "submit", {"summary": "done"}
            else:
                name, args = "write_file", {"content": self.sources.get(m.group(1), ref(m.group(1)))}
            calls = [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        return Reply(content, "", calls, "stop", 10, 0, self.tokens, 0.0, {})
