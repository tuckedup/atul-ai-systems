import pytest
from polyconf import ini
from polyconf.scan import ConfError


def test_loads():
    assert ini.loads("top = 1\n[a.b]\nx = yes ; c\ny: hello world\nz = 'q'\n") == {
        "top": 1, "a": {"b": {"x": True, "y": "hello world", "z": "q"}}}


def test_missing_separator():
    with pytest.raises(ConfError) as e:
        ini.loads("abc")
    assert (e.value.line, e.value.col, e.value.msg) == (1, 4, "expected '='")


def test_dumps():
    assert ini.dumps({"s": {"t": {"c": 1}, "k": "v"}, "a": True}) == "a = true\n\n[s]\nk = v\n\n[s.t]\nc = 1\n"
    assert ini.loads(ini.dumps({"a": "12", "b": " x "})) == {"a": "12", "b": " x "}
