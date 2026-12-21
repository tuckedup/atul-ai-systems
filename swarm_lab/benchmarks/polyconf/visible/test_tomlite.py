import pytest
from polyconf import tomlite
from polyconf.scan import ConfError


def test_loads():
    text = 'a.b = 1\n[t]\nx = [1, "s", # c\n 2]\ny = {k = true}\n[[p]]\nn = 1\n[[p]]\nn = 2\n'
    assert tomlite.loads(text) == {"a": {"b": 1}, "t": {"x": [1, "s", 2], "y": {"k": True}}, "p": [{"n": 1}, {"n": 2}]}


def test_trailing():
    with pytest.raises(ConfError) as e:
        tomlite.loads("a = 1 b = 2")
    assert (e.value.line, e.value.col, e.value.msg) == (1, 7, "trailing data")


def test_dumps():
    assert tomlite.dumps({"t": {"k": "s"}, "a": [1, 2], "p": [{"x": True}]}) == 'a = [1, 2]\n\n[t]\nk = "s"\n\n[[p]]\nx = true\n'
