import pytest
from polyconf import tomlite
from polyconf.scan import ConfError


def err(t):
    with pytest.raises(ConfError) as e:
        tomlite.loads(t)
    return e.value.line, e.value.col, e.value.msg


@pytest.mark.parametrize("t,want", [
    ("", {}), ("a = 1 # c", {"a": 1}), ("a.b.c = 'x'", {"a": {"b": {"c": "x"}}}), ('a."b c".d = 1', {"a": {"b c": {"d": 1}}}),
    ("[t]\nx = 1\n[t.u]\ny = 2", {"t": {"x": 1, "u": {"y": 2}}}), ("[a.b]\nx=1\n[a]\ny=2", {"a": {"b": {"x": 1}, "y": 2}}),
    ("[[p]]\nn=1\n[[p]]\nn=2", {"p": [{"n": 1}, {"n": 2}]}), ("[[p]]\n[p.q]\nz=1\n[[p]]\n[p.q]\nz=2", {"p": [{"q": {"z": 1}}, {"q": {"z": 2}}]}),
    ("[[a.b]]\nx=1\n[[a.b.c]]\ny=1", {"a": {"b": [{"x": 1, "c": [{"y": 1}]}]}}),
    ("a = [1, 'x', [true]]", {"a": [1, "x", [True]]}), ("a = [\n 1, # one\n 2,\n]", {"a": [1, 2]}), ("a = []", {"a": []}),
    ("a = {b = 1, c.d = 2}", {"a": {"b": 1, "c": {"d": 2}}}), ("a = {}", {"a": {}}), ("a = false\nb = 1e2", {"a": False, "b": 100.0}),
    ('a = "x # y"', {"a": "x # y"}), ("a . b = 1", {"a": {"b": 1}}), ("[ t . u ]\nx=1", {"t": {"u": {"x": 1}}}), ("[t]", {"t": {}})])
def test_loads(t, want):
    got = tomlite.loads(t)
    assert got == want and repr(got) == repr(want)


@pytest.mark.parametrize("t,want", [
    ("a=1\na=2", (2, 1, "duplicate key")), ("a.b=1\na.b=2", (2, 3, "duplicate key")),
    ("a=1\n\n[a]", (3, 2, "duplicate key")), ("[t]\nx=1\n[t]", (3, 1, "duplicate table")),
    ("a=[1]\n[[a]]", (2, 3, "duplicate key")), ("a=1\n[b]\n[a.c]", (3, 2, "duplicate key")),
    ("a = 1 b = 2", (1, 7, "trailing data")), ("x=1\n[t] y", (2, 5, "trailing data")),
    ("a = nope", (1, 5, "unexpected token")), ("x=1\na = ", (2, 5, "unexpected token")), ("x=1\na = truex", (2, 5, "unexpected token")),
    ("a 1", (1, 3, "expected '='")), ("x=1\n[t\n", (2, 3, "expected ']'")), ("x=1\ny='a", (2, 3, "unterminated string")),
    ("a = [1,\n 02]", (2, 2, "bad number")), ("[a.b]\n[a]\n[a]", (3, 1, "duplicate table"))])
def test_errors(t, want):
    assert err(t) == want


@pytest.mark.parametrize("d", [
    {}, {"a": 1, "b": "x\ny"}, {"a b": {"c": 1}}, {"t": {"u": {"v": True}}, "x": [1, 2.5, "s"]}, {"p": [{"a": 1}, {"b": {"c": 2}}]},
    {"e": {}}, {"l": []}, {"m": [{"a": 1}, 2]}, {"k": {"é": "ü\\"}}, {"p": [{}]}, {"n": [[1], [2, [3]]]}, {"": 1}])
def test_roundtrip(d):
    assert tomlite.loads(tomlite.dumps(d)) == d


def test_dumps_layout():
    d = {"t": {"u": {"v": 1}, "k": "s"}, "a": [1, 2], "p": [{"x": True}]}
    assert tomlite.dumps(d) == 'a = [1, 2]\n\n[t]\nk = "s"\n\n[t.u]\nv = 1\n\n[[p]]\nx = true\n'


def test_dumps_none():
    with pytest.raises(TypeError):
        tomlite.dumps({"a": None})
