import pytest
from polyconf import ini
from polyconf.scan import ConfError


def err(t):
    with pytest.raises(ConfError) as e:
        ini.loads(t)
    return e.value.line, e.value.col, e.value.msg


@pytest.mark.parametrize("t,want", [
    ("", {}), ("a = 1", {"a": 1}), ("a: b", {"a": "b"}), ("a = b:c", {"a": "b:c"}), ("a : b=c", {"a": "b=c"}),
    ("[s]\nx=1\n[t]\ny=2\n[s]\nz=3", {"s": {"x": 1, "z": 3}, "t": {"y": 2}}),
    ("[a.b]\nc.d = 1", {"a": {"b": {"c": {"d": 1}}}}),
    ("# c\n  ; d\na=1", {"a": 1}), ("a = x # c", {"a": "x"}), ("a = x#c;d", {"a": "x#c;d"}), ("a = x ;c", {"a": "x"}),
    ("a =", {"a": ""}), ("a = # c", {"a": ""}), ("a = Yes\nb = OFF\nc = tRue", {"a": True, "b": False, "c": True}),
    ("a = 012\nb = 1.2.3\nc = 1_000\nd = -1e2", {"a": "012", "b": "1.2.3", "c": 1000, "d": -100.0}),
    ('a = "x # y\\n" # c', {"a": "x # y\n"}), ("a = 'q'", {"a": "q"}), ("a = hello  world  ", {"a": "hello  world"}),
    ("[ s ]\na=1", {"s": {"a": 1}}), ("[s] # c\na=1", {"s": {"a": 1}}), ("[e]", {"e": {}}), ('a = say "hi"', {"a": 'say "hi"'})])
def test_loads(t, want):
    got = ini.loads(t)
    assert got == want and repr(got) == repr(want)


@pytest.mark.parametrize("t,want", [
    ("a=1\na=2", (2, 1, "duplicate key")),
    ("[s]\n\n  a=1\n  a=2", (4, 3, "duplicate key")),
    ("abc", (1, 4, "expected '='")),
    ("x=1\nabc  \n", (2, 6, "expected '='")),
    ("[s\na=1", (1, 3, "expected ']'")),
    ("x=1\n[s", (2, 3, "expected ']'")),
    ("[s] x", (1, 5, "trailing data")),
    ('a = "x" y', (1, 9, "trailing data")),
    ('b=1\na = "x" y', (2, 9, "trailing data")),
    ("a=1\n[a]", (2, 2, "duplicate key")),
    ("a=1\na.b=2", (2, 1, "duplicate key")),
    ('k=1\nj = "abc', (2, 5, "unterminated string")),
    ("k=1\n = 2", (2, 2, "expected identifier"))])
def test_errors(t, want):
    assert err(t) == want


@pytest.mark.parametrize("d", [
    {}, {"a": 1}, {"a": "true"}, {"a": "12"}, {"a": " x "}, {"a": "x # y"}, {"a": "x#y"}, {"a": '"q"'}, {"a": ""}, {"a": "l1\nl2"},
    {"a": "é"}, {"a": True, "s": {"b": 1.5, "t": {"c": "x"}}}, {"s": {"t": {"u": {}}}}, {"a": "012"}, {"a": "; c"}, {"a": "back\\slash"}])
def test_roundtrip(d):
    assert ini.loads(ini.dumps(d)) == d


def test_dumps_layout():
    d = {"s": {"t": {"c": 1}, "k": "v"}, "a": True, "n": {"m": {"z": "1"}}}
    assert ini.dumps(d) == 'a = true\n\n[s]\nk = v\n\n[s.t]\nc = 1\n\n[n.m]\nz = "1"\n'


def test_dumps_no_leading_blank():
    assert ini.dumps({"s": {"a": 1}}) == "[s]\na = 1\n" and ini.dumps({}) == ""


@pytest.mark.parametrize("d", [{"a": None}, {"s": {"a": [1]}}])
def test_dumps_typeerror(d):
    with pytest.raises(TypeError):
        ini.dumps(d)
