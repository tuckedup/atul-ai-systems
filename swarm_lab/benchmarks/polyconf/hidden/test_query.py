import copy
import pytest
from polyconf import query
from polyconf.scan import ConfError

D = {"s": [{"n": "a", "p": 80, "t": True}, {"n": "b", "p": 443, "x": {"n": "deep"}}, {"n": "c"}],
     "m": {"x y": 1, "k": {"n": 5}}, "l": [10, 20, 30, 40], "z": None}


@pytest.mark.parametrize("p,want", [
    ("m.k.n", [5]), ('m."x y"', [1]), ('m["x y"]', [1]), ("l[0]", [10]), ("l[-1]", [40]), ("l[9]", []), ("l[1:3]", [20, 30]),
    ("l[:2]", [10, 20]), ("l[-2:]", [30, 40]), ("l[*]", [10, 20, 30, 40]), ("s.*.n", ["a", "b", "c"]), ("m.*", [1, {"n": 5}]),
    ("s[*].p", [80, 443]), ("nope.x", []), ("z", [None]), ("s[?p > 80].n", ["b"]), ("s[?p>=80 && t].n", ["a"]),
    ("s[?n=='c' || p==80].n", ["a", "c"]), ("s[?x].n", ["b"]), ("s[?x.n == 'deep'].n", ["b"]), ("s[?p != 80].n", ["b"]),
    ("s[?t == 1].n", []), ("s[?t == true].n", ["a"]), ("s[?n > 5].n", []), ("s[?n > 'a'].n", ["b", "c"]),
    ("s[?(n=='a' || n=='b') && p > 100].n", ["b"]), ("s[?n=='a' || n=='b' && p > 1000].n", ["a"]), ("s[ ? n == 'a' ].n", ["a"]),
    ("..n", ["a", "b", "deep", "c", 5]), ("s..n", ["a", "b", "deep", "c"]), ("m[?n==5].n", [5]), ("l.a", []), ("m[0]", [])])
def test_select(p, want):
    got = query.select(D, p)
    assert got == want and repr(got) == repr(want)


@pytest.mark.parametrize("p,want", [
    ("", (1, 1, "unexpected token")), ("a.", (1, 3, "unexpected token")), ("a[", (1, 3, "unexpected token")), ("a[1", (1, 4, "expected ']'")),
    ("a[?b ==]", (1, 8, "unexpected token")), ("a b", (1, 3, "unexpected token")), ("a[1.5]", (1, 3, "unexpected token")),
    ("a[?b == zz]", (1, 9, "unexpected token")), ("a['x", (1, 3, "unterminated string")), ("a[?(b]", (1, 6, "expected ')'"))])
def test_errors(p, want):
    with pytest.raises(ConfError) as e:
        query.select({}, p)
    assert (e.value.line, e.value.col, e.value.msg) == want


def test_get():
    assert query.get(D, "l[1]") == 20 and query.get(D, "q", 7) == 7 and query.get(D, "z", 7) is None


def test_assign():
    before = copy.deepcopy(D)
    assert query.assign(D, "m.k.n", 6)["m"]["k"]["n"] == 6
    assert query.assign(D, "new.a.b", 1)["new"] == {"a": {"b": 1}}
    assert query.assign(D, "l[-1]", 0)["l"] == [10, 20, 30, 0]
    assert query.assign(D, 's[0]["q r"]', 1)["s"][0]["q r"] == 1
    assert D == before


def test_assign_index_error():
    with pytest.raises(IndexError):
        query.assign(D, "l[9]", 1)


@pytest.mark.parametrize("p", ["l[*]", "..n", "l[0:1]", "s[?n].n"])
def test_assign_bad(p):
    with pytest.raises(ConfError) as e:
        query.assign(D, p, 1)
    assert (e.value.line, e.value.col, e.value.msg) == (1, 1, "cannot assign")
