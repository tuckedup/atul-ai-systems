import pytest
from polyconf import query
from polyconf.scan import ConfError

D = {"s": [{"n": "a", "p": 80}, {"n": "b", "p": 443}], "m": {"k": {"n": 5}}, "l": [1, 2, 3]}


def test_select():
    assert query.select(D, "m.k.n") == [5]
    assert query.select(D, "s[?p > 80 && n == 'b'].n") == ["b"]
    assert query.select(D, "l[1:]") == [2, 3]
    assert query.select(D, "..n") == ["a", "b", 5]


def test_get_assign():
    assert query.get(D, "l[-1]") == 3 and query.get(D, "zz", 0) == 0
    assert query.assign(D, "m.k.n", 6)["m"]["k"]["n"] == 6 and D["m"]["k"]["n"] == 5


def test_error():
    with pytest.raises(ConfError) as e:
        query.select(D, "l[1")
    assert (e.value.col, e.value.msg) == (4, "expected ']'")
