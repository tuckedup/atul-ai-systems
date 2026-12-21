import copy
import pytest
from polyconf.interp import interpolate
from polyconf.scan import ConfError


@pytest.mark.parametrize("d,want", [
    ({"a": 1, "b": "${a}"}, 1), ({"a": 1, "b": "x${a}y"}, "x1y"), ({"a": True, "b": "${a}!"}, "true!"), ({"a": None, "b": "${a}!"}, "null!"),
    ({"a": None, "b": "${a}"}, None), ({"a": {"c": "${d}"}, "d": 2, "b": "${a}"}, {"c": 2}), ({"a": [1, 2], "b": "${a[1]}"}, 2),
    ({"b": "${q:-z}"}, "z"), ({"b": "${q:-}"}, ""), ({"b": "${q:-5}"}, "5"), ({"a": 1, "b": "${q:-<${a}>}"}, "<1>"), ({"a": 1, "b": "${a:-z}"}, 1),
    ({"a": 1, "b": "${q:-${a}}"}, "1"), ({"b": "${q:-${r:-s}}"}, "s"),
    ({"b": "$$x $y $"}, "$x $y $"), ({"b": "$${a}"}, "${a}"), ({"a": "${c}", "c": "${d}", "d": 4, "b": "${a}"}, 4), ({"b": [{"k": "${a}"}], "a": 3}, [{"k": 3}]),
    ({"a": 1, "b": "${a}${a}"}, "11"), ({"a": 1.5, "b": "v${a}"}, "v1.5")])
def test_basic(d, want):
    before = copy.deepcopy(d)
    got = interpolate(d)["b"]
    assert got == want and type(got) is type(want) and d == before


def test_env():
    d = {"a": "${env:H}", "b": "${env:Q:-d}", "c": "<${env:H}>"}
    assert interpolate(d, {"H": "h"}) == {"a": "h", "b": "d", "c": "<h>"}


def test_env_never_os(monkeypatch):
    monkeypatch.setenv("ZZ", "1")
    with pytest.raises(ConfError):
        interpolate({"a": "${env:ZZ}"})


def test_keys_untouched():
    assert interpolate({"${a}": 1, "a": 2}) == {"${a}": 1, "a": 2}


@pytest.mark.parametrize("d,want", [
    ({"a": "${a}"}, (1, 1, "interpolation cycle")), ({"a": "${b}", "b": "x${a}"}, (1, 1, "interpolation cycle")),
    ({"a": "x ${q}"}, (1, 3, "undefined reference q")), ({"a": "l1\n ${q.r}"}, (2, 2, "undefined reference q.r")),
    ({"a": "ab${q"}, (1, 3, "unterminated reference")), ({"a": "ab\n\n${q"}, (3, 1, "unterminated reference"))])
def test_errors(d, want):
    with pytest.raises(ConfError) as e:
        interpolate(d)
    assert (e.value.line, e.value.col, e.value.msg) == want


def test_container_in_text():
    with pytest.raises(TypeError):
        interpolate({"a": [1], "b": "x${a}"})


def test_same_ref_twice_not_cycle():
    assert interpolate({"a": "${c}", "b": "${c}", "c": "${d}", "d": 1}) == {"a": 1, "b": 1, "c": 1, "d": 1}
