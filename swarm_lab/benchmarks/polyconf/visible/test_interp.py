import pytest
from polyconf.interp import interpolate
from polyconf.scan import ConfError


def test_basic():
    assert interpolate({"a": 1, "b": "${a}", "c": "x${a}", "d": "${q:-z}", "e": "$$"}) == {"a": 1, "b": 1, "c": "x1", "d": "z", "e": "$"}
    assert interpolate({"a": "${env:H}"}, {"H": "h"}) == {"a": "h"}


def test_undefined():
    with pytest.raises(ConfError) as e:
        interpolate({"a": "x ${q}"})
    assert (e.value.line, e.value.col, e.value.msg) == (1, 3, "undefined reference q")
