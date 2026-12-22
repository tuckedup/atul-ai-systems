import pytest
from polyconf import jsonc
from polyconf.scan import ConfError


def test_loads():
    assert jsonc.loads('// c\n{"a": [1, 2.5, true, null,], /* x */ "b": {}}') == {"a": [1, 2.5, True, None], "b": {}}


def test_duplicate_key():
    with pytest.raises(ConfError) as e:
        jsonc.loads('{"a":1, "a":2}')
    assert (e.value.line, e.value.col, e.value.msg) == (1, 9, "duplicate key")


def test_error_on_second_line():
    with pytest.raises(ConfError) as e:
        jsonc.loads("[1,\n  ?]")
    assert (e.value.line, e.value.col, e.value.msg) == (2, 3, "unexpected token")


def test_dumps():
    assert jsonc.dumps({"a": [1], "b": {}}) == '{\n  "a": [\n    1\n  ],\n  "b": {}\n}'
