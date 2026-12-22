import json
import pytest
from polyconf import jsonc
from polyconf.scan import ConfError


def err(t):
    with pytest.raises(ConfError) as e:
        jsonc.loads(t)
    return e.value.line, e.value.col, e.value.msg


@pytest.mark.parametrize("t,want", [
    ("1", 1), (" true ", True), ("null", None), ('"a"', "a"), ("[]", []), ("{}", {}), ("[1,2,]", [1, 2]),
    ('{"a":1,}', {"a": 1}), ("// c\n[1, // x\n 2 /* y */]", [1, 2]), ('{"a":{"b":[true,false,null]}}', {"a": {"b": [True, False, None]}}),
    ("/* a\n b */ 3 // end", 3), ('{"a" /*k*/ : /*v*/ -1.5e1}', {"a": -15.0}), ('"// not"', "// not"), ("[1_000]", [1000])])
def test_loads(t, want):
    got = jsonc.loads(t)
    assert got == want and type(got) is type(want)


@pytest.mark.parametrize("t,want", [
    ('{"a":1, "a":2}', (1, 9, "duplicate key")),
    ('{\n  "a": 1,\n  "a": 2\n}', (3, 3, "duplicate key")),
    ("1 2", (1, 3, "trailing data")),
    ("[1]\n\n x", (3, 2, "trailing data")),
    ("[1, /* abc", (1, 5, "unterminated comment")),
    ("[1,\n /* abc", (2, 2, "unterminated comment")),
    ("", (1, 1, "unexpected token")),
    ("[1,\n  ?]", (2, 3, "unexpected token")),
    ("'a'", (1, 1, "unexpected token")),
    ("[,]", (1, 2, "unexpected token")),
    ("{,}", (1, 2, "unexpected token")),
    ("[1,,2]", (1, 4, "unexpected token")),
    ("tru", (1, 1, "unexpected token")),
    ("truex", (1, 1, "unexpected token")),
    ('{"a" 1}', (1, 6, "expected ':'")),
    ('{\n"a"\n1}', (3, 1, "expected ':'")),
    ("[1 2]", (1, 4, "expected ',' or ']'")),
    ("[1,\n2\n3]", (3, 1, "expected ',' or ']'")),
    ('{"a":1 "b":2}', (1, 8, "expected ',' or '}'")),
    ("[\n\n012]", (3, 1, "bad number")),
    ('[\n "a\\q"]', (2, 4, "bad escape")),
    ('[\n "abc', (2, 2, "unterminated string")),
    ("[1", (1, 3, "expected ',' or ']'")),
    ("[1,", (1, 4, "unexpected token")),
    ('{a:1}', (1, 2, "unexpected token"))])
def test_errors(t, want):
    assert err(t) == want


@pytest.mark.parametrize("v", [{}, [], {"a": []}, {"a": {}, "b": [1, {"c": None}]}, "é\n", [1.5, True]])
@pytest.mark.parametrize("indent", [2, 4])
def test_dumps(v, indent):
    assert jsonc.dumps(v, indent) == json.dumps(v, indent=indent, ensure_ascii=False)
    assert jsonc.loads(jsonc.dumps(v)) == v
