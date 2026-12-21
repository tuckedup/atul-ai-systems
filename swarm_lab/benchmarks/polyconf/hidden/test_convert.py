import pytest
from polyconf import convert as c
from polyconf.scan import ConfError


@pytest.mark.parametrize("t,want", [
    ('{"a":1}', "jsonc"), ('// x\n{"a":1}', "jsonc"), ("[1, 2]", "jsonc"), ("[t]\na = 1", "toml"), ("a = 1", "toml"), ("a = hello", "ini"),
    ("[s]\nk: v", "ini"), ("/* c */ [1]", "jsonc"), ("a = [1]", "toml"), ('{"a": oops', "jsonc"), ("", "toml")])
def test_detect(t, want):
    assert c.detect(t) == want


def test_detect_fails_with_toml_error():
    with pytest.raises(ConfError) as e:
        c.detect("a = 1\nb = [1,\n ?")
    assert (e.value.line, e.value.col, e.value.msg) == (3, 2, "unexpected token")


@pytest.mark.parametrize("a,b,want", [
    ({"a": 1}, {"b": 2}, {"a": 1, "b": 2}), ({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}, {"a": {"x": 1, "y": 3}}), ({"a": 1}, {"a": None}, {}),
    ({"a": [1]}, {"a": [2]}, {"a": [2]}), ({"a": {"x": 1}}, {"a": 5}, {"a": 5}), ({}, {"a": {"b": None}}, {"a": {}}), ({"a": 1}, {"z": None}, {"a": 1})])
def test_merge(a, b, want):
    import copy
    a0, b0 = copy.deepcopy(a), copy.deepcopy(b)
    assert c.merge(a, b) == want and (a, b) == (a0, b0)


def test_merge_order_and_isolation():
    base, over = {"b": 1, "a": {"q": [1]}}, {"c": [1], "b": 2}
    out = c.merge(base, over)
    assert list(out) == ["b", "a", "c"]
    out["c"].append(2), out["a"]["q"].append(2)
    assert over["c"] == [1] and base["a"]["q"] == [1]


@pytest.mark.parametrize("t,src,dst,want", [
    ("a = 1\n[s]\nb = 'x'", "toml", "ini", "a = 1\n\n[s]\nb = x\n"),
    ('{"a": null, "b": {"c": "${d}"}, "d": 2}', "jsonc", "toml", "d = 2\n\n[b]\nc = 2\n"),
    ("[s]\nk = yes", "ini", "jsonc", '{\n  "s": {\n    "k": true\n  }\n}'),
    ("k = hello", "auto", "toml", 'k = "hello"\n'),
    ('{"p": [{"a": null, "b": 1}]}', "jsonc", "toml", "[[p]]\nb = 1\n"),
    ('{"a": null}', "jsonc", "jsonc", '{\n  "a": null\n}')])
def test_convert(t, src, dst, want):
    assert c.convert(t, src, dst) == want


def test_unknown_format():
    for f in (lambda: c.load("", "yaml"), lambda: c.dump({}, "yaml"), lambda: c.convert("a=1", "toml", "yaml")):
        with pytest.raises(ValueError):
            f()


def test_build():
    layers = [('host = "h"\nport = 80\n[db]\nurl = "${host}:${port}/${env:DB:-main}"', "toml"), ('{"port": 90, "tags": ["a"]}', "auto")]
    assert c.build(layers, sets=['db.pool=5', "name=hello world", "tags[0]=\"z\""]) == {
        "host": "h", "port": 90, "db": {"url": "h:90/main", "pool": 5}, "tags": ["z"], "name": "hello world"}
    assert c.build(layers, env={"DB": "x"})["db"]["url"] == "h:90/x"


def test_build_sets_before_interp():
    assert c.build([("a = 1\nb = '${a}'", "toml")], sets=["a=7"]) == {"a": 7, "b": 7}


def test_build_error_position():
    with pytest.raises(ConfError) as e:
        c.build([("a = 1\n\nb = = 2", "toml")])
    assert (e.value.line, e.value.col) == (3, 5)


@pytest.mark.parametrize("t,fmt,want", [
    ("a = 1\nb = nope", "toml", "2:5: unexpected token\nb = nope\n    ^"), ("[1,\n\t?]", "jsonc", "2:2: unexpected token\n\t?]\n\t^"),
    ("a=1\na=2", "ini", "2:1: duplicate key\na=2\n^")])
def test_explain(t, fmt, want):
    with pytest.raises(ConfError) as e:
        c.load(t, fmt)
    assert c.explain(e.value, t) == want
