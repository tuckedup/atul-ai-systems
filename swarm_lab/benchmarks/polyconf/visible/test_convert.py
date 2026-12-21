from polyconf import convert as c


def test_detect():
    assert [c.detect(t) for t in ('{"a":1}', "a = 1", "a = hello")] == ["jsonc", "toml", "ini"]


def test_convert_and_merge():
    assert c.convert('{"a": null, "b": {"c": "${d}"}, "d": 2}', "jsonc", "toml") == "d = 2\n\n[b]\nc = 2\n"
    assert c.merge({"a": {"x": 1}, "z": 1}, {"a": {"y": 2}, "z": None}) == {"a": {"x": 1, "y": 2}}


def test_build():
    assert c.build([("a = 1\nb = '${a}'", "toml")], sets=["a=7"]) == {"a": 7, "b": 7}
