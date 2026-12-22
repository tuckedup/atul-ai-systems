import pytest
from polyconf.scan import ConfError, Scanner


def test_basic_walk():
    s = Scanner("ab c")
    assert s.peek() == "a" and s.next() == "a" and s.col == 2 and s.line == 1
    assert s.accept("b") and not s.accept("z")
    s.skip_ws()
    assert s.read_ident() == "c" and s.eof()


def test_expect_error():
    with pytest.raises(ConfError) as e:
        Scanner("x").expect("]")
    assert str(e.value) == "1:1: expected ']'"


def test_string_and_number():
    assert Scanner(r'"a\n\u00e9"').read_string() == "a\né"
    assert Scanner("-1_000").read_number() == -1000
    assert Scanner("1e3").read_number() == 1000.0


def test_comment():
    s = Scanner("  # note\nx")
    s.skip_ws(comment="#")
    assert s.peek() == "x" and s.line == 2
