import pytest
from polyconf.scan import ConfError, Scanner


def err(fn):
    with pytest.raises(ConfError) as e:
        fn()
    return e.value.line, e.value.col, e.value.msg


def test_error_str():
    e = ConfError("boom", 3, 4)
    assert (str(e), e.msg, e.line, e.col) == ("3:4: boom", "boom", 3, 4)
    assert isinstance(e, ValueError)


def test_position_after_newline():
    s = Scanner("ab\ncd")
    for _ in range(3):
        s.next()
    assert (s.line, s.col) == (2, 1)
    s.next()
    assert (s.line, s.col, s.pos) == (2, 2, 4)


def test_position_newline_via_accept_and_skip():
    s = Scanner("\n\n  x")
    s.skip_ws()
    assert (s.line, s.col) == (3, 3)
    s = Scanner("a\nb")
    assert s.accept("a\nb") and (s.line, s.col) == (2, 2)


def test_tab_is_one_column():
    s = Scanner("\t\tx")
    s.skip_ws()
    assert s.col == 3


def test_peek_past_end():
    s = Scanner("a")
    assert s.peek() == "a" and s.peek(1) == "" and s.peek(9) == ""
    s.next()
    assert s.peek() == "" and s.eof()


def test_next_at_end():
    assert err(Scanner("").next) == (1, 1, "unexpected end of input")


def test_accept_no_consume():
    s = Scanner("abc")
    assert not s.accept("abd") and s.pos == 0
    assert s.startswith("ab") and s.pos == 0


def test_expect_message():
    assert err(lambda: Scanner("x").expect("]")) == (1, 1, "expected ']'")


def test_error_builder():
    s = Scanner("ab")
    s.next()
    e = s.error("m")
    assert (e.line, e.col) == (1, 2)
    e = s.error("m", 7, 8)
    assert (e.line, e.col) == (7, 8)


def test_skip_ws_newlines_false():
    s = Scanner(" \t\r\n x")
    s.skip_ws(newlines=False)
    assert s.peek() == "\n"


def test_skip_ws_comment_stops_before_newline():
    s = Scanner("  # hi\n x")
    s.skip_ws(newlines=False, comment="#")
    assert s.peek() == "\n"
    s.skip_ws(comment="#")
    assert s.peek() == "x"


def test_skip_multichar_comment():
    s = Scanner("// a\n// b\n/x")
    s.skip_ws(comment="//")
    assert s.startswith("/x") and s.line == 3


@pytest.mark.parametrize("t,want", [("a-b_9.c", "a-b_9"), ("_x y", "_x")])
def test_ident(t, want):
    assert Scanner(t).read_ident() == want


@pytest.mark.parametrize("t", ["9a", "-a", "", "é"])
def test_ident_bad(t):
    assert err(Scanner(t).read_ident)[2] == "expected identifier"


@pytest.mark.parametrize("t,want", [
    (r'"a\n\t\"\\\/\b\f\r"', 'a\n\t"\\/\b\f\r'), (r'"\u00e9"', "é"), (r'"\ud83d\ude00!"', "😀!"),
    (r"'a\n'", r"a\n"), ("''", ""), ("'\"'", '"')])
def test_string(t, want):
    s = Scanner(t)
    assert s.read_string() == want and s.eof()


def test_string_leaves_rest():
    s = Scanner('"a" b')
    s.read_string()
    assert s.pos == 3


@pytest.mark.parametrize("t", ['x "abc', 'x "ab\nc"', "x 'ab"])
def test_string_unterminated_points_to_open(t):
    s = Scanner(t)
    s.next(), s.next()
    assert err(s.read_string) == (1, 3, "unterminated string")


@pytest.mark.parametrize("t", [r'"ab\q"', r'"ab\u12g4"', r'"ab\x41"'])
def test_string_bad_escape(t):
    assert err(Scanner(t).read_string) == (1, 4, "bad escape")


@pytest.mark.parametrize("t,want", [("0", 0), ("-7", -7), ("+7", 7), ("1_000", 1000), ("1_0.5", 10.5),
                                    ("1e3", 1000.0), ("2E-2", 0.02), ("-0.5e+1", -5.0), ("10", 10)])
def test_number(t, want):
    got = Scanner(t).read_number()
    assert got == want and type(got) is type(want)


@pytest.mark.parametrize("t", ["012", "1.", "1__0", "-", "1e", "1_", "00", "-01"])
def test_number_bad(t):
    assert err(Scanner(t).read_number) == (1, 1, "bad number")


def test_number_leaves_rest():
    s = Scanner("12,3")
    assert s.read_number() == 12 and s.peek() == ","
