import json

from .scan import Scanner


def _ws(s):
    while True:
        s.skip_ws(comment="//")
        if not s.startswith("/*"):
            return
        line, col = s.line, s.col
        s.accept("/*")
        while not s.accept("*/"):
            if s.eof():
                raise s.error("unterminated comment", line, col)
            s.next()


def _value(s):
    c = s.peek()
    if c == "{":
        return _object(s)
    if c == "[":
        return _array(s)
    if c == '"':
        return s.read_string()
    if c and c in "+-0123456789":
        return s.read_number()
    for word, v in (("true", True), ("false", False), ("null", None)):
        after = s.peek(len(word))
        if s.startswith(word) and not (after.isalnum() or after == "_"):
            s.accept(word)
            return v
    raise s.error("unexpected token")


def _array(s):
    s.next()
    out = []
    _ws(s)
    while not s.accept("]"):
        out.append(_value(s))
        _ws(s)
        if s.accept(","):
            _ws(s)
        elif s.peek() != "]":
            raise s.error("expected ',' or ']'")
    return out


def _object(s):
    s.next()
    out = {}
    _ws(s)
    while not s.accept("}"):
        if s.peek() != '"':
            raise s.error("unexpected token")
        line, col = s.line, s.col
        key = s.read_string()
        if key in out:
            raise s.error("duplicate key", line, col)
        _ws(s)
        s.expect(":")
        _ws(s)
        out[key] = _value(s)
        _ws(s)
        if s.accept(","):
            _ws(s)
        elif s.peek() != "}":
            raise s.error("expected ',' or '}'")
    return out


def loads(text):
    s = Scanner(text)
    _ws(s)
    v = _value(s)
    _ws(s)
    if not s.eof():
        raise s.error("trailing data")
    return v


def dumps(value, indent=2):
    return json.dumps(value, indent=indent, ensure_ascii=False)
