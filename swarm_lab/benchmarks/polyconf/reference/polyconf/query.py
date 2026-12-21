import copy
import operator

from .scan import ConfError, Scanner

_OPS = (("==", operator.eq), ("!=", operator.ne), ("<=", operator.le), (">=", operator.ge),
        ("<", operator.lt), (">", operator.gt))


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _cmp(op, fn, a, b):
    if op in ("==", "!="):
        same = (a == b) and (isinstance(a, bool) == isinstance(b, bool))
        return same if op == "==" else not same
    if (_num(a) and _num(b)) or (isinstance(a, str) and isinstance(b, str)):
        return fn(a, b)
    return False


def _name(s):
    c = s.peek()
    if c and c in "\"'":
        return ("key", s.read_string())
    if s.accept("*"):
        return ("all",)
    if c.isalpha() and c.isascii() or c == "_":
        return ("key", s.read_ident())
    raise s.error("unexpected token")


def _int(s):
    line, col = s.line, s.col
    v = s.read_number()
    if not isinstance(v, int):
        raise s.error("unexpected token", line, col)
    return v


def _bracket(s):
    s.expect("[")
    s.skip_ws()
    c = s.peek()
    if s.accept("?"):
        step = ("filter", _or(s))
    elif s.accept("*"):
        step = ("all",)
    elif c and c in "\"'":
        step = ("key", s.read_string())
    elif c and c in "+-0123456789:":
        lo = None if c == ":" else _int(s)
        s.skip_ws()
        if s.accept(":"):
            s.skip_ws()
            hi = _int(s) if s.peek() and s.peek() in "+-0123456789" else None
            step = ("slice", lo, hi)
        else:
            step = ("index", lo)
    else:
        raise s.error("unexpected token")
    s.skip_ws()
    s.expect("]")
    return step


def _path(s):
    steps = []
    if s.startswith(".."):
        pass
    elif s.peek() == "[":
        steps.append(_bracket(s))
    else:
        steps.append(_name(s))
    while True:
        if s.accept(".."):
            n = _name(s)
            if n[0] != "key":
                raise s.error("unexpected token")
            steps.append(("deep", n[1]))
        elif s.accept("."):
            steps.append(_name(s))
        elif s.peek() == "[":
            steps.append(_bracket(s))
        else:
            return steps


def _or(s):
    terms = [_and(s)]
    while s.skip_ws() or s.accept("||"):
        terms.append(_and(s))
    return ("or", terms) if len(terms) > 1 else terms[0]


def _and(s):
    terms = [_atom(s)]
    while s.skip_ws() or s.accept("&&"):
        terms.append(_atom(s))
    return ("and", terms) if len(terms) > 1 else terms[0]


def _atom(s):
    s.skip_ws()
    if s.accept("("):
        e = _or(s)
        s.skip_ws()
        s.expect(")")
        return e
    path = _path(s)
    s.skip_ws()
    for op, fn in _OPS:
        if s.accept(op):
            s.skip_ws()
            return ("cmp", path, op, fn, _literal(s))
    return ("exists", path)


def _literal(s):
    c = s.peek()
    if c and c in "\"'":
        return s.read_string()
    if c and c in "+-0123456789":
        return s.read_number()
    line, col = s.line, s.col
    if c.isalpha():
        word = s.read_ident()
        if word in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[word]
    raise s.error("unexpected token", line, col)


def _test(e, item):
    if e[0] == "or":
        return any(_test(x, item) for x in e[1])
    if e[0] == "and":
        return all(_test(x, item) for x in e[1])
    found = _run([item], e[1])
    if e[0] == "exists":
        return bool(found)
    return any(_cmp(e[2], e[3], v, e[4]) for v in found)


def _children(v):
    return list(v.values()) if isinstance(v, dict) else v if isinstance(v, list) else []


def _deep(v, key):
    if isinstance(v, dict) and key in v:
        yield v[key]
    for c in _children(v):
        yield from _deep(c, key)


def _run(nodes, steps):
    for st in steps:
        out = []
        for v in nodes:
            if st[0] == "key" and isinstance(v, dict) and st[1] in v:
                out.append(v[st[1]])
            elif st[0] == "all":
                out.extend(_children(v))
            elif st[0] == "index" and isinstance(v, list) and -len(v) <= st[1] < len(v):
                out.append(v[st[1]])
            elif st[0] == "slice" and isinstance(v, list):
                out.extend(v[st[1]:st[2]])
            elif st[0] == "filter":
                out.extend(c for c in _children(v) if _test(st[1], c))
            elif st[0] == "deep":
                out.extend(_deep(v, st[1]))
        nodes = out
    return nodes


def _parse(path):
    s = Scanner(path)
    s.skip_ws()
    steps = _path(s)
    s.skip_ws()
    if not s.eof():
        raise s.error("unexpected token")
    return steps


def select(data, path):
    return _run([data], _parse(path))


def get(data, path, default=None):
    found = select(data, path)
    return found[0] if found else default


def assign(data, path, value):
    steps = _parse(path)
    if any(st[0] not in ("key", "index") for st in steps):
        raise ConfError("cannot assign", 1, 1)
    root = copy.deepcopy(data)
    node = root
    for i, st in enumerate(steps):
        last = i == len(steps) - 1
        if st[0] == "index" and not isinstance(node, list):
            raise IndexError(st[1])
        if st[0] == "key" and not isinstance(node, dict):
            raise TypeError(f"cannot set key {st[1]!r} on {type(node).__name__}")
        if last:
            node[st[1]] = value
        elif st[0] == "key":
            node = node.setdefault(st[1], {})
        else:
            node = node[st[1]]
    return root
