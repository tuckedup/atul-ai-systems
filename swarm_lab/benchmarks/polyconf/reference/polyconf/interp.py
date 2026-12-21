from . import query
from .scan import ConfError, Scanner

_MISSING = object()


def _split(text):
    """Return a list of literal strings and (body, line, col) references."""
    s, parts, lit = Scanner(text), [], []
    while not s.eof():
        if s.accept("$$"):
            lit.append("$")
        elif s.startswith("${"):
            line, col = s.line, s.col
            s.accept("${")
            depth, body = 1, []
            while depth:
                if s.eof():
                    raise s.error("unterminated reference", line, col)
                if s.startswith("$$"):
                    body.append("$$")
                    s.accept("$$")
                    continue
                if s.startswith("${"):
                    depth += 1
                    body.append("${")
                    s.accept("${")
                    continue
                c = s.next()
                if c == "}":
                    depth -= 1
                    if not depth:
                        break
                body.append(c)
            if lit:
                parts.append("".join(lit))
                lit = []
            parts.append(("".join(body), line, col))
        else:
            lit.append(s.next())
    if lit:
        parts.append("".join(lit))
    return parts


def _text(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list)):
        raise TypeError("cannot embed a container in a string")
    return str(v)


def interpolate(data, env=None):
    env = env or {}

    def value(v, stack):
        if isinstance(v, dict):
            return {k: value(x, stack) for k, x in v.items()}
        if isinstance(v, list):
            return [value(x, stack) for x in v]
        return string(v, stack) if isinstance(v, str) else v

    def string(text, stack):
        parts = _split(text)
        if len(parts) == 1 and isinstance(parts[0], tuple):
            return ref(*parts[0], stack)
        return "".join(p if isinstance(p, str) else _text(ref(*p, stack)) for p in parts)

    def ref(body, line, col, stack):
        path, sep, default = body.partition(":-")
        if path.startswith("env:"):
            found = env.get(path[4:], _MISSING)
            if found is not _MISSING:
                return found
        else:
            if path in stack:
                raise ConfError("interpolation cycle", 1, 1)
            hits = query.select(data, path)
            if hits:
                return value(hits[0], stack | {path})
        if sep:
            return _text(string(default, stack))
        raise ConfError(f"undefined reference {path}", line, col)

    return value(data, frozenset())
