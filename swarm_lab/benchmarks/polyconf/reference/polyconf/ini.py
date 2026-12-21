import json
import re

from .scan import ConfError, Scanner

_BOOL = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}


def _typed(raw):
    if raw.lower() in _BOOL:
        return _BOOL[raw.lower()]
    if raw and raw[0] in "+-0123456789":
        s = Scanner(raw)
        try:
            v = s.read_number()
            if s.eof():
                return v
        except ConfError:
            pass
    return raw


def _trail(s):
    s.skip_ws(newlines=False)
    if s.peek() not in ("", "\n", "#", ";"):
        raise s.error("trailing data")
    while s.peek() not in ("", "\n"):
        s.next()


def _path(s):
    parts = []
    while True:
        line, col = s.line, s.col
        parts.append((s.read_ident(), line, col))
        if not s.accept("."):
            return parts


def _descend(node, parts, s):
    for name, line, col in parts:
        node = node.setdefault(name, {})
        if not isinstance(node, dict):
            raise s.error("duplicate key", line, col)
    return node


def _bare(s):
    out = []
    while s.peek() not in ("", "\n"):
        if s.peek() in "#;" and (not out or out[-1] in " \t\r"):
            break
        out.append(s.next())
    return "".join(out).strip()


def loads(text):
    s, root = Scanner(text), {}
    section = root
    while True:
        s.skip_ws()
        if s.eof():
            return root
        if s.peek() in "#;":
            _trail(s)
        elif s.accept("["):
            s.skip_ws(newlines=False)
            parts = _path(s)
            s.skip_ws(newlines=False)
            s.expect("]")
            _trail(s)
            section = _descend(root, [(parts[0])] + parts[1:], s)
        else:
            parts = _path(s)
            key_line, key_col = parts[0][1:]
            s.skip_ws(newlines=False)
            if not (s.accept("=") or s.accept(":")):
                raise s.error("expected '='")
            s.skip_ws(newlines=False)
            if s.peek() and s.peek() in "\"'":
                value = s.read_string()
                _trail(s)
            else:
                value = _typed(_bare(s))
                _trail(s)
            node = _descend(section, parts[:-1], s)
            if parts[-1][0] in node:
                raise s.error("duplicate key", key_line, key_col)
            node[parts[-1][0]] = value


def _scalar(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        safe = v == v.strip() and v and v[0] not in "\"'#;" and not re.search(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]|\s[#;]", v)
        if safe and type(_typed(v)) is str:
            return v
        return json.dumps(v, ensure_ascii=False)
    raise TypeError(f"cannot write {type(v).__name__} to ini")


def dumps(data):
    out = []

    def emit(node, path):
        scalars = [(k, v) for k, v in node.items() if not isinstance(v, dict)]
        if path and (scalars or not node):
            if out:
                out.append("")
            out.append(f"[{'.'.join(path)}]")
        out.extend(f"{k} = {_scalar(v)}" for k, v in scalars)
        for k, v in node.items():
            if isinstance(v, dict):
                emit(v, path + [k])

    emit(data, [])
    return "\n".join(out) + "\n" if out else ""
