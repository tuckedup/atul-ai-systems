import json
import re

from .scan import Scanner

_BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")


class _Doc:
    def __init__(self, text):
        self.s = Scanner(text)
        self.root = {}
        self.defined = set()   # ids of explicitly defined tables
        self.arrays = set()    # ids of arrays of tables
        self.frozen = set()    # ids of inline tables
        self.keep = []

    def key(self):
        s, parts = self.s, []
        while True:
            line, col = s.line, s.col
            if s.peek() and s.peek() in "\"'":
                k = s.read_string()
            else:
                k = s.read_ident()
            parts.append((k, line, col))
            s.skip_ws(newlines=False)
            if not s.accept("."):
                return parts
            s.skip_ws(newlines=False)

    def descend(self, node, parts):
        for k, line, col in parts:
            nxt = node.setdefault(k, {})
            if isinstance(nxt, list) and id(nxt) in self.arrays:
                nxt = nxt[-1]
            if not isinstance(nxt, dict) or id(nxt) in self.frozen:
                raise self.s.error("duplicate key", line, col)
            node = nxt
        return node

    def assign(self, node):
        s = self.s
        parts = self.key()
        s.expect("=")
        s.skip_ws(newlines=False)
        value = self.value()
        node = self.descend(node, parts[:-1])
        k, line, col = parts[-1]
        if k in node:
            raise s.error("duplicate key", line, col)
        node[k] = value

    def value(self):
        s = self.s
        c = s.peek()
        if c and c in "\"'":
            return s.read_string()
        if c and c in "+-0123456789":
            return s.read_number()
        if c == "[":
            s.next()
            out = []
            s.skip_ws(comment="#")
            while not s.accept("]"):
                out.append(self.value())
                s.skip_ws(comment="#")
                if s.accept(","):
                    s.skip_ws(comment="#")
                elif s.peek() != "]":
                    raise s.error("expected ',' or ']'")
            return out
        if c == "{":
            s.next()
            out = {}
            self.keep.append(out)
            s.skip_ws(newlines=False)
            if not s.accept("}"):
                while True:
                    self.assign(out)
                    s.skip_ws(newlines=False)
                    if s.accept("}"):
                        break
                    if not s.accept(","):
                        raise s.error("expected ',' or '}'")
                    s.skip_ws(newlines=False)
            self.frozen.add(id(out))
            return out
        for word, v in (("true", True), ("false", False)):
            m = _BARE.match(s.text, s.pos)
            if m and m.group() == word:
                s.accept(word)
                return v
        raise s.error("unexpected token")

    def header(self):
        s = self.s
        line, col = s.line, s.col
        s.next()
        array = s.accept("[")
        s.skip_ws(newlines=False)
        parts = self.key()
        s.expect("]]" if array else "]")
        node = self.descend(self.root, parts[:-1])
        k, kl, kc = parts[-1]
        if array:
            if k in node and id(node[k]) not in self.arrays:
                raise s.error("duplicate key", kl, kc)
            lst = node.setdefault(k, [])
            self.arrays.add(id(lst))
            lst.append({})
            return lst[-1]
        if k in node and isinstance(node[k], list) and id(node[k]) in self.arrays:
            raise s.error("duplicate key", kl, kc)
        table = self.descend(node, parts[-1:])
        if id(table) in self.defined:
            raise s.error("duplicate table", line, col)
        self.defined.add(id(table))
        return table

    def parse(self):
        s, table = self.s, self.root
        while True:
            s.skip_ws(comment="#")
            if s.eof():
                return self.root
            if s.peek() == "[":
                table = self.header()
            else:
                self.assign(table)
            s.skip_ws(newlines=False, comment="#")
            if s.peek() not in ("", "\n"):
                raise s.error("trailing data")


def loads(text):
    return _Doc(text).parse()


def _k(k):
    return k if _BARE.fullmatch(k) else json.dumps(k, ensure_ascii=False)


def _v(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_v(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_k(k)} = {_v(x)}" for k, x in v.items()) + "}"
    raise TypeError(f"cannot write {type(v).__name__} to toml")


def _is_aot(v):
    return isinstance(v, list) and bool(v) and all(isinstance(x, dict) for x in v)


def dumps(data):
    out = []

    def head(text):
        if out:
            out.append("")
        out.append(text)

    def body(node, path):
        for k, v in node.items():
            if not isinstance(v, dict) and not _is_aot(v):
                out.append(f"{_k(k)} = {_v(v)}")
        for k, v in node.items():
            dotted = ".".join(_k(p) for p in path + [k])
            if isinstance(v, dict):
                head(f"[{dotted}]")
                body(v, path + [k])
            elif _is_aot(v):
                for item in v:
                    head(f"[[{dotted}]]")
                    body(item, path + [k])

    body(data, [])
    return "\n".join(out) + "\n" if out else ""
