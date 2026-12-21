"""Shared lexing primitives."""
import re

_NUM = re.compile(r"[+-]?(?:0|[1-9](?:_?\d)*)(\.\d(?:_?\d)*)?([eE][+-]?\d(?:_?\d)*)?")
_NUMCH = re.compile(r"[+-]?[0-9](?:[eE][+-]|[0-9A-Za-z_.])*|[+-]")
_ESC = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "/": "/", "b": "\b", "f": "\f"}


class ConfError(ValueError):
    def __init__(self, msg, line, col):
        super().__init__(f"{line}:{col}: {msg}")
        self.msg, self.line, self.col = msg, line, col


class Scanner:
    def __init__(self, text):
        self.text, self.pos, self.line, self.col = text, 0, 1, 1

    def eof(self):
        return self.pos >= len(self.text)

    def peek(self, k=0):
        i = self.pos + k
        return self.text[i] if 0 <= i < len(self.text) else ""

    def next(self):
        if self.eof():
            raise self.error("unexpected end of input")
        c = self.text[self.pos]
        self.pos += 1
        if c == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return c

    def startswith(self, s):
        return self.text.startswith(s, self.pos)

    def accept(self, s):
        if not self.startswith(s):
            return False
        for _ in s:
            self.next()
        return True

    def expect(self, s):
        if not self.accept(s):
            raise self.error(f"expected {s!r}")

    def error(self, msg, line=None, col=None):
        return ConfError(msg, self.line if line is None else line, self.col if col is None else col)

    def skip_ws(self, newlines=True, comment=None):
        while not self.eof():
            c = self.peek()
            if c in " \t\r" or (newlines and c == "\n"):
                self.next()
            elif comment and self.startswith(comment):
                while not self.eof() and self.peek() != "\n":
                    self.next()
            else:
                break

    def read_ident(self):
        m = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*").match(self.text, self.pos)
        if not m:
            raise self.error("expected identifier")
        self.accept(m.group())
        return m.group()

    def read_string(self):
        line, col, q = self.line, self.col, self.peek()
        if q not in ('"', "'"):
            raise self.error("expected string")
        self.next()
        out = []
        while True:
            c = self.peek()
            if c in ("", "\n"):
                raise self.error("unterminated string", line, col)
            if c == q:
                self.next()
                return "".join(out)
            if c == "\\" and q == '"':
                out.append(self._escape())
            else:
                out.append(self.next())

    def _escape(self):
        e = self.peek(1)
        if e in _ESC and e:
            self.accept("\\" + e)
            return _ESC[e]
        m = re.compile(r"\\u([0-9a-fA-F]{4})").match(self.text, self.pos)
        if not m:
            raise self.error("bad escape")
        cp = int(m.group(1), 16)
        self.accept(m.group())
        if 0xD800 <= cp < 0xDC00:
            lo = re.compile(r"\\u([dD][c-fC-F][0-9a-fA-F]{2})").match(self.text, self.pos)
            if lo:
                self.accept(lo.group())
                cp = 0x10000 + ((cp - 0xD800) << 10) + (int(lo.group(1), 16) - 0xDC00)
        return chr(cp)

    def read_number(self):
        t = _NUMCH.match(self.text, self.pos)
        raw = t.group() if t else ""
        m = _NUM.fullmatch(raw)
        if not m:
            raise self.error("bad number")
        self.accept(raw)
        clean = raw.replace("_", "")
        return float(clean) if m.group(1) or m.group(2) else int(clean)
