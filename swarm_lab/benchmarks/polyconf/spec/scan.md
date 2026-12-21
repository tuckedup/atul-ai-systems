# polyconf/scan.py — shared lexing primitives (used by every parser)
`class ConfError(ValueError)`: `ConfError(msg, line, col)`; attributes `.msg .line .col`; `str(e) == f"{line}:{col}: {msg}"`.
`class Scanner(text)`: attributes `text, pos, line, col`. `line` and `col` are 1-based; after consuming "\n", line += 1 and col becomes 1. Every other character advances col by 1.
- `eof() -> bool`
- `peek(k=0) -> str`: character k ahead, or `""` past the end (never None, never raises).
- `next() -> str`: consume and return one character; at end of input raises ConfError("unexpected end of input").
- `startswith(s) -> bool`; `accept(s) -> bool`: if the input continues with s, consume it and return True, else consume nothing and return False.
- `expect(s)`: like accept, but raises ConfError(f"expected {s!r}") at the current position when absent.
- `error(msg, line=None, col=None) -> ConfError`: builds (does not raise) an error at the given or current position.
- `skip_ws(newlines=True, comment=None)`: skip spaces, tabs, "\r" and, if newlines, "\n". If comment is a string such as "#", also skip from it up to but NOT including the next "\n".
- `read_ident() -> str`: `[A-Za-z_][A-Za-z0-9_-]*`; else raises ConfError("expected identifier").
- `read_string() -> str`: at a `"` or `'`. Double-quoted: escapes `\n \t \r \\ \" \/ \b \f` and `\uXXXX` (a high+low surrogate pair combines into one character); any other escape raises ConfError("bad escape") positioned at the backslash. Single-quoted: raw, no escapes. A raw newline or end of input inside a string raises ConfError("unterminated string") positioned at the OPENING quote.
- `read_number() -> int | float`: optional sign `+`/`-`, digits, optional `.digits`, optional exponent `[eE][+-]?digits`. Single underscores are allowed between two digits (`1_000`). Leading zeros such as `012` raise ConfError("bad number") at the start of the number; so does anything malformed (`1.`, `1__0`, `-`, `1e`). Returns int when there is neither fraction nor exponent, else float (`1e3 == 1000.0`, a float).
