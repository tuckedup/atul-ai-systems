# polyconf/query.py — path queries over plain dict/list data (use Scanner/ConfError from polyconf.scan)
Grammar: a path is steps. The first step is a name or a bracket; later names are preceded by `.`.
- name: identifier (Scanner.read_ident) or quoted string: `a.b`, `a."x y"`. `*` as a name: every dict value / every list item.
- `[N]`: list index, may be negative. `["key"]`: dict key. `[*]`: same as `*`. `[N:M]`: slice, either bound optional.
- `[?expr]`: filter list items (or dict values). expr: comparisons joined by `&&` and `||` (`&&` binds tighter), with parentheses. A comparison is `path op literal`, or a bare `path` meaning "exists". Ops `== != < <= > >=`. Literals: strings, numbers, true, false, null. Spaces are allowed around everything inside.
- `..name`: every value under that key at any depth, pre-order (a dict's own match comes before matches inside its values, in insertion order).
Functions:
- `select(data, path) -> list` of all matches in document order. Missing keys and out-of-range indexes simply match nothing. In a comparison a missing path is False for every op; ordering comparisons between a number and a non-number, or with bool/None, are False; `True == 1` is False (bool only equals bool).
- `get(data, path, default=None)`: first match, or default.
- `assign(data, path, value) -> new data`: deep copy with the value set. Only names, `[N]` and `["key"]` steps are allowed (else ConfError "cannot assign" at column 1). Missing intermediate dicts are created; an index must exist, otherwise IndexError.
- Syntax errors are ConfError at the exact position: empty path or bad step -> "unexpected token"; unclosed bracket -> the `expect` error for "]".
