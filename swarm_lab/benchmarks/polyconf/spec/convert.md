# polyconf/convert.py — integration layer over jsonc, ini, tomlite, interp, query
- `FORMATS = ("jsonc", "ini", "toml")`.
- `load(text, fmt) -> value`, `dump(value, fmt) -> str`; an unknown fmt raises ValueError.
- `detect(text) -> str`: "jsonc" if the first character that is neither whitespace nor inside a `//` or `/* */` comment is `{`, or is `[` and jsonc parsing succeeds; otherwise "toml" if tomlite parses it; otherwise "ini" if ini parses it; otherwise re-raise the toml error.
- `merge(base, over) -> new value`: dicts merge recursively, keeping base order then new keys; any other combination is replaced by over; a None in over DELETES the key; inputs are not mutated.
- `convert(text, src, dst, env=None) -> str`: src may be "auto"; load, interpolate, then dump. When dst is "ini" or "toml", None values in dicts are dropped first (recursively, also in dicts inside lists).
- `build(layers, env=None, sets=()) -> dict`: layers is a list of `(text, fmt)`; load each (fmt may be "auto"), merge left to right, then apply each `"path=value"` in sets with query.assign, where value is parsed by jsonc.loads or kept as a plain string if that fails, then interpolate last.
- `explain(err, text) -> str`: for a ConfError: `f"{line}:{col}: {msg}\n{source line}\n{caret}"`, where caret is `^` under the column (col-1 spaces, keeping any tabs in the prefix as tabs).
