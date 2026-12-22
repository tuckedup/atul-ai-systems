# polyconf/interp.py — variable interpolation (use polyconf.query for paths and Scanner/ConfError from polyconf.scan)
`interpolate(data, env=None) -> new data` (input not mutated). In every string value (not keys), at any depth:
- `${path}`: the value at that query path from the ROOT of data. If the whole string is exactly one reference the referenced value replaces it with its type kept (dicts and lists too, themselves interpolated); otherwise it is embedded as text: True/False -> `true`/`false`, None -> `null`, numbers via str(), dict/list -> TypeError.
- `${path:-default}`: default text when the path matches nothing. The default may contain nested `${...}` and is itself interpolated; it is always a string.
- `${env:NAME}` and `${env:NAME:-default}`: looked up in the env mapping (default: empty mapping, never os.environ).
- `$$` produces a literal `$`. A `$` followed by anything else is literal.
- References are resolved recursively. A cycle raises ConfError("interpolation cycle", 1, 1). A missing reference without default raises ConfError(f"undefined reference {path}", line, col) with the position of that `$` inside the string containing it. An unclosed `${` raises ConfError("unterminated reference") at its `$`.
