import copy

from . import ini, interp, jsonc, query, tomlite
from .scan import ConfError

FORMATS = ("jsonc", "ini", "toml")
_MODS = {"jsonc": jsonc, "ini": ini, "toml": tomlite}


def _mod(fmt):
    if fmt not in _MODS:
        raise ValueError(f"unknown format {fmt!r}")
    return _MODS[fmt]


def load(text, fmt):
    return _mod(fmt).loads(text)


def dump(value, fmt):
    return _mod(fmt).dumps(value)


def _parses(mod, text):
    try:
        mod.loads(text)
        return None
    except ConfError as e:
        return e


def _first(text):
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = len(text) if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = len(text) if j < 0 else j + 2
        else:
            return text[i]
    return ""


def detect(text):
    c = _first(text)
    if c == "{" or (c == "[" and _parses(jsonc, text) is None):
        return "jsonc"
    err = _parses(tomlite, text)
    if err is None:
        return "toml"
    if _parses(ini, text) is None:
        return "ini"
    raise err


def merge(base, over):
    if not (isinstance(base, dict) and isinstance(over, dict)):
        return copy.deepcopy(over)
    out = copy.deepcopy(base)
    for k, v in over.items():
        if v is None:
            out.pop(k, None)
        elif k in out:
            out[k] = merge(out[k], v)
        else:
            out[k] = merge({}, v) if isinstance(v, dict) else copy.deepcopy(v)
    return out


def _drop_none(v):
    if isinstance(v, dict):
        return {k: _drop_none(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_drop_none(x) for x in v]
    return v


def convert(text, src, dst, env=None):
    _mod(dst)
    data = interp.interpolate(load(text, detect(text) if src == "auto" else src), env)
    return dump(data if dst == "jsonc" else _drop_none(data), dst)


def build(layers, env=None, sets=()):
    out = {}
    for text, fmt in layers:
        out = merge(out, load(text, detect(text) if fmt == "auto" else fmt))
    for item in sets:
        path, _, raw = item.partition("=")
        try:
            value = jsonc.loads(raw)
        except ConfError:
            value = raw
        out = query.assign(out, path, value)
    return interp.interpolate(out, env)


def explain(err, text):
    lines = text.split("\n")
    src = lines[err.line - 1] if 0 < err.line <= len(lines) else ""
    prefix = "".join("\t" if c == "\t" else " " for c in src[: err.col - 1]).ljust(err.col - 1)
    return f"{err.line}:{err.col}: {err.msg}\n{src}\n{prefix}^"
