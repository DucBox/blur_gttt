"""YAML config loading with `_base_` inheritance and `--set a.b=value` overrides."""

import copy
from pathlib import Path

import yaml


def _merge(base, new):
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path, overrides=()):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _merge(load_config(path.parent / base), cfg)
    for o in overrides or ():
        if "=" not in o:
            raise ValueError(f"--set expects key=value, got {o!r}")
        key, val = o.split("=", 1)
        d = cfg
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return cfg


def add_config_args(ap, required=True):
    ap.add_argument("--config", required=required, help="YAML config (see configs/)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. --set input.width=550 input.height=350 train.epochs=5")
