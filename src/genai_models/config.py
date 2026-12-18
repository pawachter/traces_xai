import os
import sys
from pathlib import Path
from types import SimpleNamespace
import yaml
_checkout = Path(__file__).resolve().parents[2]
REPO = os.environ.get('TRACES_REPO', str(_checkout if (_checkout / 'configs').is_dir()
                                       else Path(sys.prefix) / 'share/traces_xai'))
CONFIG_DIR = os.path.join(REPO, 'configs')
ARMS = ('dif_unet', 'dif_dit', 'gan_spadeg', 'gan_unet', 'gan_gat', 'dif_pix')

def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

def _read(path: str) -> dict:
    cfg = yaml.safe_load(open(path)) or {}
    base = cfg.pop('base', None)
    if base:
        cfg = _merge(_read(os.path.join(os.path.dirname(path), base)), cfg)
    return cfg

def _parse_value(s: str):
    v = yaml.safe_load(s)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v

def apply_overrides(cfg: dict, overrides) -> dict:
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in cfg.items()}
    for item in overrides or ():
        if '=' not in item:
            raise SystemExit(f'override {item!r} is not key=value')
        key, val = item.split('=', 1)
        val = _parse_value(val)
        if '.' in key:
            sec, k = key.split('.', 1)
            if sec not in cfg or not isinstance(cfg[sec], dict) or k not in cfg[sec]:
                raise SystemExit(f'unknown config key {key!r}')
            cfg[sec][k] = val
        elif key in cfg and (not isinstance(cfg[key], dict)):
            cfg[key] = val
        else:
            secs = [s for s, d in cfg.items() if isinstance(d, dict) and key in d]
            if len(secs) != 1:
                raise SystemExit(f'unknown config key {key!r}' if not secs else f"{key!r} is ambiguous, use one of {[s + '.' + key for s in secs]}")
            cfg[secs[0]][key] = val
    return cfg

def load(arm: str, overrides=(), config_dir: str=CONFIG_DIR) -> dict:
    if arm not in ARMS:
        raise SystemExit(f"unknown model {arm!r}; one of {', '.join(ARMS)}")
    cfg = apply_overrides(_read(os.path.join(config_dir, f'{arm}.yaml')), overrides)
    flatten(cfg)
    return cfg

def flatten(cfg: dict) -> dict:
    flat, where = ({}, {})
    for sec, d in cfg.items():
        if sec == 'env':
            continue
        if not isinstance(d, dict):
            flat[sec] = d
            continue
        for k, v in d.items():
            if k in flat:
                raise SystemExit(f"config key {k!r} appears in both {where.get(k, 'top level')} and {sec}")
            flat[k], where[k] = (v, sec)
    return flat

def resolve_path(p):
    return p if p is None or os.path.isabs(p) else os.path.join(REPO, p)

def namespace(cfg: dict) -> SimpleNamespace:
    flat = flatten(cfg)
    for k in cfg.get('paths', {}):
        flat[k] = resolve_path(flat[k])
    return SimpleNamespace(**flat)

def save(cfg: dict, path: str):
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

def load_file(path: str) -> dict:
    return yaml.safe_load(open(path))
