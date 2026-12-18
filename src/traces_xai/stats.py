import csv
from pathlib import Path
import numpy as np
from traces_xai.data import field

def spearman(a, b):
    from scipy.stats import rankdata
    a = rankdata(np.asarray(a, np.float64).reshape(len(a), -1), axis=1)
    b = rankdata(np.asarray(b, np.float64).reshape(len(b), -1), axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)

def field_ids(names):
    f = sorted({field(n) for n in names})
    return np.array([f.index(field(n)) for n in names])

def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys((k for r in rows for k in r)))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: f'{v:.6g}' if isinstance(v, float) else v for k, v in r.items()})
