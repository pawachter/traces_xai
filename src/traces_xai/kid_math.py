import numpy as np
BOOT, SPLITS = 2000, 100

def kernel(x, y):
    return (x @ y.T / x.shape[1] + 1) ** 3

def block_sums(K, ua, ub, U):
    same = ua[:, None] == ub[None, :]
    return np.bincount(np.broadcast_to(ua[:, None], K.shape)[same], weights=K[same], minlength=U)

def kid(fx, fy, ux, uy, paired, W=None):
    x, y = (fx.astype(np.float64), fy.astype(np.float64))
    U = int(max(ux.max(), uy.max())) + 1
    single = W is None
    W = np.ones((1, U)) if single else np.asarray(W, np.float64)
    mx, my = (np.bincount(ux, minlength=U).astype(float), np.bincount(uy, minlength=U).astype(float))

    def term(K, ua, ub, ma, mb, same_units):
        wa, wb = (W[:, ua], W[:, ub])
        num = np.einsum('bi,bi->b', wa @ K, wb)
        den = wa.sum(1) * wb.sum(1)
        if same_units:
            num = num - W ** 2 @ block_sums(K, ua, ub, U)
            den = den - W ** 2 @ (ma * mb)
        return num / den
    out = term(kernel(x, x), ux, ux, mx, mx, True) + term(kernel(y, y), uy, uy, my, my, True) - 2 * term(kernel(x, y), ux, uy, mx, my, paired)
    return float(out[0]) if single else out

def draws(units_field, seed=0):
    u, inv = np.unique(units_field, return_inverse=True)
    d = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT).astype(float)
    return d[:, inv]

def split_reference(f, units, fields, crops=1):
    ff = sorted(set(fields))
    rng = np.random.default_rng(0)
    kids, fds = ([], [])
    for _ in range(SPLITS):
        half = set(rng.permutation(ff)[:len(ff) // 2])
        unit_half = np.array([fields[u] in half for u in range(len(fields))])
        a, b = (unit_half[units], ~unit_half[units])
        ua, ub = (np.unique(units[a], return_inverse=True)[1], np.unique(units[b], return_inverse=True)[1])
        kids.append(kid(f[a], f[b], ua, ub, paired=False))
    return (float(np.mean(kids)), float(np.mean(fds)) if fds else np.nan)
