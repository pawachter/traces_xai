import math
import numpy as np
BOOT = 2000
SPAN_MIN = 1.0

def coalitions(n):
    return np.array([[k >> i & 1 for i in range(n)] for k in range(2 ** n)], bool)

def shapley(v):
    n = int(round(math.log2(v.shape[1])))
    size = coalitions(n).sum(1)
    phi = np.zeros((len(v), n))
    for i in range(n):
        S_ = np.array([k for k in range(2 ** n) if not k >> i & 1])
        w = np.array([math.factorial(size[k]) * math.factorial(n - size[k] - 1) for k in S_]) / math.factorial(n)
        phi[:, i] = (v[:, S_ | 1 << i] - v[:, S_]) @ w
    return phi

def ratio_ci(num, den, fid, seed=0):
    u, inv = np.unique(fid, return_inverse=True)
    tn, td = (np.bincount(inv, weights=num, minlength=len(u)), np.bincount(inv, weights=den, minlength=len(u)))
    draw = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT).astype(float)
    return tuple(np.percentile(draw @ tn / (draw @ td), [2.5, 97.5]))

def enrich_ci(phi_i, span, area_i, npx, fid, seed=0):
    u, inv = np.unique(fid, return_inverse=True)
    t = [np.bincount(inv, weights=x, minlength=len(u)) for x in (phi_i, span, area_i, npx)]
    draw = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=BOOT).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        e = draw @ t[0] / (draw @ t[1]) / (draw @ t[2] / (draw @ t[3]))
    return tuple(np.nanpercentile(e, [2.5, 97.5]))

DEPTH, G = 8, 16

def region(r0, r1, c0, c1):
    return sum((1 << r * G + c for r in range(r0, r1) for c in range(c0, c1)))

def children(node, depth):
    r0, r1, c0, c1 = node
    if depth % 2 == 0:
        m = (c0 + c1) // 2
        return ((r0, r1, c0, m), (r0, r1, m, c1))
    m = (r0 + r1) // 2
    return ((r0, m, c0, c1), (m, r1, c0, c1))

def patch_game():
    order, idx = ([], {})

    def add(m):
        if m not in idx:
            idx[m] = len(order)
            order.append(m)
    add(0)
    add(region(0, G, 0, G))
    plus = np.full((G * G, 2 ** DEPTH), -1)
    minus = np.full((G * G, 2 ** DEPTH), -1)
    seen = np.zeros(G * G, int)

    def rec(node, depth, ctx):
        if depth == DEPTH:
            leaf = node[0] * G + node[2]
            plus[leaf, seen[leaf]], minus[leaf, seen[leaf]] = (idx[ctx | 1 << leaf], idx[ctx])
            seen[leaf] += 1
            return
        L, R = children(node, depth)
        mL, mR = (region(*L), region(*R))
        add(ctx | mL)
        add(ctx | mR)
        for child, sib in ((L, mR), (R, mL)):
            rec(child, depth + 1, ctx)
            rec(child, depth + 1, ctx | sib)
    rec((0, G, 0, G), 0, 0)
    bits = np.unpackbits(np.frombuffer(b''.join((m.to_bytes(G * G // 8, 'little') for m in order)), np.uint8).reshape(len(order), -1), axis=1, bitorder='little')
    return (bits.reshape(-1, G, G).astype(bool), plus, minus)

def patch_owen(v, plus, minus):
    v = np.asarray(v, np.float64)
    return np.stack([(v[:, plus[i]] - v[:, minus[i]]).mean(1) for i in range(G * G)], 1).reshape(-1, G, G)
