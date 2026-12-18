import math
import numpy as np

PLAYERS = ('colour', 'b0', 'b1lo', 'b1hi', 'b2lo', 'b2hi', 'b3lo', 'b3hi', 'b4lo', 'b4hi', 'b5lo', 'b5hi')

UNIONS = ((0,), (1,), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11))

SEED_BITS = [sum((1 << b for b in u)) for u in UNIONS]

def union_mask(Rbits, unions):
    return sum((SEED_BITS[j] for t, j in enumerate(unions) if Rbits >> t & 1))

def owen_coalitions():
    full = [union_mask(R, range(7)) for R in range(128)]
    part = []
    for k, u in enumerate(UNIONS):
        if len(u) == 1:
            continue
        others = [j for j in range(7) if j != k]
        for R in range(64):
            part += [union_mask(R, others) | 1 << b for b in u]
    coal = np.array(full + part)
    return coal

def owen(v, coal):
    col = {int(c): j for j, c in enumerate(coal)}
    m = len(UNIONS)
    w = lambda s, n: math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
    phi = np.zeros((len(v), len(PLAYERS)))
    for k, u in enumerate(UNIONS):
        others = [j for j in range(m) if j != k]
        for R in range(2 ** (m - 1)):
            base, wR = (union_mask(R, others), w(bin(R).count('1'), m))
            for i in u:
                rest = [b for b in u if b != i]
                for T in range(2 ** len(rest)):
                    t = sum((1 << rest[s] for s in range(len(rest)) if T >> s & 1))
                    phi[:, i] += wR * w(bin(T).count('1'), len(u)) * (v[:, col[base | t | 1 << i]] - v[:, col[base | t]])
    return phi
