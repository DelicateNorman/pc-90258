"""Direct arbitrary-integer operator identity, independent of verify.py."""

import json
from itertools import product, permutations, combinations
from math import lcm
from pathlib import Path
import numpy as np
import sympy as sp

root = Path(__file__).resolve().parent
basis = list(product((0, 1), repeat=4))
eye = sp.eye(16)


def local():
    # Binary masks with the first register at the high bit.
    sets = [
        [[(0, 1)]],
        [
            [(8, 1), (4, 1), (2, 1), (1, -3)],
            [(8, 1), (4, 1), (2, -2)],
            [(8, 1), (4, -1)],
        ],
        [
            [(10, 1), (6, 1), (12, -2), (9, 1), (5, 1), (3, -2)],
            [(10, 1), (9, -1), (6, -1), (5, 1)],
        ],
    ]
    out = []
    for s, v in enumerate(sets):
        for a, b in product(v, repeat=2):
            mat = sp.zeros(16)
            for level, weight in enumerate(([12, 3, 2, 3, 12], [12, 6, 12], [12])[s]):

                def layer(z):
                    return sp.Matrix(
                        [
                            sum(c for t, c in z if (m & t) == t)
                            if m.bit_count() == s + level
                            else 0
                            for m in range(16)
                        ]
                    )

                mat += weight * layer(a) * layer(b).T
            out.append(mat)
    return out


G = local()


def perm(p):
    return sp.Matrix(
        [list(eye.row(basis.index(tuple(t[i] for i in p)))) for t in basis]
    )


def spin(m, i):
    def at(a, b):
        u = list(basis[a])
        v = list(basis[b])
        u[i], v[i] = 1 - v[i], 1 - u[i]
        return (-1) ** (u[i] + v[i]) * m[basis.index(tuple(u)), basis.index(tuple(v))]

    return sp.Matrix(16, 16, at)


def expand(ms):
    a = sp.Matrix.hstack(*(m.reshape(256, 1) for m in ms))
    x = inv * a[piv, :]
    assert mat * x == a
    d = lcm(*(int(t.q) for t in x))
    return np.array(
        [[int(v) for v in row] for row in (x * d).tolist()], dtype=object
    ), d


mat = sp.Matrix.hstack(*(m.reshape(256, 1) for m in G))
piv = list(mat.T.rref()[1])
assert len(piv) == 14
inv = mat[piv, :].inv()


def maps():
    out = {}
    for op in range(4):
        h = [spin(g, 0) if op & 2 else g for g in G]
        if op & 1:
            h = [spin(g, 3) for g in h]
        out[op] = expand(h)
        if not op & 1:
            out[op + 4] = expand([g + spin(g, 3) for g in h])
    return out


def change(z, q):
    # On one axis at a time; multiply by Python integers.
    for _ in range(4):
        t = np.zeros_like(z)
        for a, b in zip(*q.nonzero()):
            t[a] += z[b] * int(q[a, b])
        z = t.transpose(1, 2, 3, 0)
    return z


def product_terms(c):
    return np.einsum(
        "a,b,c,d->abcd",
        *(np.array(list(map(int, col)), dtype=object) for col in c),
        optimize=True,
    )


def project(z, actions):
    d = lcm(*(den for _, den in actions))
    return sum(change(z, q * (d // den)) for q, den in actions)


def project_both(z):
    # Average over sites, then over all bra and ket permutations separately.
    z = sum(z.transpose(p) for p in permutations(range(4)))
    perms = [perm((*p, 3)) for p in permutations(range(3))]
    z = project(z, [expand([p * g for g in G]) for p in perms])
    # Each original summand and its site average are symmetric matrices.
    # Apply the right projection by transposing the whole tensor.
    star = [next(i for i, h in enumerate(G) if h == g.T) for g in G]
    z = z[np.ix_(star, star, star, star)]
    return project(z, [expand([p * g for g in G]) for p in perms])


def direct(k, coeff, rays, operators):
    den, a, *rest = coeff
    assert len(rest) == len(rays) == 66 and all(type(x) is int and x > 0 for x in coeff)
    assert a * {2: 9, 3: 16, 4: 10}[k] > den
    u, h = expand([eye, perm((3, 1, 2, 0))])
    d = lcm(h, *(e for _, e in operators.values()))
    # multiply the identity by k * den * d^4
    t = product_terms([u[:, 0]] * 4) * (a * (3 * k + 3) - den * (k + 3))
    for j, w in [(2, -k * a), (3, k * den)]:
        for ss in combinations(range(4), j):
            t += product_terms([u[:, int(i in ss)] for i in range(4)]) * w
    t = t * (d // h) ** 4

    local = [
        [(s, i, j) for i, j in product(range(m), repeat=2)]
        for s, m in enumerate((1, 3, 2))
    ]
    code = sum(local, [])
    z = {op: np.zeros((14,) * 4, dtype=object) for op in operators}
    for w, (other, op, s, v) in zip(rest, rays, strict=True):
        words = list(product(*(range((1, 3, 2)[b]) for b in s)))
        assert len(v) == len(words)
        active = [(c, i) for c, i in zip(v, words) if c]
        for (x, i), (y, j) in product(active, repeat=2):
            r = tuple(code.index(entry) for entry in zip(s, i, j))
            z[op][r] += (-k if other else k) * w * x * y
            if other:
                z[4 + (op & 2)][r] += w * x * y
    for op, (q, e) in operators.items():
        t += change(z[op], q) * (d // e) ** 4
    assert np.any(t)
    y = project_both(t)
    assert not np.any(y)
    print(f"rank {k}: all {y.size} projected integer coefficients vanish", flush=True)


if __name__ == "__main__":
    assert __debug__
    ops = maps()
    data = json.loads((root / "weights.json").read_text())
    assert set(data) == {"2", "3", "4"}
    for j, c in data.items():
        direct(int(j), c, json.loads((root / f"cert{j}.json").read_text()), ops)
