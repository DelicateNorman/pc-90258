"""Exact verification for the four-qubit triple layer. Run with assertions."""

from itertools import combinations_with_replacement, product
from pathlib import Path
from math import comb, lcm
import json
import sympy as S
import numpy as np

identity = np.eye(16, dtype=np.int64)


def swap(i, j):
    return identity.reshape((2,) * 8).swapaxes(i, j).reshape(16, 16)


def local():
    e = identity
    top = [
        [e[0]],
        [e[8] + e[4] + e[2] - 3 * e[1], e[8] + e[4] - 2 * e[2], e[8] - e[4]],
        [e[10] + e[6] - 2 * e[12] + e[9] + e[5] - 2 * e[3], e[10] - e[9] - e[6] + e[5]],
    ]
    L = np.array(
        [[int((i ^ j) in (1, 2, 4, 8) and i > j) for j in range(16)] for i in range(16)]
    )
    mats = []
    for s, rows in enumerate(top):
        depth = 4 - 2 * s
        h = [np.array(rows)]
        for i in range(1, depth + 1):
            a = h[-1] @ L.T
            assert (a % i == 0).all()
            h.append(a // i)
        for i, j in product(range(len(rows)), repeat=2):
            mats.append(
                sum(
                    (12 // comb(depth, r)) * np.outer(z[i], z[j])
                    for r, z in enumerate(h)
                )
            )
    return np.stack(mats)


G = local()
flat = G.reshape(14, -1)
den = (flat * flat).sum(axis=1)
assert np.array_equal(flat @ flat.T, np.diag(den)) and min(den) > 0


def expand(mat):
    # all local matrices are small and integral
    a = (
        S.Matrix(mat.reshape(-1, 256).tolist())
        * S.Matrix(flat.tolist()).T
        * S.diag(*[S.Rational(1, int(x)) for x in den])
    )
    assert a * S.Matrix(flat.tolist()) == S.Matrix(mat.reshape(-1, 256).tolist())
    d = lcm(*(int(v.q) for v in a))
    return np.array((a * d).tolist(), dtype=np.int64), d


def replace(mats, i):
    # I_i tensored with partial trace
    bit = 8 >> i
    out = np.zeros_like(mats)
    for a, b in product(range(16), repeat=2):
        if not (a ^ b) & bit:
            out[:, a, b] = mats[:, a, b] + mats[:, a ^ bit, b ^ bit]
    return out


def word(t):
    if (
        sum(i in (7, 8, 9, 12, 13) for i in t) % 2
        or sum(i in (3, 6, 9, 11, 13) for i in t) % 2
    ):
        return None
    star = (0, 1, 4, 7, 2, 5, 8, 3, 6, 9, 10, 12, 11, 13)
    return min(tuple(sorted(t)), tuple(sorted(star[i] for i in t)))


def coordinates():
    assert np.array_equal(
        swap(0, 1) @ G,
        G
        * np.array([-1 if i in (7, 8, 9, 12, 13) else 1 for i in range(14)])[
            :, None, None
        ],
    )
    assert np.array_equal(
        G.transpose((0, 2, 1)), G[[0, 1, 4, 7, 2, 5, 8, 3, 6, 9, 10, 12, 11, 13]]
    )
    t, d = expand(swap(1, 2) @ G)
    choices = [[(j, int(x)) for j, x in enumerate(row) if x] for row in t]
    allwords = list(combinations_with_replacement(range(14), 4))
    lookup = {w: word(w) for w in product(range(14), repeat=4)}
    out = []
    for s in combinations_with_replacement(range(3), 4):
        ws = [w for w in allwords if tuple((i >= 1) + (i >= 10) for i in w) == s]
        keys = [w for w in ws if lookup[w] == w]
        if not keys:
            continue
        pos = {w: i for i, w in enumerate(keys)}
        rows = []
        for w in ws:
            row = [0] * len(keys)
            if lookup[w]:
                row[pos[lookup[w]]] = d**4
            for (a, e), (b, f), (c, g), (h, j) in product(
                *(choices[level] for level in w)
            ):
                k = lookup[a, b, c, h]
                if k:
                    row[pos[k]] -= e * f * g * j
            if any(row):
                rows.append(row)
        null = S.Matrix(rows).nullspace() if rows else S.eye(len(keys)).columnspace()
        for v in null:
            vv = v * lcm(*(int(x.q) for x in v))
            out.append({k: int(x) for k, x in zip(keys, vv) if x})
    result = np.array([[v.get(k, 0) for v in out] for k in lookup.values()], np.int64)
    return result.reshape((14,) * 4 + (-1,))


def transform(z, ops):
    # contract one site at a time; every dot and partial sum fits
    for q in ops:
        assert sum(int(x) for x in abs(q).max(axis=0)) * int(abs(z).max()) < 2**63
        z = (
            (q @ z.reshape(14, -1))
            .reshape((len(q),) + z.shape[1:])
            .transpose(1, 2, 3, 0, 4)
        )
    return z


def ray(block, s, v):
    words = list(product(*(range((1, 3, 2)[i]) for i in s)))
    assert len(words) == len(v) and all(type(e) is int and abs(e) <= 10**6 for e in v)
    u = np.array([w for w, a in zip(words, v) if a])
    m = np.array([a for a in v if a], dtype=object)
    ids = (
        np.array([0, 1, 10])[s] + u[:, None, :] * np.array([1, 3, 2])[s] + u[None, :, :]
    )
    rows = block[tuple(ids.transpose(2, 0, 1))].reshape(len(m) ** 2, -1)
    return np.outer(m, m).ravel() @ rows.astype(object)


def channel(z):
    q, d = expand(np.stack([identity, swap(0, 3)]))
    tr, sw = q[:1], q[1:]
    return [
        S.Matrix(transform(z, [sw] * j + [tr] * (4 - j)).ravel().tolist())
        * comb(4, j)
        / d**4
        for j in range(5)
    ]


def check(z, certs):
    assert __debug__ and z.shape[-1] == 68
    result = {}
    b = channel(z)
    out = {j: [None] * len(v) for j, v in certs.items()}
    for t in range(4):
        gs = G
        for i, bit in [(0, 2), (3, 1)]:
            if t & bit:
                gs = replace(gs, i) - gs
        q, d = expand(gs)
        a = transform(z, [q] * 4)
        q0, d0 = expand(replace(gs, 3))
        total = transform(z, [q0] * 4)
        for k, cert in certs.items():
            for i, (side, op, s, v) in enumerate(cert):
                assert (
                    side in (0, 1)
                    and op in range(4)
                    and tuple(s) in combinations_with_replacement(range(3), 4)
                )
                if op != t:
                    continue
                r = S.Matrix(ray(a, s, v).tolist()) / d**4
                if side:
                    r = S.Matrix(ray(total, s, v).tolist()) / (k * d0**4) - r
                out[k][i] = r

    for k, cols in out.items():
        tr = b[0] / k
        d2 = (3 * k + 3) * tr - b[2]
        d3 = (k + 3) * tr - b[3]
        A = S.Matrix.hstack(d2, *cols)
        h = A.row_join(d3)
        mult = lcm(*(int(v.q) for v in h))
        red, piv = (h * mult).rref()
        assert piv == tuple(range(len(cols) + 1))
        c = red[: len(cols) + 1, -1]
        lower = {2: 9, 3: 16, 4: 10}[k]
        assert A * c == d3 and all(x > 0 for x in c) and lower * c[0] > 1
        f = lcm(*(int(v.q) for v in c))
        result[str(k)] = [f] + [int(x * f) for x in c]
        print(
            f"rank {k}: 68 coordinates exact, {len(cols)} positive rays, coefficient > 1/{lower}; denominator bits {f.bit_length()}",
            flush=True,
        )
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    certs = {k: json.loads((root / f"cert{k}.json").read_text()) for k in (2, 3, 4)}
    weights = check(coordinates(), certs)
    path = root / "weights.json"
    if path.exists():
        assert weights == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(weights, indent=1) + "\n")
