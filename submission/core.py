from itertools import product, combinations_with_replacement as cwr
from functools import reduce
from math import sqrt
import numpy as np
from scipy.linalg import null_space, eigh
import scipy.sparse as sp
import clarabel as cl


def kron(vs):
    return reduce(np.kron, vs, np.ones((1, 1)))


def perm(i, j):
    return np.eye(16).reshape((2,) * 8).swapaxes(i, j).reshape(16, 16)


eye16 = np.eye(16)


def ptr(v, i):
    x = v.reshape((2,) * 8)
    return (
        np.kron(np.eye(2), x.trace(axis1=i, axis2=i + 4).reshape(8, 8))
        .reshape((2,) * 8)
        .transpose(
            np.argsort(
                [i]
                + [j for j in range(4) if j != i]
                + [i + 4]
                + [j + 4 for j in range(4) if j != i]
            )
        )
        .reshape(16, 16)
    )


def sector():
    # highest weight basis then lower all using global lowering
    dm = sum(
        kron([np.array([[0, 0], [1, 0]]) if i == j else np.eye(2) for i in range(4)])
        for j in range(4)
    )
    e = eye16
    h1 = e[0:1]
    h3 = np.array([e[8] + e[4] + e[2] - 3 * e[1], e[8] + e[4] - 2 * e[2], e[8] - e[4]])
    h2 = np.array(
        [e[10] + e[6] - 2 * e[12] + e[9] + e[5] - 2 * e[3], e[10] - e[9] - e[6] + e[5]]
    )
    out = []
    for j, h in enumerate([h1, h3, h2]):
        assert np.max(abs(dm.T @ h.T)) < 1e-8
        a = []
        for r in range(5 - 2 * j):
            h = h / np.linalg.norm(h, axis=1)[:, None]
            a.append(h)
            h = h @ dm.T
        out.append(np.stack(a, axis=1))
    return out


basis = sector()
ds = [1, 3, 2]
G = np.array([a.T @ b for g in basis for a in g for b in g])
norms = (G * G).sum((1, 2))
D = G / norms[:, None, None]


def lift(f):
    m = np.array([f(g) for g in G])
    w = m.reshape(14, -1) @ D.reshape(14, -1).T
    assert abs((w @ G.reshape(14, -1)).reshape(m.shape) - m).max() < 1e-9
    w[abs(w) < 1e-10] = 0
    return w


def coeff(f):
    return np.einsum("ab,jab->j", f, D)


def trans(x, q):
    for i in range(4):
        x = np.moveaxis(np.tensordot(q, x, (1, i)), 0, i)
    return x


def flip(i):
    return lift(lambda g: ptr(g, i) - g)


def test(z, w):
    for a in w:
        z = a @ z.reshape((len(a), -1))
    return z.ravel()


def spin(i):
    return [0, 1, 2][(i >= 1) + (i >= 10)]


def blockid(t):
    return tuple(sorted(spin(int(i)) for i in t))


def block(x, s):
    words = list(product(*(range(ds[i]) for i in s)))
    u = np.asarray(words)
    idx = (
        np.array([0, 1, 10])[list(s)]
        + np.array(ds)[list(s)] * u[:, None, :]
        + u[None, :, :]
    )
    return x[tuple(idx.transpose(2, 0, 1))]


def small(m):
    return np.sign(m) * np.where(abs(m) > 1e-10, abs(m), 0)


spins = list(cwr(range(3), 4))


def gen(s):
    out = []
    for i in range(3):
        if s[i] == s[i + 1]:
            a = tuple(ds[j] for j in s)
            out.append(np.arange(np.prod(a)).reshape(a).swapaxes(i, i + 1).ravel())
    return out


def reps(s):
    d = np.prod([ds[i] for i in s])
    a, b = [
        kron([(g[:, 0, :] @ p) @ g[:, 0, :].T for g in [basis[i] for i in s]])
        for p in [perm(0, 1), perm(1, 2)]
    ]
    proj = (np.eye(d) + a + b + a @ b + b @ a + a @ b @ a) / 6
    e, K = eigh(proj)
    K = K[:, e > 0.5]
    if K.size == 0:
        return np.zeros((d, d, 0))
    # enforce symmetry under equal-sector site permutations
    p = len(K.T)
    u, v = np.tril_indices(p)
    uv = np.zeros((len(u), p, p))
    uv[np.arange(len(u)), u, v] = 1
    uv[np.arange(len(u)), v, u] = 1
    tests = []
    for swap in gen(s):
        t = K.T @ K[swap]
        tests.append((t @ uv @ t.T - uv).reshape(len(u), -1).T)
    v = (
        null_space(np.vstack(tests), rcond=1e-8)
        if tests and np.max(np.abs(np.vstack(tests))) > 1e-9
        else np.eye(len(u))
    )
    return (K @ (v.T @ uv.reshape(len(u), -1)).reshape(-1, p, p) @ K.T).transpose(
        1, 2, 0
    )


def coords():
    repss = [reps(s) for s in spins]
    size = sum(a.shape[2] for a in repss)
    z = np.zeros((14,) * 4 + (size,))
    r = 0
    for s, a in zip(spins, repss):
        words = list(product(*(range(ds[i]) for i in s)))
        for j, u in enumerate(words):
            for k, v in enumerate(words):
                t = tuple([0, 1, 10][c] + ds[c] * p + q for c, p, q in zip(s, u, v))
                z[tuple(sorted(t))][r : r + a.shape[2]] = a[j, k]
        r += a.shape[2]
    return small(z[tuple(np.sort(np.indices((14,) * 4), axis=0))])


def split(s):
    # Jucys-Murphy for each group of equal spins
    a = tuple(ds[j] for j in s)
    d = np.prod(a)
    seeds = [(np.eye(d), ())]
    for i in range(4):
        if i == 0 or s[i] != s[i - 1]:
            continue
        mat = sum(
            np.eye(d)[np.arange(d).reshape(a).swapaxes(i, j).ravel()]
            for j in range(i)
            if s[i] == s[j]
        )
        new = {}
        for K, label in seeds:
            vals, u = np.linalg.eigh(K.T @ mat @ K)
            assert abs(vals - np.rint(vals)).max() < 1e-8
            for val in np.unique(np.rint(vals)):
                tag = tuple(sorted(label + ((s[i], val),)))
                if tag not in new:
                    new[tag] = K @ u[:, np.abs(vals - val) < 0.5]
        seeds = [(k, lab) for lab, k in new.items()]
    return [v for v, _ in seeds]


def bproj(z, s):
    a = block(z, s)
    for i, w in enumerate(split(s)):
        yield i, small((w.T @ a.transpose(2, 0, 1) @ w).transpose(1, 2, 0))


def only(a):
    w, V = np.linalg.eigh((a.reshape(len(a), -1) @ a.reshape(len(a), -1).T))
    V = V[:, w > 1e-10]
    return (V.T @ a.transpose(2, 0, 1) @ V).transpose(1, 2, 0)


def genblocks(z, k):
    f = flip(0)
    flip_e = flip(3)
    a = lift(lambda g: ptr(g, 3))
    y = trans(z, a) / k - z
    for side, o in enumerate([z, y]):
        for t, b in enumerate([o, trans(o, flip_e), trans(o, f), trans(o, f @ flip_e)]):
            for s in spins:
                for j, r in bproj(b, s):
                    w = only(r)
                    if w.size:
                        yield (side, t, s, j), w


def deficits(z, k):
    a = coeff(eye16)
    b = coeff(perm(0, 3))
    tr = test(z, [a] * 4) / k
    refs = [k, 3 * k + 1, 3 * k + 3, k + 3, 1]
    return tr, [
        refs[j] * tr - [1, 4, 6, 4, 1][j] * test(z, [b] * j + [a] * (4 - j))
        for j in range(5)
    ]


def run(obj, eq, more):
    size = len(obj)
    rhs = np.zeros(len(eq))
    rhs[0] = 1
    rows = [eq]
    cones = [cl.ZeroConeT(len(eq))]
    for z in more:
        m = len(z)
        L = -np.array(
            [
                z[i, j] * (sqrt(2) if i != j else 1)
                for j in range(m)
                for i in range(j + 1)
            ]
        )
        L[abs(L) < 1e-10] = 0
        rows.append(L / np.linalg.norm(L, axis=0).max())
        cones.append(cl.PSDTriangleConeT(m))
    mat = sp.csc_matrix(np.vstack(rows))
    b = np.zeros(mat.shape[0])
    b[: len(eq)] = rhs
    cfg = cl.DefaultSettings()
    cfg.max_threads = 1
    cfg.verbose = False
    sol = cl.DefaultSolver(sp.csc_matrix((size, size)), obj, mat, b, cones, cfg).solve()
    return sol, np.array(sol.x)


if __name__ == "__main__":
    z = coords()
    for k in [2, 3, 4]:
        tr, dd = deficits(z, k)
        bl = dict(genblocks(z, k))
        print(
            k,
            len(bl),
            max(map(len, bl.values())),
            sum(len(x) ** 2 for x in bl.values()),
            flush=True,
        )
        for t in [tr, dd[2]]:
            sol, x = run(dd[3], [t], bl.values())
            print(
                k,
                sol.status,
                sol.obj_val,
                [round(float(v @ x), 6) for v in [tr, *dd]],
                flush=True,
            )
