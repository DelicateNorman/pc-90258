from core import (
    kron,
    basis,
    flip,
    lift,
    ptr,
    trans,
    spins,
    block,
    split,
    deficits,
    run,
    coords,
)
from math import sqrt
from itertools import product
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import eigh
import sympy as sy
from functools import lru_cache
import json
import sys

sz = [[1], [12, 6, 2], [12, 4]]


@lru_cache(None)
def kernel(side, t, s):
    a = kron([np.sqrt(sz[i]) for i in s]).ravel()
    vals = [[], []]
    for b in range(2):
        j = (8 if t & 2 else 0) ^ (1 if t & 1 else 0) ^ b
        for i, g in enumerate(basis):
            m = g[:, :, j] * np.sqrt(sz[i])[:, None]
            e = np.linalg.norm(m)
            if e < 1e-9:
                vals[b].append(np.zeros(len(g)))
                continue
            v = m[:, np.linalg.norm(m, axis=0).argmax()]
            u = v / np.min(np.abs(v[abs(v) > 1e-9]))
            assert np.max(np.abs(u - np.rint(u))) < 1e-8
            vals[b].append(np.rint(u))
    rows = []
    for w in product(range(2), repeat=4):
        if sum(w) < 1 if side else sum(w) > 1:
            continue
        r = kron([vals[b][i] for i, b in zip(s, w)]).ravel()
        if np.any(r):
            rows.append(r)
    if rows:
        B = sy.Matrix(np.asarray(rows, dtype=int))
        F = B.nullspace()
        C = (
            np.array([list(f * sy.ilcm(*[v.q for v in f], 1)) for f in F], float)
            .reshape(-1, len(a))
            .T
        )
    else:
        C = np.eye(len(a))
    return a, C


def layers(z, k):
    f = flip(0)
    flip_e = flip(3)
    a = lift(lambda g: ptr(g, 3))
    y = trans(z, a) / k - z
    for side, o in enumerate([z, y]):
        for t, b in enumerate([o, trans(o, flip_e), trans(o, f), trans(o, f @ flip_e)]):
            for s in spins:
                sc, ker = kernel(side, t, s)
                if ker.shape[1] == 0:
                    continue
                B = block(b, s)
                h = sc[:, None] * ker
                K = np.linalg.qr(h)[0]
                for w in split(s):
                    q = w.T @ K
                    e, u = eigh(q @ q.T)
                    assert np.max(abs(e - e.round())) < 1e-6
                    v = w @ u[:, e > 0.5]
                    if v.size == 0:
                        continue
                    m = (v.T @ B.transpose(2, 0, 1) @ v).transpose(1, 2, 0)
                    e, u = eigh(m.reshape(len(m), -1) @ m.reshape(len(m), -1).T)
                    v = v @ u[:, e > 1e-10]
                    if v.size == 0:
                        continue
                    m = (v.T @ B.transpose(2, 0, 1) @ v).transpose(1, 2, 0)
                    norm = np.linalg.norm(m, axis=(0, 1)).max()
                    yield (side, t, s), sc, ker, v, B, m, norm


def rays(z, k, seed=112):
    tr, dd = deficits(z, k)
    ll = list(layers(z, k))
    sol, x = run(dd[3], [dd[2]], [t[-2] for t in ll])
    print(k, sol.status, sol.obj_val, flush=True)
    pool = {}
    pos = 1
    rng = np.random.default_rng(seed)
    for key, sc, C, v, B, m, norm in ll:
        L = len(m)
        R = np.zeros((L, L))
        for j in range(L):
            for i in range(j + 1):
                R[i, j] = R[j, i] = sol.z[pos] / ((sqrt(2) if i != j else 1) * norm)
                pos += 1
        e, V = eigh(R)
        U = np.linalg.pinv(sc[:, None] * C) @ v @ V

        def add(y):
            w = np.rint(C @ np.rint(y)).astype(int)
            if not np.any(w):
                return
            w = w // np.gcd.reduce(w)
            w = w * np.sign(w[np.flatnonzero(w)[0]])
            r = (key, tuple(map(int, w)))
            if r in pool:
                return
            a = w * sc
            u = a @ (B.transpose(2, 0, 1) @ a).T
            if np.linalg.norm(u) > 1e-7:
                pool[r] = u

        for j in range(L):
            b = U[:, j]
            if e[j] < 1e-7:
                continue
            for r in [1, 3, 8, 20, 70, 200, 500]:
                a = np.rint(r * b / max(abs(b)))
                add(a)
                if r in (1, 8):
                    for unit in np.eye(len(b)):
                        add(a + unit)
                        add(a - unit)
        for j in range(18):
            b = U @ (np.sqrt(np.maximum(e, 0)) * rng.normal(size=L))
            if np.max(abs(b)) > 1e-7:
                add(b * rng.choice([1, 8, 50, 250]) / max(abs(b)))
    tbl = np.array(list(pool.values()))
    tbl = tbl / np.linalg.norm(tbl, axis=1)[:, None]
    print("num", len(pool), "rank", np.linalg.matrix_rank(tbl), flush=True)
    A = np.vstack([dd[2], tbl])
    res = linprog(
        [-1.0] + [0.0] * len(tbl),
        A_eq=A.T,
        b_eq=dd[3],
        bounds=[(None, None)] + [(0, None)] * len(tbl),
        method="highs-ds",
        options={
            "threads": 1,
            "dual_feasibility_tolerance": 1e-9,
            "primal_feasibility_tolerance": 1e-9,
        },
    )
    print(k, res.message, res.fun, flush=True)
    if res.success:
        rows = [[*key, v] for (key, v), a in zip(pool, res.x[1:]) if a > 1e-8]
        print("picked", len(rows), flush=True)
        with open(f"cert{k}.json", "w") as f:
            json.dump(rows, f)


if __name__ == "__main__":
    z = coords()
    for k in map(int, sys.argv[1:]):
        rays(z, k)
