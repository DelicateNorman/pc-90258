"""Tamper with the proposed identities and compare the actual channel by two methods."""

import json
from copy import deepcopy
from itertools import product
import numpy as np
from operators import root, direct, maps


def reject():
    ops = maps()
    weights = json.loads((root / "weights.json").read_text())
    for k in (2, 3, 4):
        rows = json.loads((root / f"cert{k}.json").read_text())
        c = weights[str(k)]
        if k == 4:
            # A *valid* alternate vector. The first direction in (0,1,1,2)
            # has only one site in a nontrivial representation of S3, so
            # projecting on the symmetric inputs deletes that component.
            good = deepcopy(rows)
            assert good[0][:3] == [0, 0, [0, 1, 1, 2]]
            good[0][3][0] += 1
            direct(k, c, good, ops)
            print("Null direction in the first rank-four vector accepted.")
        for mode in range(4):
            bad = deepcopy(rows)
            d = c.copy()
            if mode == 0:
                d[2] += 1
            if mode == 1:
                bad[0][0] ^= 1
            if mode == 2:
                bad[0][1] ^= 2
            if mode == 3:
                i = next(i for i, x in enumerate(bad[0][3]) if x)
                bad[0][3][i] += 1
            try:
                direct(k, d, bad, ops)
            except AssertionError:
                continue
            raise AssertionError(f"undetected mutation {k}, {mode}")
    print(
        "12 corrupted identities rejected: weight, complement, spin transpose and vector."
    )


def replace(x, site):
    # index ordering: first site is most significant
    shape = (2**site, 2, 8 // 2**site)
    q = x.reshape(shape + shape).trace(axis1=1, axis2=4)
    return np.einsum("abcd,ij->aibcjd", q, np.eye(2)).reshape((16, 16))


def prefix(a):
    return np.cumsum(np.linalg.eigvalsh(a)[::-1])


def layers(x):
    out = [np.zeros_like(x) for _ in range(5)]
    for w in product((0, 1), repeat=4):
        y = x
        for i, b in enumerate(w):
            if not b:
                y = replace(y, i)
        out[sum(w)] += y
    return out


def channels():
    rng = np.random.default_rng(15817)
    e = np.eye(16, dtype=complex)
    states = [
        e[:1],
        (e[0:1] + 1j * e[-1:]),
        e[[1, 2, 4, 8]].sum(axis=0, keepdims=True),
        e,
    ]
    for r in (1, 3, 16):
        for _ in range(8):
            states.append(rng.normal(size=(r, 16)) + 1j * rng.normal(size=(r, 16)))
    for eps in (1e-3, 0.01, 0.1):
        states.append(e[:1] + eps * states[4])
    ref = layers(e[:1].T @ e[:1])
    count = 0
    for w in states:
        x = w.conj().T @ w / np.linalg.norm(w) ** 2
        a = layers(x)
        for m, r in zip(a, ref):
            assert max(prefix(m) - prefix(r)) < 1e-11
        for p in (0, 1 / 18, 2 / 11, 14 / 41, 0.8, 1, 1.1, 4 / 3):
            y = x
            for i in range(4):
                y = (1 - p) * y + (p / 2) * replace(y, i)
            assert (
                np.linalg.norm(
                    y
                    - sum(
                        (1 - p) ** j * (p / 2) ** (4 - j) * m for j, m in enumerate(a)
                    )
                )
                < 1e-12
            )
            target = np.kron(*([np.array([1 - p / 2, p / 2])] * 2))
            vals = np.sort(np.kron(target, target))[::-1]
            assert max(prefix(y) - np.cumsum(vals)) < 1e-11
            count += 1
    print(
        f"{len(states)} layer spectra sets and {count} channel outputs checked at every rank."
    )


if __name__ == "__main__":
    assert __debug__
    reject()
    channels()
