import numpy as np

from ..generation.game import CELLS, DC, DIRS, DR, N, ROBOTS, WALL_BIT

_MATS = [((1, 0), (0, 1)), ((0, 1), (-1, 0)), ((-1, 0), (0, -1)), ((0, -1), (1, 0)),
         ((1, 0), (0, -1)), ((-1, 0), (0, 1)), ((0, 1), (1, 0)), ((0, -1), (-1, 0))]


def _build():
    perm = np.zeros((8, CELLS), np.int64)
    dmap = np.zeros((8, DIRS), np.int64)
    wmap = np.zeros((8, 16), np.uint8)
    h = (N - 1) / 2
    for t, A in enumerate(_MATS):
        for cell in range(CELLS):
            r, c = divmod(cell, N)
            y, x = r - h, c - h
            nr = A[0][0] * y + A[0][1] * x + h
            nc = A[1][0] * y + A[1][1] * x + h
            perm[t, cell] = int(round(nr)) * N + int(round(nc))
        for d in range(DIRS):
            vr = A[0][0] * DR[d] + A[0][1] * DC[d]
            vc = A[1][0] * DR[d] + A[1][1] * DC[d]
            dmap[t, d] = [k for k in range(DIRS) if (DR[k], DC[k]) == (vr, vc)][0]
        for w in range(16):
            wmap[t, w] = sum(WALL_BIT[dmap[t, d]] for d in range(DIRS) if w & WALL_BIT[d])
    return perm, dmap, wmap


PERM, DMAP, WMAP = _build()


def augment(walls, robots, target, trobot, mask, rng):

    B = len(walls)
    ar = np.arange(B)
    t = rng.integers(0, 8, size=B)
    w2 = np.empty_like(walls)
    w2[ar[:, None], PERM[t]] = WMAP[t[:, None], walls]
    rob = PERM[t[:, None], robots]
    tgt = PERM[t, target]

    sigma = np.argsort(rng.random((B, ROBOTS)), axis=1)
    rob2 = np.empty_like(rob)
    rob2[ar[:, None], sigma] = rob
    tr2 = sigma[ar, trobot]

    k = np.repeat(np.arange(ROBOTS), DIRS)
    d = np.tile(np.arange(DIRS), ROBOTS)
    new_idx = sigma[:, k] * DIRS + DMAP[t][:, d]
    m2 = np.zeros_like(mask)
    m2[ar[:, None], new_idx] = mask
    return w2, rob2, tgt, tr2, m2
