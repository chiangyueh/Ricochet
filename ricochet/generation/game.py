from dataclasses import dataclass

import numpy as np

N = 8
CELLS = N * N
ROBOTS = 4
DIRS = 4
ACTIONS = ROBOTS * DIRS
DR = (-1, 0, 1, 0)
DC = (0, 1, 0, -1)
STEP = (-N, 1, N, -1)
WALL_BIT = (1, 2, 4, 8)
OPPOSITE = (2, 3, 0, 1)


@dataclass
class Puzzle:
    walls: np.ndarray
    robots: np.ndarray
    target: int
    target_robot: int


def add_wall(walls, cell, d):
    r, c = divmod(cell, N)
    walls[cell] |= WALL_BIT[d]
    nr, nc = r + DR[d], c + DC[d]
    if 0 <= nr < N and 0 <= nc < N:
        walls[nr * N + nc] |= WALL_BIT[OPPOSITE[d]]


def generate_puzzle(rng: np.random.Generator) -> Puzzle:
    walls = np.zeros(CELLS, dtype=np.uint8)
    for i in range(N):
        walls[i] |= 1
        walls[(N - 1) * N + i] |= 4
        walls[i * N] |= 8
        walls[i * N + N - 1] |= 2


    n_corners = int(rng.integers(6, 10))
    corners = rng.choice(CELLS, size=n_corners, replace=False)
    for cell in corners:
        add_wall(walls, int(cell), int(rng.choice((0, 2))))
        add_wall(walls, int(cell), int(rng.choice((1, 3))))

    for _ in range(int(rng.integers(2, 6))):
        add_wall(walls, int(rng.integers(CELLS)), int(rng.integers(DIRS)))

    target = int(rng.choice(corners))
    target_robot = int(rng.integers(ROBOTS))
    while True:
        robots = rng.choice(CELLS, size=ROBOTS, replace=False).astype(np.int64)
        if robots[target_robot] != target:
            break
    return Puzzle(walls, robots, target, target_robot)


def wall_stop_table(walls: np.ndarray) -> np.ndarray:

    stop = np.zeros((CELLS, DIRS), dtype=np.int64)
    for cell in range(CELLS):
        for d in range(DIRS):
            cur = cell
            while not walls[cur] & WALL_BIT[d]:
                cur += STEP[d]
            stop[cell, d] = cur
    return stop


def apply_moves(P: np.ndarray, stop: np.ndarray, action: int):

    r, d = divmod(action, DIRS)
    p = P[:, r]
    s = stop[p, d]
    vertical = d in (0, 2)
    sign = -1 if d in (0, 3) else 1
    if vertical:
        along_p, line_p = p // N, p % N
        along_s = s // N
    else:
        along_p, line_p = p % N, p // N
        along_s = s % N
    dist = (along_s - along_p) * sign
    for q in range(ROBOTS):
        if q == r:
            continue
        pq = P[:, q]
        if vertical:
            along_q, line_q = pq // N, pq % N
        else:
            along_q, line_q = pq % N, pq // N
        dq = (along_q - along_p) * sign
        block = (line_q == line_p) & (dq >= 1) & (dq <= dist)
        dist = np.where(block, dq - 1, dist)
    out = P.copy()
    out[:, r] = p + dist * STEP[d]
    return out, dist > 0


def encode(P: np.ndarray) -> np.ndarray:
    return P[:, 0] + P[:, 1] * 64 + P[:, 2] * 4096 + P[:, 3] * 262144


def decode(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.int64)
    return np.stack([(codes >> (6 * i)) & 63 for i in range(ROBOTS)], axis=1)
