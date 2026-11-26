import json
import os
from multiprocessing import Pool

import numpy as np

from .game import CELLS, ROBOTS, Puzzle, add_wall, decode, generate_puzzle
from .solver import min_robots, shortest_depth, solve

SPLIT_ID = {"train": 0, "val": 1, "test": 2}


def _mutate(pz, rng):

    walls, robots, target, tr = pz.walls.copy(), pz.robots.copy(), pz.target, pz.target_robot
    u = rng.random()
    if u < 0.6:
        r = int(rng.integers(ROBOTS))
        robots[r] = rng.choice(np.setdiff1d(np.arange(CELLS), robots))
    elif u < 0.8:
        cell = int(rng.integers(CELLS))
        add_wall(walls, cell, int(rng.choice((0, 2))))
        add_wall(walls, cell, int(rng.choice((1, 3))))
    else:
        vertical = (walls & 1).astype(bool) | (walls & 4).astype(bool)
        horizontal = (walls & 2).astype(bool) | (walls & 8).astype(bool)
        target = int(rng.choice(np.flatnonzero(vertical & horizontal)))
        tr = int(rng.integers(ROBOTS))
    return pz if robots[tr] == target else Puzzle(walls, robots, target, tr)


def _difficulty(pz):

    d = shortest_depth(pz, max_depth=12)
    if d < 1:
        return None
    return d + 3 * (min_robots(pz, d) if d >= 4 else 1)


def hard_puzzle(rng, iters=40):

    pz = generate_puzzle(rng)
    best = _difficulty(pz)
    while best is None:
        pz = generate_puzzle(rng)
        best = _difficulty(pz)
    for _ in range(iters):
        cand = _mutate(pz, rng)
        score = _difficulty(cand)
        if score is not None and score >= best:
            pz, best = cand, score
    return pz


def _work(args):
    seed, split, i, hard = args
    if hard:
        pz = hard_puzzle(np.random.default_rng([seed, SPLIT_ID[split], i, 7]))
    else:
        pz = generate_puzzle(np.random.default_rng([seed, SPLIT_ID[split], i]))
    sol = solve(pz, max_depth=12 if hard else 10)
    if sol.depth < 1:
        return None

    rng = np.random.default_rng([seed, SPLIT_ID[split], i, 1])
    samples = []
    for d, (codes, masks) in enumerate(zip(sol.path_states, sol.path_masks)):
        pick = rng.choice(len(codes), size=min(2, len(codes)) if d > 0 else 1, replace=False)
        for j in sorted(pick.tolist()):
            samples.append((int(codes[j]), sol.depth - d, int(masks[j])))
    puzzle = {"walls": pz.walls.tolist(), "robots": pz.robots.tolist(), "target": pz.target,
              "target_robot": pz.target_robot, "depth": sol.depth,
              "min_robots": min_robots(pz, sol.depth), "solution": sol.solution}
    return puzzle, samples


def generate(cfg, names):
    out = cfg["data"]["dir"]
    os.makedirs(out, exist_ok=True)
    for name in names or cfg["data"]["sets"]:
        count, hard = cfg["data"]["sets"][name]
        jobs = [(cfg["seed"], name.split("_")[0], i, hard) for i in range(count)]
        with Pool() as pool:
            results = [r for r in pool.imap(_work, jobs, chunksize=4) if r]
        puzzles = [p for p, _ in results]
        rows = [(p, s) for p, samples in results for s in samples]
        np.savez_compressed(
            f"{out}/{name}.npz",
            walls=np.array([p["walls"] for p, _ in rows], np.uint8),
            robots=decode([s[0] for _, s in rows]).astype(np.int8),
            target=np.array([p["target"] for p, _ in rows], np.int8),
            target_robot=np.array([p["target_robot"] for p, _ in rows], np.int8),
            remain=np.array([s[1] for _, s in rows], np.int8),
            mask=np.array([s[2] for _, s in rows], np.uint16),
        )
        json.dump(puzzles, open(f"{out}/{name}_puzzles.json", "w"))
