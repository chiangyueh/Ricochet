from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .game import ACTIONS, ROBOTS, Puzzle, apply_moves, decode, encode, wall_stop_table

MAX_STATES = 3_000_000


@dataclass
class Solution:
    depth: int
    path_states: list = field(default_factory=list)
    path_masks: list = field(default_factory=list)
    solution: list = field(default_factory=list)


def _expand(codes, stop, movable=None):

    P = decode(codes)
    children = np.zeros((ACTIONS, len(codes)), dtype=np.int64)
    valid = np.zeros((ACTIONS, len(codes)), dtype=bool)
    for a in range(ACTIONS):
        if movable is None or a // 4 in movable:
            Q, moved = apply_moves(P, stop, a)
            children[a] = encode(Q)
            valid[a] = moved
    return children, valid


def _bfs(puzzle, max_depth, movable=None):

    stop = wall_stop_table(puzzle.walls)
    layers = [encode(puzzle.robots[None, :].astype(np.int64))]
    visited = layers[0]
    for _ in range(max_depth):
        children, valid = _expand(layers[-1], stop, movable)
        nxt = np.unique(children[valid])
        nxt = nxt[~np.isin(nxt, visited, assume_unique=True)]
        hit = ((nxt >> (6 * puzzle.target_robot)) & 63) == puzzle.target
        if hit.any():
            return layers, nxt[hit]
        layers.append(nxt)
        visited = np.union1d(visited, nxt)
        if len(visited) > MAX_STATES or len(nxt) == 0:
            break
    return layers, None


def shortest_depth(puzzle: Puzzle, movable=None, max_depth=12) -> int:
    layers, goal = _bfs(puzzle, max_depth, movable)
    return len(layers) if goal is not None else -1


def min_robots(puzzle: Puzzle, depth: int) -> int:

    others = [r for r in range(ROBOTS) if r != puzzle.target_robot]
    for k in range(ROBOTS - 1):
        for sub in combinations(others, k):
            if shortest_depth(puzzle, {puzzle.target_robot, *sub}, depth) == depth:
                return k + 1
    return ROBOTS


def solve(puzzle: Puzzle, max_depth=10) -> Solution:
    layers, goal = _bfs(puzzle, max_depth)
    if goal is None:
        return Solution(-1)
    stop = wall_stop_table(puzzle.walls)


    D = len(layers)
    on_path = [None] * D + [goal]
    masks = [None] * D
    for d in range(D - 1, -1, -1):
        children, valid = _expand(layers[d], stop)
        good = valid & np.isin(children, on_path[d + 1]).reshape(children.shape)
        keep = good.any(axis=0)
        on_path[d] = layers[d][keep]
        masks[d] = (good[:, keep].astype(np.int64) << np.arange(ACTIONS)[:, None]).sum(axis=0)


    sol, cur = [], layers[0]
    for d in range(D):
        m = int(masks[d][np.searchsorted(on_path[d], cur[0])])
        a = (m & -m).bit_length() - 1
        sol.append(a)
        cur = encode(apply_moves(decode(cur), stop, a)[0])
    return Solution(D, on_path[:D], masks, sol)
