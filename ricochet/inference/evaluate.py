import json

import numpy as np
import torch

from ..model.transformer import RicochetTransformer
from .predict import solve


def evaluate(cfg):
    torch.set_num_threads(cfg["train"]["threads"])
    ckpt = torch.load(cfg["weights"])
    model = RicochetTransformer(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    for name in ("test", "test_hard"):
        puzzles = json.load(open(f"{cfg['data']['dir']}/{name}_puzzles.json"))
        depth = np.array([p["depth"] for p in puzzles])
        need = np.array([p["min_robots"] for p in puzzles])
        found = np.array([len(plan) if (plan := solve(model, p)) else -1 for p in puzzles])
        print(f"\n{name} ({len(puzzles)} puzzles)")
        for label, key in (("Optimal moves", depth), ("Required robots", need)):
            for g in np.unique(key):
                m = key == g
                print(f"  {label} {g:>2}: {m.sum():>4} puzzles  Solved: {(found[m] > 0).mean():6.1%}  "
                      f"Optimal: {(found[m] == depth[m]).mean():6.1%}")
        print(f"  Overall: Solved: {(found > 0).mean():.1%}  Optimal: {(found == depth).mean():.1%}")