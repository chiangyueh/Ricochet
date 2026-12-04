import numpy as np
import torch

from ..generation.game import ACTIONS, apply_moves, encode, wall_stop_table


@torch.no_grad()
def beam_solve(model, puzzle, width=32, max_depth=20):


    model.eval()
    walls = torch.tensor(puzzle["walls"], dtype=torch.long)
    stop = wall_stop_table(np.array(puzzle["walls"]))
    target, tr = puzzle["target"], puzzle["target_robot"]

    def infer(R):
        n = len(R)
        logits, value = model(walls.expand(n, -1), torch.as_tensor(R),
                              torch.full((n,), target), torch.full((n,), tr))
        remain = (torch.softmax(value, -1) * torch.arange(value.shape[1])).sum(-1)
        return torch.log_softmax(logits, -1).numpy(), remain.numpy()

    R = np.array([puzzle["robots"]], np.int64)
    scores, paths = np.zeros(1), [[]]
    seen = {int(encode(R)[0])}
    logp, _ = infer(R)
    for _ in range(max_depth):
        cands = []
        for a in range(ACTIONS):
            Q, moved = apply_moves(R, stop, a)
            for j in np.flatnonzero(moved):
                cands.append((scores[j] + logp[j, a], Q[j], paths[j] + [a]))
        cands.sort(key=lambda c: -c[0])
        new = []
        for c in cands:
            if c[1][tr] == target:
                return c[2]
            code = int(encode(c[1][None])[0])
            if code not in seen:
                seen.add(code)
                new.append(c)
                if len(new) == 2 * width:
                    break
        if not new:
            return None
        Q = np.stack([c[1] for c in new])
        lp, remain = infer(Q)
        keep = np.argsort(-(np.array([c[0] for c in new]) - remain), kind="stable")[:width]
        scores, R, paths, logp = np.array([new[i][0] for i in keep]), Q[keep], [new[i][2] for i in keep], lp[keep]
    return None


def solve(model, puzzle):

    for width in (32, 64, 128, 256):
        plan = beam_solve(model, puzzle, width)
        if plan:
            return plan
    return None
