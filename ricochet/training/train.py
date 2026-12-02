import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .augment import augment
from ..model.transformer import MAX_REMAIN, RicochetTransformer

KEYS = ("walls", "robots", "target", "target_robot", "mask", "remain")


def load(path, take=None, seed=0):
    z = np.load(path)
    d = {k: z[k].astype(np.int64) for k in ("walls", "robots", "target", "target_robot", "remain")}
    d["mask"] = ((z["mask"].astype(np.int64)[:, None] >> np.arange(16)) & 1).astype(bool)
    if take:
        idx = np.sort(np.random.default_rng([seed, 99]).choice(len(d["remain"]), take, replace=False))
        d = {k: v[idx] for k, v in d.items()}
    return d


def losses(model, walls, robots, target, trobot, mask, remain):
    policy, value = model(walls, robots, target, trobot)
    logp = torch.log_softmax(policy, -1)
    p_loss = -torch.logsumexp(logp.masked_fill(~mask, -1e9), -1).mean()
    v_loss = F.cross_entropy(value, remain.clamp(max=MAX_REMAIN))
    acc = mask.gather(1, policy.argmax(-1, keepdim=True)).float().mean()
    return p_loss, v_loss, acc


def train(cfg):
    seed, tc, data = cfg["seed"], cfg["train"], cfg["data"]["dir"]
    torch.manual_seed(seed)
    torch.set_num_threads(tc["threads"])
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(seed)

    parts = [load(f"{data}/train.npz", tc["random_samples"], seed), load(f"{data}/train_hard.npz")]
    train = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    vals = {name: load(f"{data}/{name}.npz") for name in ("val", "val_hard")}
    n, batch = len(train["remain"]), tc["batch"]
    steps = n // batch
    total = steps * tc["epochs"]
    warm = min(500, total // 20)

    model = RicochetTransformer(**cfg["model"])
    decay = [p for name, p in model.named_parameters() if p.dim() >= 2 and name != "pos"]
    other = [p for name, p in model.named_parameters() if not (p.dim() >= 2 and name != "pos")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]},
                             {"params": other, "weight_decay": 0.0}], lr=tc["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    t0 = time.time()
    for ep in range(1, tc["epochs"] + 1):
        model.train()
        perm = rng.permutation(n)
        run = np.zeros(3)
        for b in range(steps):
            idx = np.sort(perm[b * batch:(b + 1) * batch])
            w, r, t, tr, m = augment(train["walls"][idx], train["robots"][idx], train["target"][idx],
                                     train["target_robot"][idx], train["mask"][idx], rng)
            p_loss, v_loss, acc = losses(model, *map(torch.as_tensor, (w, r, t, tr, m, train["remain"][idx])))
            opt.zero_grad()
            (p_loss + 0.5 * v_loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += [p_loss.item(), v_loss.item(), acc.item()]
            if (b + 1) % 200 == 0:
                run[:] = 0

        model.eval()
        with torch.no_grad():
            for name, v in vals.items():
                accs = [losses(model, *(torch.as_tensor(v[k][i:i + 1000]) for k in KEYS))[2]
                        for i in range(0, len(v["remain"]), 1000)]
        torch.save({"config": cfg["model"], "state_dict": model.state_dict()}, cfg["weights"])
