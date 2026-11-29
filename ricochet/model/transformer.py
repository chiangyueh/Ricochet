import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..generation.game import CELLS, DIRS, ROBOTS

MAX_REMAIN = 12


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_ratio * d)
        self.fc2 = nn.Linear(mlp_ratio * d, d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.heads
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, h, D // h).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(D // h)
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class RicochetTransformer(nn.Module):
    def __init__(self, d, layers, heads):
        super().__init__()
        self.config = dict(d=d, layers=layers, heads=heads)
        self.wall = nn.Embedding(16, d)
        self.occ = nn.Embedding(ROBOTS + 1, d)
        self.tgt = nn.Embedding(ROBOTS + 1, d)
        self.pos = nn.Parameter(torch.randn(CELLS + 1, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.policy = nn.Linear(d, DIRS)
        self.value = nn.Linear(d, MAX_REMAIN + 1)

    def forward(self, walls, robots, target, trobot):

        B = walls.shape[0]
        ar = torch.arange(B)
        occ = torch.zeros(B, CELLS, dtype=torch.long)
        occ[ar[:, None], robots] = torch.arange(1, ROBOTS + 1).expand(B, ROBOTS)
        tgt = torch.zeros(B, CELLS, dtype=torch.long)
        tgt[ar, target] = trobot + 1
        x = self.wall(walls) + self.occ(occ) + self.tgt(tgt)
        cls = torch.zeros(B, 1, x.shape[-1])
        x = torch.cat([x, cls], 1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        rob = x[ar[:, None], robots]
        policy = self.policy(rob).reshape(B, ROBOTS * DIRS)
        value = self.value(x[:, CELLS])
        return policy, value
