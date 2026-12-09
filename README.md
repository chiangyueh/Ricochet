# Ricochet — Robots Puzzle Transformer

A Transformer-based solver for 8×8 Ricochet Robots puzzles that predicts the move policy and remaining moves to guide the search. Training data is generated using BFS, providing the minimum number of moves and all optimal next actions.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Dataset

`data/`

- `*.npz`: board states, optimal action masks, and remaining moves
- `*_puzzles.json`: initial board configurations and shortest solutions

## Data Generation

```bash
python -m ricochet generate
```

## Training

```bash
python -m ricochet train
```

## Evaluation

```bash
python -m ricochet evaluate
```

