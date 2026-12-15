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

## Export

```bash
python -m ricochet export --out examples/ricochet.html
```

## Experimental Results

| Test Set | Puzzles | Solved ↑ | Optimal ↑ |
|---|---:|---:|---:|
| Random | 1,869 | 100% | 96.7% |
| Hard | 300 | 100% | 59.7% |

Optimality is measured against the shortest solution computed by BFS.

<h2>Solution Demo · <a href="https://chiangyueh.github.io/Transformer-Ricochet-Robots-Solver/examples/">Play Online</a></h2>

<p align="center">
  <img src="examples/ricochet.gif" width="400">
</p>