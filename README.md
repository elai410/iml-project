# Latent programs for depth generalization

Does routing that cannot read operand values extrapolate better? This repository trains
looped Transformers on nested modular arithmetic (train on nesting depth 1 to 4, test
on 5 to 16) and compares a compiler that never sees the executed operands with an
otherwise identical one that does.

Status: research code under active development. No result in this repository is final.

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install torch pytest            # CPU wheels are enough for width 64
python -m pytest -q                 # about 2 seconds, no GPU and no data needed
```

## What each file does

| File | Purpose |
| --- | --- |
| `lp/data.py` | Trees with exact depth and size, uniform and no-absorption operand samplers, infix and postfix serialization, the evaluation splits, the training sampler, batching. |
| `lp/models.py` | STD, LOOP, the two-stage compiler and executor (arms VIS, ANCHOR, BLIND), ORACLE. Softmax or nearest-match (geometric) attention. Static or per-step programs. |
| `lp/train.py` | Trains one arm, selects a checkpoint on validation depth 5, evaluates every split at T and 2T steps, and writes per-expression and per-operator results plus routing diagnostics. |
| `scripts/dataset_stats.py` | How much of a deep expression can change its answer, under mod 10, mod 7, and the no-absorption sampler. |
| `tests/` | Known-answer and invariance tests for the data and every model configuration. |

## The arms

| Arm | Routing is computed from | Notes |
| --- | --- | --- |
| `std` | the full expression, 12 untied layers | fixed depth |
| `loop` | the full expression, one tied block run 2T steps | `--family geometric` gives the Neural Data Router style baseline |
| `vis` | the expression with its true operands, by the compiler | control |
| `anchor` | the expression with random operands unrelated to the executed ones | `--anchor_mode fresh` (new digits per expression) or `shared` (one set per template) |
| `blind` | the expression with operands masked | |
| `oracle` | the true child pointers | executor only; upper bound for execution |

Design switches: `--program static|per_step` (one set of maps reused at every executor
step, or a new set per step), `--exec_codes none|compiler` (the executor receives only the
maps, or also the compiler's state vectors), `--aux_w` (weight of the loss on every
subexpression's value, 0 for final answers only), `--fmt infix|postfix`, `--p`.

## One run

```
python -m lp.train --arm anchor --program static --exec_codes none --minutes 30 --seed 0 --out runs/anchor_s0
```

Every number in a report is recomputed from `per_item.csv.gz` and `per_node.csv.gz` in the
run folders. Training on one CPU core at width 64 runs about 7 steps per second for the
two-stage arms and about 19 for ORACLE (measured on a 2-core cloud machine, 17 December 2026).
