# <ID>: <title>

A starting point; change anything. Copy this folder to `shared/helen/<ID>_<name>/` and fill it in.

| | |
| --- | --- |
| Kind | confirmatory (decided before seeing test numbers) or exploratory |
| Who and where | person, machine, date and time |
| Code | repository and commit; the exact model code if it lives elsewhere |
| Runs | how many, which seeds; `runs/` holds one folder per run |
| Splits read | which splits were evaluated, and which were used to choose anything |

## Question

What this set tests, and what result would support or contradict the shared hypothesis.

## What was run

The architecture, its size (parameters), and every setting that matters: optimizer, learning rate,
batch size, number of updates and training expressions, curriculum, losses, how checkpoints and step
counts were chosen. Exact commands, or a script that reproduces the runs.

## How it differs from Eddy's protocol

| Aspect | Eddy (E1) | This set |
| --- | --- | --- |
| Training data | `lp/data.py` generator, depths 1 to 4, at most 10 operators, uniform operands | |
| Training budget | at most 1,280,000 expressions (20,000 updates of 64) | |
| Model size | about 104,000 parameters (two-stage arms) | |
| Parse supervision | none outside the ORACLE arm | |
| Auxiliary loss | every subexpression's value | |
| Choices made on | validation only | |
| Seeds | 2 or 3 | |
| Evaluation | `default_splits(0.25)`, data seed 1234, scored by `scripts/analyze.py` | |

## Files

What each file in `runs/` and `analysis/` holds, where it differs from `shared/README.md`.

## Reading it

What the numbers can and cannot be used for; anything a reader comparing this set with Eddy's should
know.
