# Latent programs for depth generalization

Can a model that learns its own program extrapolate from shallow to deep nesting? This
repository trains looped Transformers on nested modular arithmetic (train on nesting depth
1 to 4, test on 5 to 16). A compiler that never sees the executed operands emits attention
maps (the program), and an attention-free executor moves values along them. The main
comparison is how the compiler routes: by token offsets, by an absolute nesting state, or
by the difference in nesting level between tokens (depth-relative attention).

Two researchers share this repository: Eddy Lai and Helen. Results live in `shared/` (one folder per
result set, each with an `EXPERIMENT.md`), documents in `docs/`, and notes for AI agents in
`CLAUDE.md`. Start with `docs/STATUS.md`.

Status, 21 December 2026: the preregistered grid (E1) and its preregistered follow-up (E7) are complete
and analysed; the exploratory sets E2 to E6 are complete and labelled as exploratory.

| Read | For |
| --- | --- |
| `docs/STATUS.md` | where things stand and what is left |
| `docs/CONTEXT.md` | the question, task, data, models and protocol |
| `docs/FOLLOWUP_MODEL.md` | the follow-up model (E5 to E7) in detail |
| `docs/EXPERIMENTS.md` | every result set and how they differ |
| `docs/FINDINGS.md` | the numbers, generated from the result files |
| `docs/CLAIMS.md` | what the numbers support |
| `shared/README.md` | result folders and file formats |
| `CLAUDE.md` | notes for AI agents working here |

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install torch numpy pandas matplotlib tabulate pytest   # CPU wheels are enough for width 64
python -m pytest -q                 # no GPU and no data needed
```

## What each file does

| File | Purpose |
| --- | --- |
| `lp/data.py` | Trees with exact depth and size, uniform and no-absorption operand samplers, infix and postfix serialization, the evaluation splits, the training sampler, batching. |
| `lp/models.py` | STD, LOOP, the two-stage compiler and executor (arms VIS, ANCHOR, BLIND), ORACLE. Softmax or nearest-match (geometric) attention. Static or per-step programs. |
| `lp/train.py` | Trains one arm, selects a checkpoint on validation depth 5, evaluates every split at T and 2T steps, and writes per-expression and per-operator results plus routing diagnostics. |
| `scripts/run_grid.py` | Runs a grid of training runs several at a time; resumable; packs `results.tar.gz`. |
| `scripts/make_grids.py` | Writes `configs/overnight.json`, the grid of the preregistered comparison. |
| `scripts/analyze.py` | Step-budget choice on validation, tables, the preregistered contrasts with a two-level bootstrap, `numbers.json`. |
| `scripts/export_data.py` | Writes the test sets and a training stream to JSON-lines files for any framework. |
| `scripts/score_predictions.py` | Turns another model's predictions into a run folder that `analyze.py` reads. |
| `scripts/diagnostics.py` | Exploratory, per run: where each two-stage map points against the true parse (`diag_program.csv.gz`) and accuracy against executor steps from 0.75T to 4T (`diag_sweep.csv`). |
| `scripts/routing_repair.py` | Exploratory, per two-stage run: the run's own executor given the true parse in its own head order, at its budget and at 4T (`diag_repair.csv`). |
| `scripts/figures.py` | E1's figures from the analysis outputs and the diagnostics. |
| `scripts/make_explore_grid.py`, `scripts/train_then_eval.py` | Exploratory grids: arm definitions, and training followed by test-time variants. |
| `scripts/evaluate.py` | A trained run under a test-time variant: nesting mask, shape prior, threshold or argmax programs. |
| `scripts/analyze_explore.py` | Analysis of an exploratory grid, every run under every variant. |
| `scripts/read_rule.py`, `scripts/unseen_relations.py`, `scripts/eval_far.py`, `scripts/dev_checks.py` | Exploratory checks: the learned program read as a rule; relations met only out of range; depths 16 to 32; variants on the dev splits. |
| `scripts/index_results.py` | Index of every shared result set: run settings and commands, checksums, `shared/RESULTS_INDEX.csv`. |
| `scripts/findings.py` | `docs/FINDINGS.md`, every number read from the result files. |
| `configs/contrasts.json` | The contrasts that `PREREGISTRATION.md` fixes. |
| `scripts/dataset_stats.py` | How much of a deep expression can change its answer, under mod 10, mod 7, and the no-absorption sampler. |
| `tests/` | Known-answer and invariance tests for the data and every model configuration. |

## Figures

| Figure | Shows | Made by |
| --- | --- | --- |
| `shared/eddy/E1_preregistered_grid/figures/fig_depth.png` | E1 answer accuracy against nesting depth, per arm | `scripts/figures.py` |
| `shared/eddy/E1_preregistered_grid/figures/fig_contrasts.png` | E1 contrasts with intervals and verdicts | `scripts/figures.py` |
| `shared/eddy/E1_preregistered_grid/figures/fig_mechanism.png` | E1 per-operator accuracy by subtree height at depths 12 and 16, and the executor step sweep | `scripts/figures.py` |
| `shared/eddy/E5_exploratory_grid/figures/fig_explore_depth.png` | E5 answer accuracy against nesting depth for six exploratory configurations, mean over seeds with the seeds' range | `scripts/fig_explore.py` |

## The arms

| Arm | Routing is computed from | Notes |
| --- | --- | --- |
| `std` | the full expression, 12 untied layers | fixed depth |
| `loop` | the full expression, one tied block run 2T steps | `--family geometric` gives the Neural Data Router style baseline |
| `vis` | the expression with its true operands, by the compiler | control |
| `anchor` | the expression with random operands unrelated to the executed ones | `--anchor_mode fresh` (new digits per expression) or `shared` (one set per template) |
| `blind` | the expression with operands masked | |
| `oracle` | the true child pointers | executor only; upper bound for execution |
| `sop` | token types and nesting levels only (a lookup table) | exploratory structure-only program; `--executor circuit` for the circuit executor |

Routing structure (compiler, pointer heads, and LOOP): `--struct none|abs|rel`. `abs` adds an
embedding of each token's nesting level to its input. `rel` adds to every attention score a
learned bias indexed by the clamped difference in nesting level between query and key, the
direction, and the key's token type, so that shifting every level by a constant changes
nothing. `--coord given` takes the level from bracket counts; `--coord learned` learns it as
a running sum of one learned increment per token type. `--rand_pos M` trains and tests with
random increasing positions from [0, M).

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

## The overnight grid and its analysis

```
python scripts/make_grids.py                                  # writes configs/overnight.json
python scripts/run_grid.py --grid configs/overnight.json --out runs/overnight --jobs 4
python scripts/analyze.py --runs runs/overnight --out results/overnight
```

`run_grid.py` skips finished runs, so the same command resumes after an interruption.
`analyze.py` writes `analysis.md`, the tables behind it, and `numbers.json`.
`PREREGISTRATION.md` fixes the endpoints and the decision rules before the grid runs.

Sensitivity analysis: the same analysis on the runs whose training accuracy at depth 4 ended at
0.90 or above (`trained` = 1 in `selected.csv`).

```
mkdir -p runs/overnight_trained
python -c "import csv,os; [os.symlink(os.path.abspath('runs/overnight/'+r['run']), 'runs/overnight_trained/'+r['run']) for r in csv.DictReader(open('results/overnight/selected.csv')) if float(r['trained'])==1]"
python scripts/analyze.py --runs runs/overnight_trained --out results/sensitivity_trained
```

Exploratory diagnostics and the figures:

```
for r in runs/overnight/*/; do python scripts/diagnostics.py --run "$r"; done
for r in runs/overnight/anchor_* runs/overnight/vis_*; do python scripts/routing_repair.py --run "$r"; done
python scripts/figures.py --analysis results/overnight --runs runs/overnight --out figures
```

## The exploratory round

```
python scripts/make_explore_grid.py --minutes 150 --plan sopc_i2:0-2,sopc:0-2 --out configs/explore.json
python scripts/run_grid.py --grid configs/explore.json --out runs/explore --jobs 4
python scripts/analyze_explore.py --runs runs/explore --out results/explore
python scripts/evaluate.py --run runs/explore/sopc_i2_j0_s0 --mults 1,2 --shape shallow --disc thresh --tag shallow_thr
python scripts/read_rule.py --run runs/explore/sopc_i2_j0_s0 --shape shallow
python scripts/eval_far.py --run runs/explore/sopc_i2_j0_s0 --variant shallow_thr=-:shallow:thresh
```

Each exploratory set's `EXPERIMENT.md` in `shared/eddy/` gives the plan it ran.

## Shared results

```
python scripts/index_results.py      # run_settings.csv and MANIFEST.sha256 per set, shared/RESULTS_INDEX.csv
python scripts/findings.py           # docs/FINDINGS.md
```

## Running another design on the same task

```
python scripts/export_data.py --out data             # data/splits/*.jsonl and data/train.jsonl.gz (1,000,000 expressions)
# train any model on data/train.jsonl.gz; choose checkpoints on data/splits/val.jsonl only
# write preds.csv with columns split,idx,pred for every line of every file in data/splits/
python scripts/score_predictions.py --pred preds.csv --name mydesign_s0 --out shared/helen/H1_mydesign/runs \
    --n_params 150000 --train_examples 1280000 --notes "what the model is"
python scripts/analyze.py --runs shared/helen/H1_mydesign/runs --out shared/helen/H1_mydesign/analysis
```

`shared/helen/README.md` has the details.

`score_predictions.py` rebuilds the test sets from `lp/data.py` and checks every row against
them, so predictions on the wrong expressions stop with a message. Its run folders can sit
beside the grid's runs in one folder, and `analyze.py` then puts every design in one table.
