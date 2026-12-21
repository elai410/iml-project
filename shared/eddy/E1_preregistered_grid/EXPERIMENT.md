# E1: Preregistered overnight grid (confirmatory)

| | |
| --- | --- |
| Kind | Confirmatory. The endpoint, the contrasts P1 to P4 and S1 to S8, and their decision rules were fixed in `PREREGISTRATION.md` before the first run. |
| Who and where | Eddy's Mac, from 00:17 ET on Sunday 20 December 2026; four runs at a time, one CPU core each. |
| Code | `lp/` as in commit `899ff00`, unchanged in `9edaa33`, the commit that froze the preregistration and added the grid tiers. |
| Runs | Every run of `configs/overnight.json` (14 arms), all finished. The confirmatory analysis uses all of them. `run_settings.csv` lists each run with its command. |
| Splits read | Validation and every test split, at evaluation scale 0.25. No dev splits. |

## Question

Two-stage models: a compiler reads the expression with its digits replaced (ANCHOR: random digits,
fresh for every operand set) and writes a program, one set of attention maps; an attention-free
executor moves the real values along those maps for T or 2T steps. Does depth-relative routing in
the compiler (a learned bias indexed by the clamped difference in nesting level between query and
key, the direction and the key's token type) let the program extrapolate from training depths 1 to 4
to Test D (depths 5 to 8, up to 24 operators)?

| ID | Contrast on Test D answer accuracy | Supported if |
| --- | --- | --- |
| P1 | anchor_rel_given minus anchor_none | difference at least 0.20 and Holm p below 0.05 |
| P2 | anchor_rel_given minus anchor_abs | difference at least 0.20 and Holm p below 0.05 |
| P3 | anchor_rel_given minus loop_rel_given | difference above 0 and Holm p below 0.05 |
| P4 | anchor_rel_given minus vis_rel_given | lower end of the 95% interval above -0.05 |

S1 to S8 are secondary and uncorrected (`configs/contrasts.json`). S1 is an equivalence test of the
learned against the given nesting counter (bound 0.10, 90% interval).

## The arms

| Arm | What it is | Main options |
| --- | --- | --- |
| `anchor_rel_given` | compiler reads random digits; depth-relative bias; nesting level counted from brackets | `--arm anchor --struct rel --coord given` |
| `anchor_rel_learned` | as above, nesting level learned as a running sum of one learned increment per token type | `--coord learned` |
| `anchor_abs` | compiler reads random digits; each token's absolute nesting level added to its input | `--struct abs` |
| `anchor_none` | compiler reads random digits; routing from content and token offsets only | `--struct none` |
| `vis_rel_given` | as anchor_rel_given, but the compiler reads the true digits | `--arm vis` |
| `loop_rel_given`, `loop_none` | one looped Transformer block run 2T steps, with or without the bias | `--arm loop` |
| `oracle` | the executor given the true child pointers; upper bound for execution | `--arm oracle` |
| `vis_none` | VIS without nesting structure | `--arm vis --struct none` |
| `vis_rel_given_codes` | VIS whose executor also receives the compiler's state vectors | `--exec_codes compiler` |
| `vis_rel_learned` | VIS with the learned counter | `--arm vis --coord learned` |
| `blind_rel_given` | compiler reads the expression with operands masked | `--arm blind` |
| `anchor_rel_learned_randpos` | anchor_rel_learned trained and tested with random increasing positions drawn from [0, 256) | `--rand_pos 256` |
| `std` | a standard 12-layer Transformer, fixed depth | `--arm std` |

Every two-stage arm uses a static program (one set of maps reused at every executor step) that
reaches the executor through the maps alone (`--program static --exec_codes none`), except
`vis_rel_given_codes`.

## Training (every arm)

- Width 64, 4 attention heads, 2 pointer heads in the two-stage arms.
- AdamW, learning rate 1e-3, weight decay 0.01, 200 warm-up steps. A batch is 8 templates with 8
  operand sets each (64 expressions).
- Depths 1 to 4, at most 10 operators, operands uniform; templates of the validation set and of
  Test A are held out of training.
- Depth curriculum: the next depth starts once training accuracy at the current one passes 95%, or
  after 3,000 steps at a stage.
- Loss on the final answer plus a loss on every subexpression's value (weight 1).
- Step jitter 3: in training the executor runs 0 to 3 random extra steps. The exploratory sets E2 to
  E6 use no jitter unless a run's name says `j3`.
- Budget: 20,000 updates or 90 minutes of training, whichever comes first. LOOP runs 2T steps per
  update, so it makes fewer updates in 90 minutes; the LOOP comparison is matched in wall-clock time.
- Checkpoint: best validation accuracy at depth 5, checked every 1,000 steps (ties broken at depth 4).

## Evaluation

Every split at T and 2T executor steps (T = depth + 2). The budget is chosen per run on validation
depth 5, ties to T. Answers in `per_item.csv.gz`, per-operator values in `per_node.csv.gz`, routing
diagnostics in `diagnostics.json` (anchor sensitivity for ANCHOR; value dependence, and for VIS an
anchor transplant, for the others).

## Files

| Path | What it holds |
| --- | --- |
| `runs/<run>/` | one folder per run; the file formats are in `shared/README.md` |
| `runs/<run>/diag_sweep.csv` | accuracy against executor steps from 0.75T to 4T (`scripts/diagnostics.py`; exploratory) |
| `runs/<run>/diag_repair.csv` | the run's own executor given the true parse (`scripts/routing_repair.py`; exploratory; ANCHOR and VIS runs) |
| `analysis/confirmatory/` | `scripts/analyze.py` on every run: `analysis.md`, `arms.csv`, `contrasts.csv`, `numbers.json`, `runs.csv`, `selected.csv`, `by_depth.csv`, `by_height.csv` |
| `analysis/sensitivity_trained/` | the same analysis on the runs whose training accuracy at depth 4 ended at 0.90 or above (`trained` = 1 in `selected.csv`), as the preregistration requires |
| `analysis/exploratory_diagnostics/` | step sweep, routing repair, and test-time probes on the dev splits (`scripts/probe_test_time.py`); exploratory |
| `figures/` | `fig_depth.png`, `fig_contrasts.png`, `fig_mechanism.png` (`scripts/figures.py`) |

## Reproduce

```
python scripts/make_grids.py                                  # configs/overnight.json
python scripts/run_grid.py --grid configs/overnight.json --out runs/overnight --jobs 4
python scripts/analyze.py --runs runs/overnight --out results/overnight
```

`run_settings.csv` gives each run's own command. The analysis alone runs from the stored per-item
files: `python scripts/analyze.py --runs shared/eddy/E1_preregistered_grid/runs --out results/e1`.

## Reading it

- Verdicts and the numbers behind them: `docs/FINDINGS.md` (generated) and
  `analysis/confirmatory/analysis.md`.
- Some runs ended below the 0.90 training bar at depth 4. The preregistration keeps them in the
  primary analysis and drops them in the sensitivity analysis; `docs/FINDINGS.md` names them.
- Tier-3 arms have one seed each. Their intervals come from templates alone and are narrower than a
  multi-seed interval would be.
- Everything outside P1 to P4 and S1 to S8 is exploratory (`PREREGISTRATION.md`, last section).
