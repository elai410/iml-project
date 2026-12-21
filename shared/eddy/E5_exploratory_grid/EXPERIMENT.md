# E5: Exploratory overnight grid (structure-only programs, circuit executor)

| | |
| --- | --- |
| Kind | Exploratory (decision D-31): designed after the preregistered analysis, from the pilots in E2 and E3. Two or three seeds per configuration. |
| Who and where | Eddy's Mac, from the evening of Sunday 20 December 2026, four runs at a time. |
| Code | `lp/` as in commit `4db23e3` or later; the training path is unchanged through `e9a4667`. The arm definitions are in `scripts/make_explore_grid.py`; `run_settings.csv` rebuilds each run's command. |
| Splits read | Validation, every test split and the dev splits, under each run's test-time variants. These configurations had not been evaluated on the test splits before this grid (decision D-29). |
| Budget | E1's protocol (curriculum with patience 3,000, scale 0.25, validation every 1,000 steps, at most 20,000 updates, budgets T and 2T), a 150-minute cap, and no step jitter except the `j3` runs (jitter 3, as in E1). |
| Status | Complete: all 21 runs finished by about 20:40 ET on 20 December. Per-operator files of the test-time variants (`per_node_<variant>.csv.gz`) and the runner's own archive were left out to keep the folder small; every per-item file is here. `grid.json` is the grid as run, `grid_status.json` the runner's record. |

## The configurations

Every configuration uses the structure-only pointer (`--arm sop`, nearest-match pointers,
depth-relative table, `docs/CONTEXT.md`) unless the table says otherwise. `i2` means the table
starts at -2, so a relation never met in training stays a non-match.

| Design | What it is | Seeds | Test-time variants |
| --- | --- | --- | --- |
| `sopc_i2_j0` | circuit executor, nesting level from brackets, table starts at -2 | 3 | thr, shallow_soft, shallow_thr, mask_thr |
| `sopc_j0` | the same with the table starting at 0 | 3 | thr, shallow_soft, shallow_thr, mask_thr |
| `sopc_i2_j3` | `sopc_i2` with step jitter 3, as in E1 | 2 | thr, shallow_soft, shallow_thr, mask_thr |
| `sopc_shallow_i2_j0` | `sopc_i2` with the shallow shape prior built into training | 2 | thr, arg |
| `sopc_deeper_j0` | `sopc` with the nesting mask built into training | 2 | thr, arg |
| `sopc_learned_i2_j0` | `sopc_i2` with the learned nesting counter | 2 | thr, shallow_soft, shallow_thr, mask_thr; root_thr added 21 December |
| `sopc_noaux_i2_j0` | `sopc_i2` without the subexpression loss | 2 | thr, shallow_soft, shallow_thr, mask_thr |
| `visc_j0` | the content compiler (VIS, depth-relative bias) with the circuit executor | 2 | none |
| `sop_mlp_i2_j0` | `sopc_i2` with the MLP executor instead of the circuit | 2 | shallow_soft, mask_soft, shallow_arg |
| `oraclec_j0` | the circuit executor given the true parse | 1 | `hardtables`, added afterwards (`scripts/harden_tables.py`) |

A variant changes the trained model at test time only, with no retraining (`scripts/evaluate.py`):

| Variant | Program |
| --- | --- |
| base | as trained: soft programs |
| `thr` | discrete: each row takes the nearest key with match probability at least 1/2 |
| `arg` | discrete: each row keeps its largest weight |
| `shallow_soft`, `shallow_thr` | the shallow shape prior applied to the learned table, then soft or threshold programs |
| `mask_thr`, `mask_soft` | the nesting mask applied, then threshold or soft programs |
| `shallow_arg` | the shallow prior, then argmax programs |
| `root_thr` | the root-oriented prior (it takes the counter's sign from the CLS row, so it fits a counter of either sign), then threshold programs |

## Files beyond a standard run folder

| File | What it holds |
| --- | --- |
| `runs/<run>/summary_<variant>.json`, `per_item_<variant>.csv.gz` | the run under that variant, every split, T and 2T |
| `runs/<run>/post_done.json` | the variants evaluated and when the run finished (time in UTC, the Mac's clock) |
| `analysis/` | `scripts/analyze_explore.py` on all 21 runs: budget chosen per run and variant on validation depth 5, two-level bootstrap intervals |
| `runs/oraclec_j0_s0/summary_hardtables.json`, `per_item_hardtables.csv.gz`, `far_hardtables.json` | ORACLE's operator tables hardened at test time (each cell one-hot on its own largest entry), no retraining; `tables_before` records how sharp the tables were |
| `runs/<run>/far_<variant>.json` | answers at depths 16, 24 and 32 for the discrete variants (`scripts/eval_far.py`) |
| `runs/<run>/rule_check[_shallow].json` | the program read as a rule, without and with the shallow prior (`scripts/read_rule.py`, rerun with the head-order check on 20 December) |
| `runs/sopc_learned_i2_j0_s*/summary_root_thr.json`, `per_item_root_thr.csv.gz`, `far_root_thr.json`, `rule_check_root.json` | the learned-counter runs read under the root-oriented prior with threshold programs (21 December, morning; planned the evening before, after pilot P-4 in `docs/CLAIMS.md`, and before these runs were read this way); `analysis/` was rebuilt to include them: every mean and every seed's value is unchanged, but the seeded bootstrap shares its draws across rows, so other rows' intervals moved by less than 1 point |
| `runs/sopc*/unseen_relations.json` | for each structure-only run with the given counter, the relations the correct program meets only out of range, and whether the run's table wrongly matches them (`scripts/unseen_relations.py`, 21 December) |

## Reproduce

```
python scripts/make_explore_grid.py --minutes 150 --plan sopc_i2:0-2,sopc:0-2,sopc_i2:0-1:3,sopc_shallow_i2:0-1,sopc_deeper:0-1,sopc_learned_i2:0-1,sopc_noaux_i2:0-1,visc:0-1,sop_mlp_i2:0-1,oraclec:0 --out configs/explore_overnight.json
python scripts/run_grid.py --grid configs/explore_overnight.json --out runs/explore_night --jobs 4
python scripts/analyze_explore.py --runs runs/explore_night --out results/explore_night
```

The `--plan` above lists the configurations in this folder; `run_settings.csv` holds each run's
exact command and is the record to trust.

## Reading it

- Exploratory throughout. The configurations and the variants were chosen on validation and dev
  numbers (E2, E3) before this grid read the test splits.
- The variants that add a prior or a mask at test time are a design choice made after training. A
  write-up should say so where it reports them.
- Results and their sources: `docs/FINDINGS.md` (generated).
