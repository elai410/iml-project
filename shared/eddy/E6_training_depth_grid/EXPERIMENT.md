# E6: Training-depth grid (the main exploratory configuration trained on depths 1 to 2 and 1 to 3)

| | |
| --- | --- |
| Kind | Exploratory, designed after the preregistered analysis. Three seeds per configuration. |
| Who and where | Eddy's Mac, evening of Sunday 20 December 2026. |
| Code | `lp/` as in commit `6c337d9` or later; the training path is unchanged through `e9a4667`. `run_settings.csv` rebuilds each run's command. |
| Splits read | Validation, every test split and the dev splits, under each run's test-time variants. |
| Budget | As E5 (E1's protocol, no step jitter, 150-minute cap); these runs reached 20,000 updates in under 10 minutes each. |

## Question

How shallow can training be? `sopc_i2` (structure-only pointer, circuit executor, table starting at
-2, nesting level from brackets) trained only on depths 1 to 2 (`d12`) or 1 to 3 (`d123`), then
tested on everything, under the same test-time variants as in E5 (base, `thr`, `shallow_soft`,
`shallow_thr`, `mask_thr`).

## Reproduce

```
python scripts/make_explore_grid.py --minutes 150 --plan sopc_i2_d12:0-2,sopc_i2_d123:0-2 --out configs/explore_depths.json
python scripts/run_grid.py --grid configs/explore_depths.json --out runs/explore_night2 --jobs 4
python scripts/analyze_explore.py --runs runs/explore_night2 --out results/explore_night2
```

## Files

`analysis/` holds `scripts/analyze_explore.py` output: `analysis.md`, `arms.csv` (mean over seeds
with 95% two-level bootstrap intervals), `runs.csv`, `by_depth.csv`, `numbers.json`.
`runs/<run>/rule_check[_shallow].json` read each program as a rule (`scripts/read_rule.py`), without
and with the shallow prior.

## Reading it

- For these runs every depth above 2 (or 3) is out of range, including depths 3 and 4 inside Test A
  and the validation set's depth 5, which also chooses the step budget.
- Exploratory: the configuration and the variants were chosen on validation and dev numbers (E2)
  before these runs.
