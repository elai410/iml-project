# E7: Preregistered replication of the exploratory result (sopc_i2_j0, new seeds, new data seed)

| | |
| --- | --- |
| Kind | Confirmatory replication. Design, predictions H1 to H3 and decision rules were fixed in `PREREGISTRATION.md` (commit `110e158`) before any run. Predictions H4 to H6 were added in `AMENDMENT_deeper.md` (commit `2e442cb`) before any E7 model was evaluated beyond depth 32. |
| Who and where | Eddy's Mac, 20 to 21 December 2026, from a clone of `110e158`; how AI was used is in `docs/AI_USE.md`. Training: all five runs at once from 23:56 ET, 19.8 to 21.2 minutes each (`grid_status.json`). Deeper-expressions evaluation: from 00:19 ET, after the preregistered evaluation. |
| Code | `lp/` and `scripts/` at `110e158`, whose training path is byte-identical to E5's; `scripts/eval_deep.py` and `scripts/verdicts_deeper.py` at `2e442cb`. `run_settings.csv` rebuilds each run's command. |
| Configuration | E5's `sopc_i2_j0`: structure-only pointer, circuit executor, nesting level counted from brackets, table started at -2, no step jitter; E1's training protocol (curriculum with patience 3,000, scale 0.25, at most 20,000 updates, budgets T and 2T) with a 150-minute cap. Seeds 3 to 7, none used before. |
| Data | Every evaluation split (validation, test, dev, far) drawn from data seed 20261221 instead of E5's 1234; the deeper-expression splits `deep_d16` to `deep_d256` from 20261221 + 7919 under their own names. None had been built or read before. |
| Status | Complete. H1 to H6 each supported, 5 of 5. Left out of this folder: training and evaluation logs (`*.log`, which can hold machine paths) and the runner's own archive of the results. `grid.json` is the grid as run, `grid_status.json` the runner's record. |

## What was tested

| ID | Prediction | Supported if (all five runs) |
| --- | --- | --- |
| H1 | Threshold programs under the shallow prior are exact far out | at least 99% on Test E and at depth 32 |
| H2 | The discrete reading is what makes them exact | Test E, `shallow_thr` minus `shallow_soft`, at least 50 points |
| H3 | The learned program is the parse rule | thresholded table equals the parse rule (210 of 210 entries); operator tables equal arithmetic mod 7 (147 of 147 cells) |
| H4 | With hardened tables the model is exact at every tested depth | 100% at depths 64, 128 and 256, and probability of the correct answer at least 0.99 for every expression |
| H5 | With the tables as trained, error compounds with depth | mean probability of the correct answer falls from depth 16 to 64 to 256 and is below 0.5 at 256 |
| H6 | The answer hides that error | accuracy at depth 64 at least 99% while the mean probability there is below 0.9 |

The full wording is in `PREREGISTRATION.md` and `AMENDMENT_deeper.md`.

## Results

`analysis/verdicts.md` (H1 to H3) and `analysis/verdicts_deeper.md` (H4 to H6), written by
`scripts/verdicts_replication.py` and `scripts/verdicts_deeper.py`; the tables with every run's
values are in `docs/FINDINGS.md`, section 4. `analysis/` also holds the output of
`scripts/after_explore.py` for these runs (`arms.csv`, `by_depth.csv`, `runs.csv`, `numbers.json`,
`analysis.md`).

## Deviation, reported as the preregistration requires

The deeper-expressions evaluation ran all five runs at once. The system stopped the evaluations of
`sopc_i2_j0_s4` and `sopc_i2_j0_s6` for lack of memory (exit code -9) before they wrote any result, so
the first verdicts counted them as failures (3 of 5 for each of H4 to H6). The preregistration allows
a run stopped for a technical reason to be restarted once with the same seed and settings. Both were
restarted once, one at a time, with the amendment's command, from 00:32 ET on 21 December; both
finished and the verdicts were computed again over all five runs. The first attempt's verdicts are
kept in `analysis/verdicts_deeper_first_attempt.json` and `.md`. No other run was restarted or dropped.

## Reproduce

```
python scripts/make_explore_grid.py --minutes 150 --plan sopc_i2:3-7 --data_seed 20261221 --out configs/replication.json
python scripts/run_grid.py --grid configs/replication.json --out runs/replication --jobs 5
python scripts/after_explore.py --runs runs/replication --out results/replication
python scripts/verdicts_replication.py --runs runs/replication --analysis results/replication --out results/replication
python scripts/eval_deep.py --run runs/replication/<run> --variant shallow_thr=-:shallow:thresh \
    --depths 16,32,64,128,256 --templates 10,10,10,5,5 --batch_size 4 --tables soft,hard
python scripts/verdicts_deeper.py --runs runs/replication --out results/replication
```

Run the evaluations of the deeper expressions one or two at a time: five at once ran the Mac's
virtual machine out of memory.
