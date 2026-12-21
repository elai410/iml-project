# Shared results

Results from both researchers, with enough description to read them correctly. `docs/EXPERIMENTS.md`
lists every set and how they differ; `RESULTS_INDEX.csv` has one row per run and evaluation variant.

## Layout

```
shared/
  RESULTS_INDEX.csv            generated: every run and variant, accuracy per split
  eddy/
    E1_preregistered_grid/      one folder per result set
      set.json                  machine-readable summary (id, kind, status, code, splits read)
      EXPERIMENT.md             what was run, why, how, and how to read it
      run_settings.csv          generated: every run's status, size, budget and command
      MANIFEST.sha256           generated: checksums (sha256sum -c MANIFEST.sha256)
      runs/<run>/               one folder per run
      analysis/                 analysis outputs, when the set has them
      figures/                  figures, when the set has them
    E2_cloud_pilots/ ... E6_training_depth_grid/
  helen/                        Helen's space; README.md and a template
```

`python scripts/index_results.py` regenerates `run_settings.csv`, `MANIFEST.sha256` and
`RESULTS_INDEX.csv` for every folder named `<ID>_<name>` that has a `runs/` folder;
`python scripts/index_results.py --check` reports anything out of date.

## Adding a result set

The way Eddy's sets are laid out, offered as a starting point:

1. Make `shared/<person>/<ID>_<name>/`, with an ID that no other set uses.
2. Put one folder per run in `runs/`. Keep the per-item results, so that every number can be
   recomputed without training.
3. Write `set.json` and `EXPERIMENT.md` (template: `shared/helen/_template/`). The most useful thing
   in `EXPERIMENT.md` is exactly what was run and how it differs from the sets it will be compared
   with.
4. Run `python scripts/index_results.py` and `python scripts/findings.py`, and add an entry to
   `docs/JOURNAL.md`.

## Files in a run folder

Runs trained by `lp/train.py` (Eddy's sets):

| File | What it holds |
| --- | --- |
| `config.json` | every option of the run (the argparse namespace of `lp/train.py`), with relative paths |
| `summary.json` | `steps`, `train_seconds`, `n_params`, `selected_val_score`, `curriculum` (when each depth started), and `splits`: for each `<split>@<m>T`, answer accuracy `acc`, per-operator accuracy `node_acc`, and accuracy `by_depth` |
| `per_item.csv.gz` | one row per expression and budget: `split, mult, idx, group, depth, n_ops, answer, pred` (`mult` is the budget multiple of T; `group` the template; `idx` the position in the split) |
| `per_node.csv.gz` | one row per operator: `split, mult, idx, height, level, correct` |
| `log.csv` | the training curve every 1,000 steps (500 in early pilots): seconds, step, losses, training accuracy by depth, validation accuracy by depth |
| `model.pt` | the trained weights (a PyTorch state dict); `scripts/evaluate.py` loads it with `config.json` |
| `diagnostics.json` | routing diagnostics (E1): anchor sensitivity, value dependence, transplant accuracy |
| `diag_sweep.csv`, `diag_repair.csv` | E1 exploratory diagnostics: accuracy against executor steps; the run's executor given the true parse |
| `summary_<variant>.json`, `per_item_<variant>.csv.gz` | the same run under a test-time variant (E5, E6) |
| `post_done.json` | the variants evaluated after training, and when the run finished (UTC) |
| `far_<variant>.json`, `per_item_far_<variant>.csv.gz` | answers at depths 16, 24 and 32 (`scripts/eval_far.py`) |
| `rule_check_<shape>.json` | the thresholded program read as a rule and compared with the parse rule; the operator tables compared with arithmetic (`scripts/read_rule.py`) |
| `unseen_relations.json` | relations the correct program meets out of range but never in training, and the run's match probabilities for them (`scripts/unseen_relations.py`) |

Runs scored from another model's predictions by `scripts/score_predictions.py` have `config.json`
with `external: true`, `name`, `n_params`, `train_examples` and `notes`, plus `summary.json`,
`per_item.csv.gz`, `per_node.csv.gz` (when per-operator predictions were given) and `log.csv`.
`scripts/analyze.py` reads both kinds side by side.

## RESULTS_INDEX.csv

One row per run and variant: `person, set, kind, run, design, arm, seed, variant, budget, val_d5`,
then answer accuracy on every test split, the dev splits and (where evaluated) the far splits, at the
budget chosen on validation depth 5. These are single-run values for finding things quickly; means,
intervals and contrasts come from each set's analysis.
