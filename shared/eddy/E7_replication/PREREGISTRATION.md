# E7: preregistered replication of the exploratory result

Written on the night of 20 to 21 December 2026 and committed around midnight ET, before any E7 run
started. The
commit that adds this file, and its push time on GitHub, fix what follows. Nothing in it changes
after the first run starts; any deviation is reported next to the results.

## The claim under test

In the exploratory grid E5, structure-only programs with the circuit executor (design
`sopc_i2_j0`: nesting level counted from brackets, program table started at -2, no step jitter),
read at test time with the shallow prior and threshold programs (`shallow_thr`), answered every
expression of every test split, depths 12 and 16 included, and every expression at depths 16, 24
and 32, in all three seeds. The same models read with soft programs did far worse, and their
thresholded program equalled the parse rule. That design was found after the preregistered
analysis of E1, among many exploratory variants, using dev splits, and the test splits had already
been read. E7 asks whether the result holds on new training seeds and on evaluation data that no
design choice has seen.

## Design (frozen)

- **Configuration.** `sopc_i2` in `scripts/make_explore_grid.py` at this commit, unchanged:
  `--arm sop --sop_attn geometric --struct rel --executor circuit --coord given --sop_init -2`, with
  the protocol of E5: at most 20,000 steps, depth curriculum (patience 3,000), width 64, 4 heads,
  validation every 1,000 steps, evaluation scale 0.25, budgets T and 2T, fresh anchors, the dev
  splits, no step jitter, a 150-minute cap. Every option is in `configs/replication.json`.
- **Training seeds.** 3, 4, 5, 6 and 7. E5 used 0, 1 and 2.
- **Data seed.** 20261221 for every evaluation set. E1 and E5 used 1234. This gives a new
  validation set, new test splits, new dev splits and new far splits (data seed + 7919), and a new
  set of templates held out of training. No E7 evaluation set has been built or read before.
- **Readings at test time**, as in E5: the trained model as it is (`base`), `thr`, `shallow_soft`,
  `shallow_thr` and `mask_thr`. Far depths 16, 24 and 32 under `thr`, `shallow_thr` and `mask_thr`.
- **Budget.** Chosen per run and reading on validation depth 5, ties to T
  (`scripts/analyze_explore.py`). Far depths at 2T (`scripts/eval_far.py`).
- **Code.** The training and evaluation code is byte-identical to the code that ran E5 on Eddy's Mac
  (SHA-256 checked for `lp/*.py`, `scripts/train_then_eval.py`, `run_grid.py`, `evaluate.py`,
  `eval_far.py`, `after_explore.py`, `make_explore_grid.py` before the option `--data_seed` was
  added to it). The analysis uses `scripts/analyze_explore.py` and `scripts/read_rule.py` at this
  commit, the versions behind E5's reported numbers.
- **Where.** Eddy's Mac, all five runs at once on its four cores (E5 ran four at a time). Each run
  is single-threaded and none comes near the 150-minute cap, so this changes only the wall-clock
  time. The steps of `scripts/after_explore.py` run with the same options, one process per run at
  the same time.

```
python scripts/make_explore_grid.py --minutes 150 --plan sopc_i2:3-7 --data_seed 20261221 --out configs/replication.json
python scripts/run_grid.py --grid configs/replication.json --out runs/replication --jobs 5
python scripts/after_explore.py --runs runs/replication --out results/replication   # its steps, run in parallel
python scripts/verdicts_replication.py --runs runs/replication --analysis results/replication --out results/replication
```

## Predictions and decision rules

| ID | Prediction | Supported if |
| --- | --- | --- |
| H1 | Exact extrapolation | under `shallow_thr`, every run answers at least 99.0% of Test E (depths 12 and 16) at its chosen budget and at least 99.0% at depth 32 |
| H2 | The discrete reading is what makes it exact | in every run, Test E accuracy under `shallow_thr` minus Test E accuracy under `shallow_soft` (same prior, soft programs) is at least 50 points |
| H3 | The learned program is the parse rule | in every run, the thresholded table under the shallow prior equals the parse rule of fully parenthesized infix in all 210 entries (either head order), and the operator tables equal arithmetic modulo 7 in all 147 cells (`scripts/read_rule.py --shape shallow`) |

Each hypothesis is supported only if all five runs meet it. The verdicts are computed by
`scripts/verdicts_replication.py`, committed with this file and tested beforehand on E5's three runs
of the design (all three hypotheses met in 3 of 3). A missing result counts as a failure.

## Runs, exclusions and deviations

- Every run counts. No run is dropped for training badly; each run's training accuracy at depth 4
  is reported.
- A run that stops for a technical reason (a crash, the machine sleeping) before writing its results
  may be restarted once, with the same seed and settings. Any restart is reported.
- Results are reported whatever they show.

## What the outcome would and would not mean

- **All three supported:** the exploratory result holds on new seeds and unseen data, and the
  writeup may describe it as a preregistered replication.
- **Any not supported:** reported as such; the failing part stays exploratory.
- **Not tested, whatever the outcome:** the design without the bracket count or without the prior;
  other tasks or moduli; any link to Helen's experiment.

## Secondary, descriptive only

Every other split and reading (`thr`, `mask_thr`, `base`; Tests A to D, the shape splits, dev
depths 8 and 12, far depths 16 and 24), and training accuracy. No verdicts.

## Deeper expressions: an amendment will follow

Eddy asked (23:53 ET) whether the exact version's error is only hidden at depth 32. Tests at depths
beyond 32, and of the probability the model gives the correct answer, will be preregistered in
`AMENDMENT_deeper.md` in this folder before any E7 model is evaluated beyond depth 32.

## Who

Eddy asked for the replication ("start running it", 20 December, 23:48 ET). How AI was used to
prepare it is recorded in `docs/AI_USE.md`.
