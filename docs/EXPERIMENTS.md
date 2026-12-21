# Experiments

Every result set in `shared/`, what it was for, and how the sets differ. Each set's own
`EXPERIMENT.md` has the details; `run_settings.csv` beside it has every run's options and command;
`shared/RESULTS_INDEX.csv` has one row per run and variant across all sets.

## Result sets

| Set | Person | Kind | What it tests | Splits read | Seeds | Folder |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | Eddy | confirmatory | the preregistered comparison of routing structures (P1 to P4, S1 to S8) | validation, all test splits | 1 to 3 per arm | `shared/eddy/E1_preregistered_grid` |
| E2 | Eddy | exploratory pilots | structure-only programs, circuit executor, priors, discrete programs, learned counter, training depth, training-set size | validation, dev | 1 | `shared/eddy/E2_cloud_pilots` |
| E3 | Eddy | exploratory pilots | first structure-only pointer runs on the Mac, with a VIS reference | validation, dev, all test splits | 1 | `shared/eddy/E3_mac_pilots` |
| E4 | Eddy | exploratory reference | E1 arms (ANCHOR, LOOP, ORACLE) retrained without step jitter | validation, dev, all test splits | 1 or 2 | `shared/eddy/E4_reference_runs_no_jitter` |
| E5 | Eddy | exploratory | the configuration chosen in E2 and its ablations, with seeds, on the test splits | validation, dev, all test splits | 1 to 3 | `shared/eddy/E5_exploratory_grid` |
| E6 | Eddy | exploratory | the same configuration trained on depths 1 to 2 and 1 to 3 | validation, dev, all test splits | 3 | `shared/eddy/E6_training_depth_grid` |
| E7 | Eddy | confirmatory replication | E5's `sopc_i2_j0` on five new seeds and new data, preregistered (H1 to H3), and deeper expressions to depth 256 with soft and hardened tables (H4 to H6) | new validation, test, dev and far splits (data seed 20261221); deep splits | 5 | `shared/eddy/E7_replication` |
| Helen's runs | Helen | her call | STT vs Transformer vs recurrence only vs LSTM on nested arithmetic mod 5 (her repository) | her test lengths 31 to 255 | 3 | github.com/SavagePancake/stt-nested-arithmetic; `shared/helen/` when she adds them |

## Order of events

1. 17 to 19 December: code, tests, pilots (not in `shared/`; the preregistration lists them).
2. 20 December, 00:10 ET: `PREREGISTRATION.md` frozen (commit `899ff00`); at 00:17 ET the budget and
   seed tiers are revised before any confirmatory run (`9edaa33`) and E1 starts on the Mac.
3. 20 December, morning: E1 finishes; the confirmatory analysis, the sensitivity analysis, the
   exploratory diagnostics and the figures are made.
4. 20 December, afternoon: the exploratory round (decision D-28). E2 in the cloud, E3 and E4 on the
   Mac. Choices on validation and dev splits (D-29). The configuration in D-30 comes out of it.
5. 20 December, evening: E5 (D-31) and E6 start on the Mac. E6 finishes; E5 runs overnight.
6. 20 December, 23:55 ET: E7's preregistration is committed (`110e158`) and its five runs start on
   the Mac; at 00:00 ET on 21 December the deeper-expressions amendment is committed (`2e442cb`).
   E7 finishes by 00:46 ET, with two deep evaluations restarted once after running out of memory.
7. 21 December, 5:30pm ET: writeup due.

## How Eddy's sets differ from each other

| Set | Training cap | Step jitter | Dev splits | Test-time variants | Executor |
| --- | --- | --- | --- | --- | --- |
| E1 | 90 min or 20,000 updates | 3 | no | none | MLP |
| E2 | 5 to 40 min (most 12 to 14) | 0 (two early runs 3) | yes | in `dev_checks.csv` | MLP or circuit, by run |
| E3 | 45 min | 0 | yes | none | MLP |
| E4 | 90 min | 0 | yes | none | MLP |
| E5 | 150 min or 20,000 updates | 0 (`j3` runs 3) | yes | per configuration | circuit (ablation `sop_mlp_i2`: MLP) |
| E6 | 150 min or 20,000 updates | 0 | yes | thr, shallow, mask | circuit |
| E7 | 150 min or 20,000 updates | 0 | yes | thr, shallow, mask; deep: shallow_thr with soft and hardened tables | circuit |

Everything else follows E1's protocol (`docs/CONTEXT.md`, section 5) unless a set's
`EXPERIMENT.md` says otherwise.

## Eddy's protocol and Helen's

The comparability rules below come from the protocol note Eddy sent before E1 ran ("Overnight
protocol for a second design"). They are what make numbers from two designs sit in one table as like
for like. A design that departs from one of them is still useful; the paper then says how it
differs. Helen's column is hers to fill in, per result set.

| Aspect | Eddy (E1) | Helen |
| --- | --- | --- |
| Training data | the generator in `lp/data.py`: depths 1 to 4, at most 10 operators, uniform operands, templates of validation and Test A held out (same distribution as `data/train.jsonl.gz` from `scripts/export_data.py`) | |
| Training budget | at most 20,000 updates of 64 expressions (1,280,000 expressions), or 90 minutes on one CPU core | |
| Model size | about 104,000 parameters for two-stage arms; others in `run_settings.csv` | |
| Architecture | two-stage (compiler and executor), LOOP, STD; routing structures none, abs, rel | |
| Parse supervision | none, except the ORACLE arm, which is given the parse | |
| Auxiliary loss | every subexpression's value (weight 1) | |
| Choices made on | validation only (checkpoint, step budget) | |
| Seeds | 2 or 3 per confirmatory arm | |
| Evaluation | every split in `lp/data.py` `default_splits(0.25)`, data seed 1234; budgets T and 2T | |
| Scoring | `scripts/analyze.py` (two-level bootstrap) | |
| Changes after seeing test numbers | made into a new, labelled design | |

What Helen's repository shows as of commit `9ab55ce` (19 December), from its README and run files: a
different task (digits 0 to 4, mod 5, `+ - *` with precedence or `+ -` only, brackets nested at random,
a label at every digit or `)` giving the innermost open bracket's value so far); generalization in
length (train length 31, test 31, 63, 127, 255; depth grows with length); causal models matched at about
120,700 parameters (STT, a Transformer without positional encoding, recurrence only, LSTM); 3,000 AdamW
steps of 64 sequences; 3 seeds; token accuracy, whole-value accuracy and accuracy by bracket depth. HSTT
(`stack`) is in her code but has no results in the repository.

Designs the protocol note suggested for Helen, from her earlier STT and HSTT work (the choice was
always hers): STT as published (an absolute recurrent state, which the hypothesis predicts will fail
past depth 4, like `anchor_abs`); a relative STT whose state enters attention only through
differences between query and key states (a second test of the hypothesis with a learned state); and
HSTT, the pointer stack with hard inference (the strongest competitor).
