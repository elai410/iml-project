# E7 amendment: deeper expressions, and error the answer hides

Committed on 21 December 2026, shortly after midnight ET, while E7's runs were training and before
any E7 model was evaluated beyond depth 32. It adds tests to `PREREGISTRATION.md` and changes nothing
in it.

## Why

Eddy asked (20 December, 23:53 ET): "Try it with deeper and deeper expressions. maybe the error is
just being hidden". The threshold reading makes the program discrete, but the operator tables stay
soft: every table cell is a softmax over the 7 values. The answer is the most likely value at CLS, so
error can grow with depth and stay out of sight until a wrong value overtakes the right one. Two
things separate hidden error from none: the probability the model gives the correct answer, not only
whether the answer is right, and the same model with its tables hardened.

## Pilot, seen before writing the predictions

`scripts/eval_deep.py` on a copy of E5's `sopc_i2_j0_s0` (E5's data seed, 4 to 8 expressions per
depth; exploratory): with the tables as trained, the mean probability of the correct answer was
0.70, 0.63, 0.35, 0.27 and 0.10 at depths 16, 32, 64, 128 and 256, and accuracy was 100% through
depth 128 and 0% at depth 256. With the tables hardened, accuracy was 100% and the probability 1.0
at every depth. The predictions below were written after this pilot; E7 tests them on five new
seeds and new data.

## Design

- **Runs.** The five E7 runs, after their preregistered evaluation.
- **Script.** `scripts/eval_deep.py` at the commit that adds this file.
- **Splits.** `deep_d16`, `deep_d32`, `deep_d64`, `deep_d128`, `deep_d256`: 10, 10, 10, 5 and 5
  templates with 4 operand sets each (40, 40, 40, 20, 20 expressions), no-absorption operands, at most
  4 x depth operators, drawn from each run's dev seed (20261221 + 7919) and their own names, so they
  share no draw with any test, dev or far split. None has been built or read before.
- **Readings.** `shallow_thr` (shallow prior, threshold programs) with the operator tables as trained
  ("soft") and with every table cell replaced by a one-hot distribution on its own largest entry
  ("hard"). Budget 2T.
- **Measures.** Accuracy; the probability of the correct answer at CLS (mean, median, smallest).

```
python scripts/eval_deep.py --run runs/replication/<run> --variant shallow_thr=-:shallow:thresh \
    --depths 16,32,64,128,256 --templates 10,10,10,5,5 --batch_size 4 --tables soft,hard
python scripts/verdicts_deeper.py --runs runs/replication --out results/replication
```

## Predictions and decision rules

| ID | Prediction | Supported if |
| --- | --- | --- |
| H4 | With hardened tables the model is exact at every tested depth | every run answers 100% at depths 64, 128 and 256, and gives the correct answer probability at least 0.99 for every expression at every depth |
| H5 | With the tables as trained, error compounds with depth | in every run the mean probability of the correct answer falls from depth 16 to depth 64 to depth 256, and is below 0.5 at depth 256 |
| H6 | The answer hides that error | in every run, with the tables as trained, accuracy at depth 64 is at least 99% while the mean probability of the correct answer there is below 0.9 |

Each is supported only if all five runs meet it; a missing value counts as a failure. The verdicts
are computed by `scripts/verdicts_deeper.py`, committed with this file and tested on the pilot's
output. Accuracy at depths 128 and 256 with the tables as trained is reported without a prediction.

## What it would mean

H4 to H6 together would say that the exploratory result was exact only in its program: the soft
arithmetic tables carry error that grows with depth and that accuracy alone hides until it surfaces,
and making the tables discrete as well removes it. It would not show that a model can learn hard
tables by itself; here they are hardened after training.
