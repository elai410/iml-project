# E2: Cloud pilots of the exploratory round

| | |
| --- | --- |
| Kind | Exploratory pilots, run after the preregistered analysis (decision D-28). One seed each. |
| Who and where | The cloud workspace (2 CPU cores), Sunday 20 December 2026, about 15:00 to 18:30 ET. |
| Code | The working tree between commits `12ca101` and `e9a4667`. Every option of every run is in its `config.json`, and `run_settings.csv` rebuilds the command. |
| Splits read | Validation (depths 1 to 5) and the dev splits (depth 8 and depth 12, 400 expressions each, their own seed). No test split was evaluated (`--splits val --dev`). |
| Budget | 5 to 40 minutes per run (most 12 to 14), far below E1's 90; most runs still reached 20,000 updates. |

## Why these runs exist

E1 left the learned routing arms near chance at depths 12 and 16. The exploratory round tried other
designs quickly and kept what worked on validation and the dev splits. These pilots led to the
configuration that E5 and E6 test with seeds and test splits (decision D-30): a structure-only
program, the circuit executor, a table that starts at "no match", and a prior on the
depth-difference axis, read as a discrete (threshold) program. The terms are defined in
`docs/CONTEXT.md`.

## The runs, by what they changed

Every run uses the structure-only pointer arm (`--arm sop`, nearest-match pointers, the
depth-relative table, nesting level from brackets) unless the table says otherwise.

| Run | What it tried |
| --- | --- |
| `sop_geo_given_s0` | first pilot: MLP executor, no curriculum, step jitter 3, evaluation scale 1.0 |
| `sop_geo_given_j0_s0` | the E1 protocol (curriculum, scale 0.25) without step jitter |
| `sop_geo_given_j0_noaux_s0` | no subexpression loss (stopped) |
| `sop_geo_given_j0_st_s0`, `..._st_ops_s0` | discrete programs trained straight-through from the start; `ops`: only operators and CLS receive values (stopped) |
| `sop_geo_given_j0_st_ft_s0`, `..._st_ft5_s0` | `sop_geo_given_j0_s0` fine-tuned with discrete programs for 25 and 5 minutes (`--init_from`) |
| `sop_geo_given_j0_init-1_after8k_s0`, `..._init-1_after8k_argmax_s0`, `..._init-2_after8k_argmax_s0` | table started at -1 or -2, soft programs until step 8,000, then discrete (threshold or argmax) (stopped) |
| `loop_sgeo_given_s0` | a looped Transformer whose attention is the structural bias alone, nearest-match family (stopped) |
| `sop_geo_given_j0_circuit_s0` | the circuit executor in place of the MLP executor |
| `vis_rel_given_j0_circuit_s0` | the content compiler (VIS) with the circuit executor: routing that reads content, same executor |
| `sop_circ_init-2_s0` | circuit executor, table started at -2 (unseen relations stay non-matches) |
| `sop_circ_deeper_s0`, `sop_circ_init-2_deeper_s0` | nesting mask built into training: operators never match a shallower key |
| `sop_circ_init-2_deeper_st_s0` | mask, then discrete (argmax) programs after step 8,000 |
| `sop_circ_shallow_s0`, `sop_circ_init-2_shallow_s0` | shape prior built into training: a shallower key is never more compatible |
| `sop_circ_init-2_learned_s0`, `..._learned_noaux_s0` | learned nesting counter, with and without the subexpression loss |
| `sop_circ_init-2_d12_s0`, `..._d123_s0` | trained on depths 1 to 2 or 1 to 3 only |
| `sop_circ_init-2_pool25_s0`, `..._pool100_s0`, `..._pool10_s0` | trained on a fixed pool of 25, 100 or 10 templates with 8 operand sets each (200, 800, 80 expressions) instead of fresh samples (`pool10` stopped) |

"Stopped" runs were ended before they finished (abandoned when their training curves stalled, or cut
off when the cloud workspace restarted). They have only `config.json` and no result.

## Files beyond a standard run folder

| File | What it holds |
| --- | --- |
| `dev_checks.csv` | every finished run under every test-time variant (as trained, threshold, argmax, shallow prior, root prior, nesting mask) on validation depth 5 and the dev splits, and, for the model as trained and every discrete variant, also on depths 16, 24 and 32 (`scripts/dev_checks.py`, budget 2T only). One row per run, variant and set. |
| `runs/<run>/rule_check_<shape>.json` | the run's thresholded table read as a rule and compared with the parse rule, entry by entry, and its operator tables compared with arithmetic mod 7 (`scripts/read_rule.py`) |
| `runs/<run>/unseen_relations.json` | which relations the correct program meets at depths 8, 12 and 32 that it never meets in training, and the run's match probabilities for them (`scripts/unseen_relations.py`) |
| `runs/<run>/far_<variant>.json`, `per_item_far_<variant>.csv.gz` | answers at depths 16, 24 and 32 (`scripts/eval_far.py`) |

## Reading it

- One seed per configuration and short budgets: these runs choose directions; they do not
  establish effects. E5 and E6 repeat the chosen configurations with seeds on the test splits.
- Validation and dev numbers only. Nothing here can be quoted as test accuracy.
- `dev_checks.csv` recomputes, from the saved models, the numbers the round looked at while it ran.
  Where it and an earlier note disagree, `dev_checks.csv` holds.
