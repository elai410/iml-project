# E3: Mac pilots of the exploratory round

| | |
| --- | --- |
| Kind | Exploratory pilots (decision D-28). One seed each. |
| Who and where | Eddy's Mac, Sunday 20 December 2026, afternoon. |
| Code | `lp/` as in commit `12ca101` or later; every option is in `config.json`, and `run_settings.csv` rebuilds the command. |
| Splits read | Every split plus the dev splits (`splits=all`). The round's rule was to decide on validation and dev numbers only (decision D-29). |
| Budget | 45 minutes per run, E1's protocol otherwise, no step jitter. |

## The runs

| Run | What it is |
| --- | --- |
| `sop_geo_given_j0_s1__explore_r2b` | structure-only pointer, nearest-match pointers, nesting level from brackets, MLP executor |
| `sop_geo_learned_j0_s0__explore_r2b` | the same with the learned nesting counter |
| `sop_soft_given_j0_s0__explore_r2b` | structure-only pointer with softmax pointers instead of nearest match |
| `vis_rel_given_j0_s0__explore_r2b` | the content compiler (VIS, depth-relative bias) as a reference, same protocol |

## Reading it

These runs wrote test-split numbers because they were evaluated on every split. Treat those numbers
as exploratory and as already seen; do not use them to choose between designs. The configurations
were carried forward on their validation and dev results.
