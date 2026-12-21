# E4: Reference runs of preregistered arms without step jitter

| | |
| --- | --- |
| Kind | Exploratory reference runs. One or two seeds. |
| Who and where | Eddy's Mac, Sunday 20 December 2026, afternoon. |
| Code | `lp/` as in commit `12ca101` or later; every option is in `config.json`, and `run_settings.csv` rebuilds the command. |
| Splits read | Every split plus the dev splits. |
| Budget | 90 minutes or 20,000 updates, as E1. |

## Why these runs exist

The exploratory sets E2, E3, E5 and E6 train without step jitter (`--jitter 0`) except where a run's
config says otherwise (in E5 the runs named `j3`), while E1 used jitter 3. These runs repeat three E1 arms with jitter 0, so an exploratory configuration can be
compared with the E1 arms under the same training protocol, and the dev splits give the E1-style
arms numbers on the same dev expressions as the exploratory runs.

| Run | E1 arm it repeats |
| --- | --- |
| `anchor_rel_j0_s0` | `anchor_rel_given` |
| `loop_rel_j0_s0` | `loop_rel_given` |
| `oracle_j0_s0`, `oracle_j0_s1` | `oracle` |

## Reading it

Not part of the preregistration. E1's confirmatory numbers come from E1 alone.
