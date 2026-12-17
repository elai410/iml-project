# Preregistration (draft, not yet frozen)

This file is frozen by a commit before the first confirmatory run (E1). Until then every
item marked PROPOSED waits for Eddy's decision. Feasibility runs made before the freeze are
never used to judge a hypothesis.

## Question

Does computing attention routing without access to operand values improve depth and length
extrapolation of a looped Transformer on nested modular arithmetic?

## Arms of the decisive comparison (PROPOSED: D-5, D-15, D-16)

VIS and ANCHOR differ only in what the compiler reads at operand positions: the true digits,
or random digits drawn fresh for every expression. The program is static (one set of maps
reused at every executor step) and reaches the executor through the maps alone.

A 2 x 2 factorial adds the November channel: {VIS, ANCHOR} x {maps only, maps plus compiler
state}. In VIS with the state channel, the compiler can compute values itself and hand them
over, so a VIS-ANCHOR gap that appears only with that channel is a takeover effect, not a
routing effect.

## Hypotheses and endpoints (PROPOSED: D-6, D-17)

| ID | Claim | Endpoint | Supported if | No effect if |
| --- | --- | --- | --- | --- |
| H1a | Value-blind routing extrapolates better in depth | per-operator accuracy (the subexpression value read at each operator token), Test D, depths 5 to 8 | ANCHOR - VIS >= THRESHOLD_A, Holm-adjusted 95% interval excludes 0 | 90% interval inside +-EQUIV_A |
| H1b | ... and in length | answer accuracy, Test B (depth 4, 11 to 15 operators) | ANCHOR - VIS >= 10 points, Holm-adjusted 95% interval excludes 0 | 90% interval inside +-5 points |
| H2 | Execution is not the bottleneck | ORACLE answer accuracy at depth 8 | >= 90% | < 90% |
| M1 | The mechanism of H1 operates | value dependence of VIS routing (mean total-variation distance between maps on the expression and on an operand-resampled copy) | rises from Test A to Test D | flat |

THRESHOLD_A and EQUIV_A are set after the feasibility pilot from its seed-to-seed spread, and
before E1. Answer accuracy on Test D (the November primary endpoint) is reported as secondary.

## Analysis

- Unit: seeds within arms; templates within seeds. Intervals from a two-level bootstrap that
  resamples seeds, then templates within each seed (10,000 draws).
- Checkpoint: best validation accuracy at depth 5 (no test depth used for any choice).
- Step count: T = depth + 2 from the input; 2T and 4T reported; one stopping rule that does
  not use the true depth (run until the executor state stops changing, capped at the number
  of tokens) reported for static programs.
- Every result is shown beside chance (1/7), the majority class, and the top-4 heuristic.
- Every seed is reported. Nothing is dropped after the fact; a run that fails the
  acceptance rule (training accuracy at depth 4 below 90%) is reported as failed.

## Not corrected for

Secondary endpoints, diagnostics and shape splits are exploratory and labeled so.
