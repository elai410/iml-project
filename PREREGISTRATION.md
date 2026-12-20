# Preregistration: overnight grid of 20 December 2026

Frozen by the commit that adds this file, before the first confirmatory run. The pilots run
before it (F1, F2, G1, G2, H1, H2; 8 minutes or less each) never trained a learned-routing arm
past depth 3 and were evaluated beyond validation only for ORACLE (F1) and ANCHOR without
structure (F2, untrained). They are not used to judge any hypothesis below.

## Question

A two-stage model compiles a program (attention maps over the input) without seeing operand
values, and an attention-free executor moves values along those maps. Does routing that
depends only on the difference in nesting level between tokens (depth-relative attention)
let the program extrapolate from training depths 1 to 4 to depths 5 to 16, where routing
on token offsets, or on an absolute nesting state, does not?

## Task and data

Fully parenthesized arithmetic modulo 7 over +, -, x. Training: depths 1 to 4, at most 10
operators, operands uniform, templates of the validation and in-range test sets held out.
Test operands are drawn so that every operand changes the answer. Splits (`lp/data.py`,
`default_splits(0.25)`, data seed 1234): val (depths 1 to 5), A in range (1 to 4), B longer
(depth 4, 11 to 15 operators), C deeper (5 to 8, at most 10 operators), D deeper and longer
(5 to 8, at most 24 operators), D uniform operands, E far (12 and 16), and left chains,
right chains and complete trees.

## Arms (configs/overnight.json)

All arms: width 64, 4 heads, AdamW 1e-3, 20,000 steps or 90 minutes of training on one CPU
core (whichever comes first), depth curriculum (next depth at 95% training accuracy or after
3,000 steps at a stage), subexpression loss. Two-stage arms use a static program (one set of
maps, reused at every executor step) that reaches the executor through the maps alone,
unless named `_codes`. LOOP runs 2T steps per update, so within 90 minutes it makes fewer
updates than the two-stage arms; the comparison is matched in wall-clock time, not updates.

| Arm | Compiler reads | Routing structure | Seeds (tier) |
| --- | --- | --- | --- |
| oracle | none (true child pointers) | none | 0 (1), 1 (3) |
| anchor_none | random digits | token offsets only | 0, 1 (1); 2 (2) |
| anchor_abs | random digits | absolute nesting level added to the input | 0, 1 (1); 2 (2) |
| anchor_rel_given | random digits | depth-relative bias, bracket count | 0, 1 (1); 2 (2) |
| anchor_rel_learned | random digits | depth-relative bias, learned counter | 0, 1 (1); 2 (2) |
| vis_rel_given | true digits | depth-relative bias, bracket count | 0, 1 (1); 2 (2) |
| loop_rel_given | (one looped Transformer, 2T steps) | depth-relative bias, bracket count | 0, 1 (1) |
| loop_none | (one looped Transformer, 2T steps) | token offsets only | 0 (1), 1 (3) |
| tier 3 | vis_none, vis_rel_given_codes, blind_rel_given, anchor_rel_learned_randpos, vis_rel_learned, std (seed 0 each) | | |

The runner starts runs in tier order, four at a time, on the Mac. The confirmatory analysis
uses every run finished at 12:00 ET on Sunday 20 December 2026 (at least seeds 0 and 1 of
each confirmatory arm); runs that finish later are reported as additional.

Change before launch: a first version of this file (commit 899ff00) set 16,000 steps or 80
minutes and three seeds for every arm. A 300-step timing run on the Mac (2.8 updates per
second, slower than the cloud machine) showed that grid would not finish overnight, so the
budget and seed tiers above replaced it before any confirmatory run started.

## Choices made without test data

- Checkpoint: best validation accuracy at depth 5, ties broken at depth 4.
- Executor steps: each run is evaluated at T and 2T (T = depth + 2); the budget is chosen per
  run by validation accuracy at depth 5, ties to T.

## Primary endpoint

Answer accuracy on Test D (depths 5 to 8, up to 24 operators). Chance is 1/7.

## Confirmatory contrasts (configs/contrasts.json), Holm-adjusted together

| ID | Contrast | Supported if |
| --- | --- | --- |
| P1 | anchor_rel_given minus anchor_none | difference at least 0.20 and Holm p below 0.05 |
| P2 | anchor_rel_given minus anchor_abs | difference at least 0.20 and Holm p below 0.05 |
| P3 | anchor_rel_given minus loop_rel_given | difference above 0 and Holm p below 0.05 |
| P4 | anchor_rel_given minus vis_rel_given | lower end of the 95% interval above -0.05 (non-inferiority) |

Secondary contrasts S1 to S8 (same file) are reported without correction. S1 is an
equivalence test: learned and given counters within 0.10 when the 90% interval lies inside
(-0.10, 0.10).

## Statistics

Two-level bootstrap with 2,000 draws: test templates resampled once per draw and shared by
both arms (paired over items), then each arm's seeds resampled. Two-sided bootstrap
p-values. `scripts/analyze.py` computes every number from the stored per-item results.

## How a null on P1 is read

A run whose training accuracy at depth 4 (last 512 examples) ends below 90% is reported as
not trained. If anchor_rel_given and anchor_none both train and neither extrapolates, that is
evidence against the hypothesis in this model. If either fails to train, P1 is reported as
inconclusive, with the reason. The primary analysis keeps every finished run; a sensitivity
analysis drops the runs that did not train.

## Checks reported beside the contrasts

ORACLE accuracy at depth 8 at 2T (execution is not the bottleneck if at least 0.90). Value
dependence of VIS routing (mean total-variation distance between maps on an expression and
on an operand-resampled copy) on Tests A, B and D. Chance (1/7), majority class, top-4.

## Exploratory

Everything else: per-depth curves, per-operator accuracy by subexpression height, shape
splits, priority-B arms, diagnostics.
