# What the results support

Each claim names its evidence: a section of `FINDINGS.md` (generated from the files) or a file. The
status says how strong the evidence is. This file holds no numbers of its own, so it cannot drift from
the data; if a table in `FINDINGS.md` changes, check the claims that point to it. Exploratory claims
were checked against every row they cover on 20 December, evening, with E5 complete. Eddy decides which
exploratory results, if any, go into the writeup (20 December, 21:31); until then they are stored, not
included.

Status labels: **confirmatory** (preregistered test), **exploratory, seeds** (several seeds, test
splits, designed after E1), **exploratory, pilot** (one seed, dev or far splits), **open**.

## Confirmatory (E1)

**C1. Depth-relative routing beats token-offset routing and absolute nesting state on Test D, but by
less than the preregistered size.** In the two-stage ANCHOR model, `anchor_rel_given` exceeds
`anchor_none` (P1) and `anchor_abs` (P2) with Holm-significant differences whose intervals exclude
zero, below the preregistered +20 points. By the preregistered rule, P1 and P2 are not supported; the
direction is the predicted one. The sensitivity analysis agrees.
Evidence: `FINDINGS.md` 2.2 and 2.4. Status: confirmatory.

**C2. A separate value-blind compiler does not beat one looped Transformer with the same bias.**
P3's interval includes zero. Evidence: 2.2. Status: confirmatory (not supported).

**C3. Hiding operand values from the compiler costs accuracy.** P4's non-inferiority test fails: the
value-visible compiler (`vis_rel_given`) is ahead of `anchor_rel_given`. Evidence: 2.2. Status:
confirmatory (not supported).

**C4. Execution is not what limits E1.** ORACLE, the executor given the true parse, answers nearly all
of Test D at depth 8 and of Test E at 2T, above the preregistered 90% bar. Evidence: 2.5. Status:
confirmatory check.

**C5. Secondary results (uncorrected).** The relative bias also helps LOOP on Test D (S6) and helps
ANCHOR on Test C (S3), but not on Test E (S4) or Test B (S7). The learned counter is worse than the
bracket count and not equivalent to it (S1). Passing the compiler's states to the executor helps VIS
(S8). Evidence: 2.3. Status: secondary, uncorrected.

**C6. Every E1 arm except ORACLE is close to chance at depths 12 and 16** (Test E). Evidence: 2.1, column E far, against chance in section 1. Status: descriptive, E1.

## Exploratory, with seeds on the test splits (E5, E6)

**X1. A program built from token types and relative nesting alone extrapolates exactly when it is read
as a discrete rule under a monotone prior.** The structure-only pointer with the circuit executor and
the bracket count, read as threshold programs under the shallow prior (applied after training or built
into training) or the nesting mask, answers every expression of every test split and both dev splits,
depths 12 and 16 included, for every seed of every such configuration in E5: `sopc_i2_j0`,
`sopc_j0`, `sopc_i2_j3` (E1's step jitter), `sopc_noaux_i2_j0`, `sopc_shallow_i2_j0`,
`sopc_deeper_j0`. Evidence: 3.1, and the per-seed values in
`shared/eddy/E5_exploratory_grid/analysis/arms.csv`. Status: exploratory, seeds.

**X2. Training on depths 1 to 2 is enough for X1.** The same configuration trained only on depths 1 to
2, or 1 to 3, under the shallow prior or the mask with threshold programs, answers every expression of
every split, for all three seeds. Evidence: 3.2. Status: exploratory, seeds.

**X3. Soft programs do not extrapolate.** Read as trained (soft programs), every E5 configuration is
near chance on Test E. Adding the shallow prior to soft programs helps some configurations but leaves
every one short of the threshold-program result. The discrete reading is necessary. Evidence: 3.1 (variants `base` and `shallow_soft`). Status: exploratory,
seeds.

**X4. Without a prior, threshold programs are unreliable.** For `sopc_i2_j0` one seed of three is exact
on Test E and the others are not, and neither seed of the jitter-3 pair is; `sopc_j0` (table starting
at 0) fails far out; `sopc_noaux_i2_j0` (no subexpression loss) is exact for both seeds. The prior or the mask is what makes the result hold
for every seed. Evidence: 3.1 (variant `thr`) and the per-seed values in `arms.csv`. Status:
exploratory, seeds.

**X5. Argmax programs are less robust far out than threshold programs.** Evidence: 3.1 (variant `arg`
of `sopc_deeper_j0` and `sopc_shallow_i2_j0`). Status: exploratory, seeds.

**X6. A learned counter trained with the subexpression loss works in one of two runs, and only under
the root-oriented prior.** In `sopc_learned_i2_j0_s0` the learned counter counts brackets with the
opposite sign. Read with threshold programs under the root-oriented prior, which takes the counter's
sign from the CLS row, it answers every expression of every test split, Test E included, and its
program differs from the parse rule in only a few entries; the shallow prior and the mask assume the
given sign and break it. `sopc_learned_i2_j0_s1` learns a program that differs from the parse rule in
many entries, even under the root-oriented prior, and stays near chance out of range. Evidence: 3.1,
3.4. Status: exploratory, two seeds; the root-prior reading was planned on the evening of 20
December, after pilot P-4 and before these runs were read with it.

## Exploratory pilots (E2: one seed, dev and far splits)

**P-1. Under the prior, the learned program is the parse rule, and the operator tables are modulo-7
arithmetic.** For every run checked whose table starts at -2 and that trained on fresh samples (E2
`sop_circ_init-2_s0`; E5 `sopc_i2_j0`, three seeds; E6 `sopc_i2_d123_j0`, three seeds, and
`sopc_i2_d12_j0_s0`), the thresholded table under the shallow prior equals the parse rule of fully
parenthesized infix in every entry, and every operator-table cell equals arithmetic. Two of these runs
use the second head for the left child, with the subtraction table transposed to match: the same
program with the heads' roles exchanged. Without the prior each run differs in a few entries. Runs
whose table starts at 0 leave many entries at exactly p = 1/2, which the check counts as differences,
although their threshold programs under the prior are exact on every split. Evidence: 3.4; 3.1 and 3.3
for accuracy. Status: exploratory (pilot and seeds).

**P-2. Why the prior is needed.** The correct program meets relations at depths 8 to 32 that it never
meets in training, many more when training stops at depth 3. Even with the table starting at -2, the
pilot's table would wrongly match one of them without a prior; with the shallow prior it matches none.
Evidence: 3.5. Status: exploratory, pilot.

**P-3. The same model extrapolates to depth 32.** Under the prior or the mask, threshold programs stay
exact or near exact at depths 16, 24 and 32 for every pilot run with the circuit executor and the
bracket count, except the run trained on 200 expressions (P-6). Evidence: 3.3 and the source file for
depths 16 and 24. Status: exploratory, pilot.

**P-4. A learned counter trained on answers only counts brackets with the opposite sign and
extrapolates when read without a prior or with the root prior; the shallow prior and the mask, which
assume the bracket count's sign, break it.** Evidence: 3.3 (`sop_circ_init-2_learned_noaux_s0`), 3.4
(orientation). Status: exploratory, pilot (one seed).

**P-5. The MLP executor needs discrete training.** Structure-only programs trained soft with the MLP
executor fail far out under every variant. The same model fine-tuned with discrete programs
(straight-through) and read under the prior comes close to exact at depth 12 and stays high at depth
32. Evidence: 3.3 (`sop_geo_given_s0`, `sop_geo_given_j0_s0`; `sop_geo_given_j0_st_ft_s0`,
`sop_geo_given_j0_st_ft5_s0`). Status: exploratory; with seeds, E5's `sop_mlp_i2`
(2 seeds, soft-trained) also fails far out under every variant (3.1).

**P-6. Too little data breaks it.** With a fixed pool of 25 templates (200 expressions) the prior does
not rescue the run; with 100 templates (800 expressions) it does. Evidence: 3.3 and 3.4
(`sop_circ_init-2_pool25_s0`, `sop_circ_init-2_pool100_s0`). Status: exploratory, pilot.

**P-7. Content routing with the circuit executor does not extrapolate.** The VIS compiler (routing
that reads content, depth-relative bias) with the circuit executor is near chance at depth 12 on the dev
split. Evidence: 3.3 (`vis_rel_given_j0_circuit_s0`). Status: exploratory; with seeds, E5's `visc` (2 seeds) is
near chance far out on the test splits (3.1).

**P-8. The executor's arithmetic must be discrete too.** ORACLE with the circuit executor, given the true
parse, picks the right value in every operator-table cell but keeps the tables soft. As trained it falls
short far out and on complete trees; with its tables hardened at test time (each cell one-hot on its own
largest entry, no retraining) it answers every expression of those splits. Evidence: 3.1 (rows
`oraclec_j0`, variants `base` and `hardtables`) and `runs/oraclec_j0_s0/summary_hardtables.json`
(`tables_before`). Status: exploratory, one seed, test-time change.

## Confirmatory replication (E7)

**R1. X1 replicates.** Five new seeds of `sopc_i2_j0` on new evaluation data, read as threshold
programs under the shallow prior, answer every expression of Test E and of the depth-32 split; read as
soft programs they do not (at least 50 points lower on Test E); and in every run the thresholded table
equals the parse rule and the operator tables equal arithmetic mod 7. Evidence: 4.1. Status:
confirmatory (`shared/eddy/E7_replication/PREREGISTRATION.md`, H1 to H3, each 5 of 5).

**R2. The soft operator tables carry error that grows with depth and that accuracy hides.** With the
tables as trained, the mean probability of the correct answer falls with depth (from about two thirds
at depth 16 to about 1/7, the probability of a uniform guess, at depth 256) while accuracy stays at 100% through
depth 64; accuracy then falls at depths 128 and 256. With every table cell made one-hot on its largest
entry, each run answers every expression up to depth 256. Evidence: 4.2. Status: confirmatory
(`AMENDMENT_deeper.md`, H4 to H6, each 5 of 5, after one preregistered restart of two runs stopped for
lack of memory).

**R3. Where this sits in the literature.** R1 and R2 agree with recent work and are not new findings:
exact depth extrapolation from given bracket depth and hard routing (Ito et al. 2026), operand location
as the bottleneck for learned models (Guilhot et al. 2026; compare C4 and C6), and error that soft,
probability-weighted steps accumulate with length even when their most likely choices are right
(Kaszás, Roy and Murray 2026). Evidence: `docs/RELATED_WORK.md`. Status: literature, DOIs checked.

## What these results do not show

- The structure-only program cannot read content by construction, and the bracket count, the shape
  prior and the mask encode knowledge of the grammar (children sit inside their operator's brackets).
  X1 to X6 show that routing restricted to relative nesting, with these priors, learns the exact parse
  rule from shallow data and executes it at any depth tested. They do not show that a general
  Transformer discovers it.
- The test-time variants are interventions after training, chosen on dev splits (E2) before E5 and E6
  read the test splits. A writeup should say so where it reports them.
- The circuit executor's structure (combine two children through a table) is itself a strong prior.
- Exploratory results are not preregistered; their intervals are not adjusted for the number of
  variants tried. E7 (R1, R2) preregistered the main configuration only; the hardened tables of R2 are
  made after training, so R2 does not show that a model learns exact tables by itself.

## Open

- **O1. The framing.** D-26 proposed a framing from E1 alone; X1 to X6 change what the paper can say.
  For Eddy and Helen.
- **O2. Helen's design.** Whether a second architecture with relative state supports the hypothesis.
  Helen's repository (github.com/SavagePancake/stt-nested-arithmetic, commit `9ab55ce`, 19 December)
  holds STT, Transformer, recurrence-only and LSTM runs on a different task (mod 5, operator precedence,
  a value at every token, length generalization); HSTT is in her code but has no results there.
- **O3. What goes into the writeup.** Eddy, 20 December 21:31: the writeup focuses on the run he named;
  exploratory results only if meaningful and only after he confirms them.
