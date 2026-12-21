# What limits depth generalization in a learned two-stage model: analysis and interpretation

Status: supplementary analysis of Eddy's experiments (E1, E5, E6, E7), prepared with AI for the supplement (see `docs/AI_USE.md`). The writeup's main text was drafted with AI at Eddy's request and is reviewed and edited by Eddy and Helen; Eddy's experiment leads it and Helen's follows. The interpretation in sections 4 to 7 is a proposal that Eddy and Helen decide whether to use. Every number below is written by `scripts/write_analysis.py` from the files named under each table; `docs/FINDINGS.md` holds the full tables.

## Abstract

Transformers trained on shallow nested arithmetic tend to fail on deeper expressions. Our proposal asked whether a two-stage model whose routing (which values are combined at each step) is computed without access to the operand values would extrapolate further than a matched model whose routing can read them. In a preregistered grid trained on depths 1 to 4 (modulo 7) it did not. Hiding the operands cost 7.7 points on the primary endpoint, routing by relative nesting helped (+12.2 and +10.3 points) but by less than the preregistered 20, and every learned arm was near chance at depths 12 and 16 (11.5 to 17.7%, chance 14.3%), while the same kind of executor given the true parse was nearly exact when run for enough steps. An exploratory diagnosis then asked what the learned models lacked. A router that reads only token types and relative nesting, given the nesting level, with a prior that settles relations absent from training, a table-based executor and routing read exactly at test time answered every expression at depths 12 and 16. Each piece mattered: without the prior, 1 of its 3 runs reached 100%, and with soft routing, a router that reads the tokens or an MLP executor, accuracy stayed between 11.8 and 25.4%. The nesting level itself can be learned: in 1 of 2 runs with a learned counter, read under a prior that takes the counter's sign from the expression, the model was again exact at depths 12 and 16. A preregistered replication on 5 new seeds confirmed this, and a preregistered test on deeper expressions located what remained. With its operator tables as trained, the model put a falling share of its probability on the correct answer (0.65 to 0.67 at depth 16, 0.25 to 0.26 at depth 64, 0.14 at depth 256) while its accuracy stayed at 100% through depth 64; with the tables made exact, it answered every expression up to depth 256. We read this as evidence that soft learned steps accumulate error with depth, and that exact extrapolation here needs the structure supplied and the steps made exact. Those are the ingredients of existing built-in solutions, so the exploratory result explains why the proposal's learned approach fell short. It does not meet the proposal's aim.

## 1. Question and hypotheses

The proposal (19 November 2026) described a gap. Learned recurrence extends nested arithmetic to less than twice the training depth, while built-in structure, a parenthesis counter with hard attention, reaches every tested depth ([Ito et al. 2026](https://doi.org/10.48550/arXiv.2608.31067)). It proposed to close part of that gap with ordinary attention and one built-in constraint: the routing cannot read the operand values it routes. The two-stage model has a compiler, which never sees the executed operands and writes a latent program (attention maps, one set per step), and an executor, which has no attention of its own and moves the operand values along those maps. Only which stage sees the operands, weight tying and the step count were built in; the routing, the operator tables and the readout were to be learned.

The preregistration (`PREREGISTRATION.md`, frozen before any confirmatory run) fixed four predictions on Test D (depths 5 to 8, up to twice the training depth). P4 is the proposal's question in non-inferiority form. P1 and P2 test the emphasis adopted on 19 December: a model extrapolates when its routing depends only on relative nesting (the difference in nesting level between tokens), and fails when it depends on absolute depth or on token distance. P3 compares the two-stage model with one looped Transformer that has the same bias.

## 2. Experiments

| Set | Kind | What it varies | Runs |
| --- | --- | --- | --- |
| E1 | confirmatory | 14 arms: routing structure, compiler input, looped and fixed-depth baselines, ORACLE | 27 |
| E5 | exploratory | the configuration found in pilots, with ablations and test-time readings | 21 |
| E6 | exploratory | the same configuration trained on depths 1 to 2 and 1 to 3 | 6 |
| E7 | confirmatory replication | E5's main configuration on new seeds and new data; deeper expressions with soft and exact tables | 5 |

Each set's `EXPERIMENT.md` under `shared/eddy/` says what was run, on which splits, and how to reproduce it. All sets use fully parenthesized infix expressions over +, - and x modulo 7, trained on depths 1 to 4 (E6: 1 to 2 and 1 to 3); Test E holds depths 12 and 16. Exploratory choices were made on dev splits before E5 and E6 read the test splits.

## 3. Results

### 3.1 The preregistered test does not support the proposal's hypothesis (E1)

Table 1. None of the four preregistered predictions holds. Differences are points of answer accuracy on Test D with 95% bootstrap intervals, Holm-adjusted together.

| ID | Question | Contrast | Difference [95% interval] | Holm p | Supported if | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | Does relative-nesting routing beat routing by token offsets alone? | anchor_rel_given minus anchor_none | +12.2 [+7.1, +18.1] | 0.004 | at least +20.0, Holm p < 0.05 | not supported (right sign, below +20.0) |
| P2 | Does relative-nesting routing beat routing by absolute nesting depth? | anchor_rel_given minus anchor_abs | +10.3 [+5.7, +15.6] | 0.004 | at least +20.0, Holm p < 0.05 | not supported (right sign, below +20.0) |
| P3 | Does the two-stage model beat one looped Transformer with the same bias? | anchor_rel_given minus loop_rel_given | -1.7 [-8.5, +4.8] | 0.565 | above 0, Holm p < 0.05 | not supported |
| P4 | Does hiding the executed operands from the router cost at most 5 points? | anchor_rel_given minus vis_rel_given | -7.7 [-12.9, -2.1] | 0.014 | lower end of the interval above -5.0 | not supported (costs accuracy) |

Source: `shared/eddy/E1_preregistered_grid/analysis/confirmatory/contrasts.csv`.

Table 2. Far out, the learned arms are near chance, and the executor given the true parse is nearly exact once it runs enough steps. Accuracy (%) on Test E (depths 12 and 16); chance 14.3%.

| Model | Runs | Test E accuracy (%) |
| --- | --- | --- |
| Learned arms (all but ORACLE) | 13 arms | 11.5 to 17.7 |
| ORACLE `oracle_s0`, budget chosen on validation (1T) | 1 run | 48.0 |
| ORACLE `oracle_s1`, budget chosen on validation (2T) | 1 run | 99.8 |
| ORACLE `oracle_s0` at 2T (exploratory step sweep) | 1 run | 100.0 |
| ORACLE `oracle_s1` at 2T (exploratory step sweep) | 1 run | 99.8 |

Source: `shared/eddy/E1_preregistered_grid/analysis/confirmatory/arms.csv`, `shared/eddy/E1_preregistered_grid/analysis/exploratory_diagnostics/step_sweep.csv`.

Execution was therefore not what limited E1: an executor given the right routing extrapolates when it runs enough steps, and the learned routing does not. This matches the reading the proposal gave in advance for a negative result: with the oracle bound, it shows that the routing mechanism, not independence from operand values, limits extrapolation.

### 3.2 What a model needs in order to extrapolate (E5, exploratory)

Table 3. Each row changes one piece of the configuration. A reading changes the trained model at test time only; tables stay as trained unless the row says otherwise. Accuracy on Test E (depths 12 and 16), mean over runs, and the number of runs that answer every Test E expression.

| Configuration and reading | Design / reading | Test E accuracy (%) | Runs exact |
| --- | --- | --- | --- |
| Structure-only router, nesting level given, circuit executor; read as trained (soft routing, soft tables) | `sopc_i2_j0` / `base` | 12.3 | 0 of 3 |
| The same, with the shallow prior; routing still soft | `sopc_i2_j0` / `shallow_soft` | 25.4 | 0 of 3 |
| The same, routing read exactly (threshold), no prior | `sopc_i2_j0` / `thr` | 52.8 | 1 of 3 |
| The same, routing read exactly under the shallow prior | `sopc_i2_j0` / `shallow_thr` | 100.0 | 3 of 3 |
| The same, routing read exactly under the nesting mask | `sopc_i2_j0` / `mask_thr` | 100.0 | 3 of 3 |
| Trained without the subexpression loss; routing read exactly, no prior | `sopc_noaux_i2_j0` / `thr` | 100.0 | 2 of 2 |
| Content router (reads the tokens, as VIS does) with the circuit executor | `visc_j0` / `base` | 11.8 | 0 of 2 |
| Structure-only router with the MLP executor; routing read exactly (argmax) under the prior | `sop_mlp_i2_j0` / `shallow_arg` | 13.0 | 0 of 2 |
| Nesting level learned instead of given (with the subexpression loss); routing read exactly, no prior | `sopc_learned_i2_j0` / `thr` | 18.3 | 0 of 2 |
| The same, under the root-oriented prior, which takes the counter's sign from the expression | `sopc_learned_i2_j0` / `root_thr` | 56.5 | 1 of 2 |
| True parse given, circuit executor, tables as trained | `oraclec_j0` / `base` | 61.5 | 0 of 1 |
| True parse given, circuit executor, tables made exact | `oraclec_j0` / `hardtables` | 100.0 | 1 of 1 |

Source: `shared/eddy/E5_exploratory_grid/analysis/arms.csv`.

The structure-only router learns the parse but does not use it reliably when read softly: as trained it scores 12.3%, and the shallow prior alone lifts it only to 25.4%. Reading its routing exactly makes it exact in 1 of 3 runs without the prior and in 3 of 3 with it: the prior settles relations that training at depths 1 to 4 never shows. The other pieces matter too. A router that can read the tokens scores 11.8% with the same executor, and the MLP executor scores 13.0% with the same router. A nesting level learned instead of given scores 18.3% with exact routing and no prior, but one of its runs had learned to count brackets with the opposite sign; read under the root-oriented prior, which takes the sign from the expression, 1 of 2 runs answers every Test E expression (`sopc_learned_i2_j0_s0` at the far depths 16, 24 and 32: 100.0, 100.0, 96.0%; `sopc_learned_i2_j0_s1` at the far depths 16, 24 and 32: 13.0, 17.0, 17.0%, `shared/eddy/E5_exploratory_grid/runs/*/far_root_thr.json`). The circuit executor itself loses accuracy through its soft tables: given the true parse, it scores 61.5% with its tables as trained and 100.0% with the same tables made exact (one run). E6 repeats the exact result with training on depths 1 to 2 and 1 to 3 (`docs/FINDINGS.md`, section 3.2).

### 3.3 The result replicates on new seeds and new data (E7, H1 to H3)

Table 4. Preregistered replication of `sopc_i2_j0` (routing read exactly under the shallow prior, tables as trained).

| ID | Supported if | Runs meeting it | Verdict |
| --- | --- | --- | --- |
| H1 | every run at least 99% on Test E (chosen budget) and at depth 32 (2T), shallow_thr | 5 of 5 | supported |
| H2 | every run: Test E shallow_thr minus shallow_soft at least 50 points | 5 of 5 | supported |
| H3 | every run: thresholded table under the shallow prior equals the parse rule (210 of 210) and operator tables equal arithmetic mod 7 (147 of 147) | 5 of 5 | supported |

Source: `shared/eddy/E7_replication/analysis/verdicts.json`.

Read exactly, every run scores 100.0% on Test E and 100.0% at depth 32; read softly, 16.9 to 22.2% on Test E; as trained, 11.1 to 11.9%. Under the shallow prior its routing equals the parse rule in 210 of 210 entries and its operator tables equal arithmetic modulo 7 in 147 of 147 cells in every run; without the prior, 3 to 4 of 210 entries differ.

### 3.4 Soft tables hide an error that grows with depth (E7, H4 to H6)

Table 5. Preregistered predictions on deeper expressions (`AMENDMENT_deeper.md`), with routing read exactly under the shallow prior and the operator tables either as trained (soft) or with each cell made one-hot on its largest entry (exact).

| ID | Supported if | Runs meeting it | Verdict |
| --- | --- | --- | --- |
| H4 | hardened tables: every run 100% at depths 64, 128 and 256, and the probability of the correct answer at least 0.99 for every expression at every depth | 5 of 5 | supported |
| H5 | tables as trained: in every run the mean probability of the correct answer falls from depth 16 to 64 to 256, and is below 0.5 at depth 256 | 5 of 5 | supported |
| H6 | tables as trained: in every run accuracy at depth 64 is at least 99% while the mean probability of the correct answer there is below 0.9 | 5 of 5 | supported |

Source: `shared/eddy/E7_replication/analysis/verdicts_deeper.json`.

Table 6. Range over the 5 runs at each depth. With soft tables, accuracy stays at 100% through depth 64 while the probability of the correct answer falls; with exact tables, every expression is right.

| Depth | Expressions per run | Most operators | Soft: mean probability of the correct answer | Soft: accuracy (%) | Exact: accuracy (%) | Exact: smallest probability |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 40 | 63 | 0.654 to 0.672 | 100.0 | 100.0 | 1.000 |
| 32 | 40 | 121 | 0.524 to 0.543 | 100.0 | 100.0 | 1.000 |
| 64 | 40 | 255 | 0.249 to 0.264 | 100.0 | 100.0 | 1.000 |
| 128 | 20 | 470 | 0.196 to 0.204 | 60.0 to 65.0 | 100.0 | 1.000 |
| 256 | 20 | 962 | 0.139 to 0.142 | 40.0 to 45.0 | 100.0 | 1.000 |

Source: `shared/eddy/E7_replication/runs/*/deep_shallow_thr_{soft,hard}.json`. A probability slightly above 1 is rounding in the product of one-hot tables.

Deviation: in the first attempt the evaluations of sopc_i2_j0_s4 and sopc_i2_j0_s6 were stopped by the system for lack of memory and counted as failures (H4 3 of 5, H5 3 of 5, H6 3 of 5); as the preregistration allows, both were restarted once with the same seed and settings (`shared/eddy/E7_replication/EXPERIMENT.md`).

## 4. Interpretation

### 4.1 The model generalizes in its exact form only

Trained on depths 1 to 4, the replication runs with routing and tables made exact answer every expression up to depth 256, and their routing and tables equal the parse rule and arithmetic modulo 7 entry by entry (under the shallow prior). The router's form explains why. It reads only token types and the clamped difference in nesting level between tokens, so it can meet only a fixed set of relations. Across the 14 structure-only runs of E5 with the given counter, training at depths 1 to 4 met 78 of them; expressions at depth 8 met 99, of which 21 never occur in training, and depths 12 and 32 added none beyond those. In the 3 runs of the main configuration, the learned table wrongly accepts 0 of these unseen relations under the shallow prior, which the parse rule rejects, and 0 to 1 without it (`shared/eddy/E5_exploratory_grid/runs/sopc*/unseen_relations.json`). Past that depth, evaluating a deeper expression is the same finite rule applied more times. As trained, with soft routing and soft tables, the same models are near chance at depths 12 and 16. The generalization is real, but it belongs to the exact reading of the model, not to the model as trained.

### 4.2 What this says about the proposal's hypothesis

The proposal's constraint, routing that cannot read the operand values, was not sufficient: in E1 it cost accuracy (P4). In its strictest form, a router that reads nothing but token types and relative nesting, it is part of the configuration that extrapolates exactly, and a router that can read the tokens stays near chance with the same executor (Table 3). But the configuration that works also supplies the nesting level (one learned-counter run shows it can be learned instead), a prior that settles relations training never shows, a table executor, and exact routing and tables after training. Those are the ingredients of the built-in solutions the proposal set out to approach with learned routing, so the exploratory result sits on the built-in side of the gap the proposal described. It explains why the learned version fell short; it does not close the gap, though the learned-counter run moves one piece back to the learned side.

### 4.3 Why soft learned steps fail far out

Each soft table cell puts most of its weight on the correct value (at least 0.97 to 0.98 in every run), yet over hundreds of operators the missing weight compounds: the probability of the correct final answer falls toward the 1/7 of a uniform guess by depth 256 (Table 6). Accuracy hides this for a long time, because the correct value keeps the largest share while the rest is spread over six wrong values; once it loses that plurality, answers flip. Soft routing adds a second source of the same kind of error, which fits the far earlier failure of the fully soft reading (Table 3 and section 3.3); the deeper test measures soft tables only, so the contribution of soft routing at each depth is inferred, not measured. The same mechanism is a plausible reading of E1's learned arms: on Test E they get the value of height-1 subtrees right 92.2 to 100.0% of the time and of height-16 subtrees 11.3 to 15.7% (`shared/eddy/E1_preregistered_grid/analysis/confirmatory/by_height.csv`), but E1 did not test the mechanism directly.

The error grows as a forward pass gets deeper, which is the counterpart of gradients vanishing on the way back. Signal-propagation theory makes that link formal for deep random networks: forward signals forget how inputs differed over a depth scale, and the same quantity decides whether gradients vanish or explode ([Schoenholz et al. 2016](https://doi.org/10.48550/arXiv.1611.01232)). That theory concerns untrained networks, so here it is an analogy with a precedent, not the same result.

### 4.4 Relation to prior work

Each result agrees with recent work and none is new. A universal transformer that counts parenthesis depth and routes with masked hard attention, trained on depths 1 and 2, is exact on every tested depth up to 30 ([Ito et al. 2026](https://doi.org/10.48550/arXiv.2608.31067)); our exact reading is a learned instance of that recipe. Looped Transformers trained on arithmetic trees fail past their training depth mainly because they cannot locate operands, while a model given the operands stays near exact ([Guilhot et al. 2026](https://doi.org/10.48550/arXiv.2612.12889)), which is E1's pattern. A differentiable stack accumulates variance in its soft actions, so retrieval fails on longer inputs even when the most likely actions are right, and errors begin where the retrieval probability falls below 1/2 ([Kaszás et al. 2026](https://doi.org/10.48550/arXiv.2612.16736)); softmax attention must disperse as inputs grow ([Veličković et al. 2024](https://doi.org/10.48550/arXiv.2410.01104)); and discrete states with hard attention give exact size generalization in neural algorithmic reasoning ([Rodionov and Prokhorenkova 2024](https://doi.org/10.48550/arXiv.2402.11628)). `docs/RELATED_WORK.md` has the details and which papers were read in full.

### 4.5 Relation to Helen's experiment

Helen's experiment varies expression length rather than nesting depth and compares a Transformer with a running state (STT) against a plain Transformer, a recurrence-only model and an LSTM (her repository, github.com/SavagePancake/stt-nested-arithmetic). Her STT leads the plain Transformer by a wide margin at the longest lengths, which agrees with the picture here: structure helps a soft model. Whether the accumulated-error mechanism explains the errors that remain in her models is untested; the probability her models give the correct value, measured against length, would test it.

## 5. Limitations

- One task family (fully parenthesized infix arithmetic modulo 7), small models and one family of architectures.
- Exploratory choices were made on dev splits, but E5 and E6 then read the test splits, and many readings were tried; their numbers are not adjusted for that. E7 replicates one configuration on new data, which addresses this for that configuration only.
- The nesting level, the prior, the table executor and the exact reading are knowledge we supplied. The results do not show that a general Transformer discovers the rule.
- Tables and routing are made exact after training. The results do not show that a model learns to be exact by itself.
- The deeper test measures soft tables with exact routing; the role of soft routing by depth is inferred.
- Two deep evaluations in E7 were restarted once after a memory failure, as the preregistration allows.
- The root-oriented reading of the learned-counter runs was planned after the E2 pilot that suggested it and before these runs were read with it, but it remains exploratory, and two runs are few.

## 6. What the proposal's aim still needs

- Learn the nesting level reliably. In E5, 1 of the 2 learned-counter runs (trained with the subexpression loss) learned to count brackets, with the opposite sign, and became exact under the root-oriented reading; the other learned a wrong program. One E2 pilot without that loss also found the bracket depth itself (with the opposite sign) and, with routing read exactly, scored 100.0, 100.0, 100.0, 100.0 and 97.0% at depths 8, 12, 16, 24 and 32, against 10.2% at depth 12 as trained; it is one seed and has not been replicated (`shared/eddy/E2_cloud_pilots/dev_checks.csv`, run `sop_circ_init-2_learned_noaux_s0`).
- Make the steps exact by learning rather than by a reading after training, for example with training that drives routing and tables toward hard decisions. In pilots the MLP executor came close to exact only after fine-tuning with discrete programs (`docs/CLAIMS.md`, P-5); training the whole model to be exact has not been tested.
- Measure the probability of the correct answer, not only accuracy, when testing extrapolation: an accuracy test to depth 30 or 64 cannot tell an exact program from one that is slowly failing.

## 7. Conclusion

Routing that cannot read operand values did not, by itself, make the learned two-stage model extrapolate. Once the nesting level is available (supplied, or in one of two runs learned) and the learned rules are read exactly, the same kind of model is exact far beyond its training depth, and a preregistered replication confirms it in every run. The deeper test shows why the learned version falls short: soft steps accumulate error that accuracy hides until answers flip. The project's contribution is this diagnosis, tested in advance and replicated, of why learned routing fails; getting a model to find the structure reliably and become exact on its own remains open.

## References

- Guilhot, Q., Blayney, H., and Dong, X. (2026). Depth Is Not Enough: Compositional Generalization in Looped Transformers. https://doi.org/10.48550/arXiv.2612.12889
- Ito, T., Puri, R., Campbell, M., and Ram, P. (2026). Universal Transformers for Circuit Computations: Perfect Length Generalization in Tiny Transformers. https://doi.org/10.48550/arXiv.2608.31067
- Kaszás, B., Roy, S., and Murray, M. (2026). Length Generalisation Failure in Differentiable Stacks. https://doi.org/10.48550/arXiv.2612.16736
- Rodionov, G., and Prokhorenkova, L. (2024). Discrete Neural Algorithmic Reasoning. ICML 2025. https://doi.org/10.48550/arXiv.2402.11628
- Schoenholz, S. S., Gilmer, J., Ganguli, S., et al. (2016). Deep Information Propagation. https://doi.org/10.48550/arXiv.1611.01232
- Veličković, P., Perivolaropoulos, C., Barbero, F., et al. (2024). Softmax is not Enough (for Sharp Size Generalisation). ICML 2025. https://doi.org/10.48550/arXiv.2410.01104
