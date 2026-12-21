# Findings (generated)

Written by `scripts/findings.py` from the files each table names. Do not edit by hand: change the data or the script and run it again. Accuracies are in percent; differences in percentage points. What the numbers support, and how far, is in `docs/CLAIMS.md`.

## 1. Evaluation sets

Built by `lp/data.py` (`default_splits(0.25)`, data seed 1234), `lp/train.py` (`dev_splits`, seed 1234 + 7919) and `scripts/eval_far.py` (seed 1234 + 7919), modulo 7, infix. Counted here by building them.

| Split | Role | Depths | Operators | Operands | Shape | Templates per depth | Operand sets per template | Expressions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | validation | 1, 2, 3, 4, 5 | 1 to 12 | noabs | random | 50 | 4 | 1000 |
| A_in_range | test | 1, 2, 3, 4 | 1 to 10 | noabs | random | 125 | 4 | 2000 |
| B_longer | test | 4 | 11 to 15 | noabs | random | 125 | 4 | 500 |
| C_deeper | test | 5, 6, 7, 8 | 5 to 10 | noabs | random | 125 | 4 | 2000 |
| D_deeper_longer | test | 5, 6, 7, 8 | 5 to 24 | noabs | random | 125 | 4 | 2000 |
| D_uniform | test | 5, 6, 7, 8 | 5 to 24 | uniform | random | 125 | 4 | 2000 |
| E_far | test | 12, 16 | 12 to 48 | noabs | random | 62 | 4 | 496 |
| shape_left_chain | test | 5, 6, 7, 8 | set by the shape | noabs | left_chain | 62 | 4 | 992 |
| shape_right_chain | test | 5, 6, 7, 8 | set by the shape | noabs | right_chain | 62 | 4 | 992 |
| shape_complete | test | 5, 6 | set by the shape | noabs | complete | 62 | 4 | 496 |
| dev_d8 | dev (exploratory choices) | 8 | 8 to 24 | noabs | random | 100 | 4 | 400 |
| dev_d12 | dev (exploratory choices) | 12 | 12 to 48 | noabs | random | 100 | 4 | 400 |
| far_d16 | far (exploratory checks) | 16 | 16 to 64 | noabs | random | 50 | 4 | 200 |
| far_d24 | far (exploratory checks) | 24 | 24 to 96 | noabs | random | 25 | 4 | 100 |
| far_d32 | far (exploratory checks) | 32 | 32 to 128 | noabs | random | 25 | 4 | 100 |

Training budget used for comparisons: 20,000 updates of 64 expressions = 1,280,000 expressions. Chance accuracy is 1/7 = 14.3%.

## 2. E1, the preregistered grid (confirmatory)

### 2.1 Answer accuracy by arm

Mean over seeds at the budget chosen per run on validation depth 5; 95% two-level bootstrap interval. Test D (depths 5 to 8, up to 24 operators) is the primary endpoint. "Trained" counts the runs whose training accuracy at depth 4 ended at 0.90 or above. Sorted by Test D.

| Arm | Seeds | Trained | A in range | B longer | C deeper | D deeper and longer | E far |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oracle | 2 | 2 of 2 | 100.0 [99.9, 100.0] | 100.0 [100.0, 100.0] | 99.1 [97.8, 100.0] | 99.2 [98.4, 99.9] | 73.9 [44.6, 100.0] |
| vis_rel_given_codes | 1 | 1 of 1 | 99.2 [98.9, 99.6] | 96.4 [94.8, 97.8] | 94.6 [93.3, 95.9] | 51.2 [47.9, 54.4] | 16.3 [13.1, 19.8] |
| vis_rel_given | 3 | 3 of 3 | 99.7 [99.4, 99.9] | 92.5 [82.2, 99.4] | 67.0 [61.1, 71.9] | 37.4 [33.8, 41.1] | 11.5 [9.1, 13.9] |
| loop_rel_given | 2 | 2 of 2 | 99.0 [98.4, 99.4] | 90.9 [88.5, 93.4] | 54.1 [43.8, 64.0] | 31.3 [26.2, 36.5] | 15.8 [12.4, 19.2] |
| anchor_rel_given | 3 | 2 of 3 | 99.5 [99.1, 99.8] | 71.4 [46.6, 88.6] | 53.5 [45.3, 62.6] | 29.6 [25.1, 35.1] | 14.7 [12.0, 17.5] |
| blind_rel_given | 1 | 1 of 1 | 99.7 [99.5, 99.9] | 70.4 [64.8, 76.0] | 52.2 [48.4, 55.8] | 29.1 [26.2, 32.0] | 13.3 [10.9, 15.7] |
| anchor_rel_learned_randpos | 1 | 1 of 1 | 99.2 [98.9, 99.6] | 95.2 [93.2, 97.0] | 47.3 [44.0, 50.5] | 23.6 [21.4, 26.1] | 13.5 [10.5, 16.5] |
| loop_none | 2 | 2 of 2 | 98.5 [96.8, 99.9] | 93.2 [86.6, 98.8] | 34.2 [28.5, 40.0] | 22.9 [19.1, 27.0] | 16.2 [13.4, 19.3] |
| anchor_rel_learned | 3 | 2 of 3 | 98.5 [96.4, 99.9] | 72.4 [50.0, 92.2] | 29.0 [24.4, 34.1] | 19.8 [17.1, 22.4] | 14.7 [11.8, 17.7] |
| anchor_abs | 3 | 3 of 3 | 99.8 [99.5, 100.0] | 69.3 [61.0, 77.2] | 28.0 [23.1, 32.3] | 19.4 [17.2, 22.0] | 13.7 [11.1, 16.5] |
| vis_none | 1 | 1 of 1 | 99.3 [98.9, 99.7] | 84.6 [80.0, 88.8] | 24.2 [21.7, 26.8] | 18.4 [16.4, 20.4] | 16.1 [12.9, 19.2] |
| anchor_none | 3 | 2 of 3 | 97.1 [92.4, 99.9] | 68.5 [35.6, 95.6] | 22.6 [15.5, 32.3] | 17.4 [15.0, 20.3] | 13.9 [11.5, 16.6] |
| vis_rel_learned | 1 | 1 of 1 | 99.6 [99.3, 99.9] | 93.2 [90.8, 95.6] | 25.0 [22.6, 27.5] | 17.3 [15.3, 19.3] | 15.5 [12.5, 18.8] |
| std | 1 | 1 of 1 | 99.7 [99.5, 99.9] | 93.6 [91.0, 96.0] | 20.0 [18.0, 21.9] | 16.4 [14.8, 18.0] | 17.7 [14.3, 21.4] |

Source: `shared/eddy/E1_preregistered_grid/analysis/confirmatory/arms.csv`. Source: `shared/eddy/E1_preregistered_grid/analysis/confirmatory/selected.csv`.

### 2.2 Preregistered contrasts P1 to P4

Differences in percentage points of Test D answer accuracy, Holm-adjusted together. Verdicts apply the rules in `PREREGISTRATION.md` to the numbers, in code.

| ID | Contrast | Difference [95% interval] | Holm p | Supported if the difference is | Verdict |
| --- | --- | --- | --- | --- | --- |
| P1 | anchor_rel_given minus anchor_none | +12.2 [+7.1, +18.1] | 0.004 | at least +20.0 and Holm p < 0.05 | not supported: positive and Holm-significant, but below the preregistered +20.0 |
| P2 | anchor_rel_given minus anchor_abs | +10.3 [+5.7, +15.6] | 0.004 | at least +20.0 and Holm p < 0.05 | not supported: positive and Holm-significant, but below the preregistered +20.0 |
| P3 | anchor_rel_given minus loop_rel_given | -1.7 [-8.5, +4.8] | 0.565 | above 0 and Holm p < 0.05 | not supported: interval includes 0 |
| P4 | anchor_rel_given minus vis_rel_given | -7.7 [-12.9, -2.1] | 0.014 | 95% interval lower end above -5.0 | not supported: lower end of the 95% interval is below -5.0 |

Source: `shared/eddy/E1_preregistered_grid/analysis/confirmatory/contrasts.csv`.

### 2.3 Secondary contrasts S1 to S8 (uncorrected)

| ID | Contrast | Endpoint | Difference [95% interval] | p | Note |
| --- | --- | --- | --- | --- | --- |
| S1 | anchor_rel_learned minus anchor_rel_given | D_deeper_longer acc | -9.9 [-15.7, -5.2] | 0.001 | equivalence within 0.10: False (90% interval -14.6 to -5.8) |
| S2 | oracle minus anchor_rel_given | D_deeper_longer acc | +69.5 [+64.2, +74.2] | 0.001 |  |
| S3 | anchor_rel_given minus anchor_none | C_deeper acc | +30.9 [+19.1, +42.8] | 0.001 |  |
| S4 | anchor_rel_given minus anchor_none | E_far acc | +0.7 [-2.8, +4.5] | 0.667 |  |
| S5 | anchor_rel_given minus anchor_none | D_deeper_longer node_acc | +6.3 [-2.2, +14.9] | 0.171 |  |
| S6 | loop_rel_given minus loop_none | D_deeper_longer acc | +8.4 [+2.4, +14.6] | 0.002 |  |
| S7 | anchor_rel_given minus anchor_none | B_longer acc | +2.9 [-33.7, +40.1] | 0.867 |  |
| S8 | vis_rel_given_codes minus vis_rel_given | D_deeper_longer acc | +13.9 [+10.1, +17.4] | 0.001 |  |

Source: `shared/eddy/E1_preregistered_grid/analysis/confirmatory/contrasts.csv`.

### 2.4 Sensitivity analysis: only runs that trained

Runs left out (training accuracy at depth 4 below 0.90): `anchor_none_s2`, `anchor_rel_given_s2`, `anchor_rel_learned_s0`.

| ID | Contrast | Difference [95% interval] | Holm p | Verdict |
| --- | --- | --- | --- | --- |
| P1 | anchor_rel_given minus anchor_none | +12.3 [+5.5, +19.6] | 0.004 | not supported: positive and Holm-significant, but below the preregistered +20.0 |
| P2 | anchor_rel_given minus anchor_abs | +11.0 [+4.8, +17.6] | 0.004 | not supported: positive and Holm-significant, but below the preregistered +20.0 |
| P3 | anchor_rel_given minus loop_rel_given | -0.9 [-9.4, +7.0] | 0.822 | not supported: interval includes 0 |
| P4 | anchor_rel_given minus vis_rel_given | -7.0 [-13.7, -0.4] | 0.068 | not supported: lower end of the 95% interval is below -5.0 |

Source: `shared/eddy/E1_preregistered_grid/analysis/sensitivity_trained/contrasts.csv`.

### 2.5 Execution check: ORACLE at 2T

The preregistration reads execution as not the bottleneck if ORACLE answers at least 90% at depth 8 with 2T steps. Per run, from each run's own summary at 2T (not the chosen budget).

| Run | Test D, depth 8 | Test D, all | Test E, depth 12 | Test E, depth 16 |
| --- | --- | --- | --- | --- |
| oracle_s0 | 100.0 | 100.0 | 100.0 | 100.0 |
| oracle_s1 | 99.6 | 99.7 | 99.6 | 100.0 |

Source: `shared/eddy/E1_preregistered_grid/runs/oracle_s*/summary.json`.

## 3. Exploratory results

Everything in this section was designed after the preregistered analysis. Mean over seeds at the budget chosen per run and variant on validation depth 5; 95% two-level bootstrap interval. Variants are test-time changes to a trained model (`shared/eddy/E5_exploratory_grid/EXPERIMENT.md`).

### 3.1 E5: structure-only programs with the circuit executor, test splits

| Design | Variant | Seeds | A_in_range | B_longer | C_deeper | D_deeper_longer | E_far | shape_complete | dev_d12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| oraclec_j0 | base | 1 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 89.0 [86.2, 91.6] | 61.5 [53.2, 69.8] | 38.7 [31.0, 46.8] | 62.7 [53.0, 71.5] |
| oraclec_j0 | hardtables | 1 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sop_mlp_i2_j0 | base | 2 | 99.8 [99.5, 100.0] | 97.8 [96.6, 98.9] | 61.4 [57.9, 64.6] | 41.9 [38.0, 45.9] | 15.7 [12.5, 19.2] | 15.9 [11.7, 20.0] | 13.8 [10.8, 16.8] |
| sop_mlp_i2_j0 | mask_soft | 2 | 99.5 [99.2, 99.8] | 96.1 [94.4, 97.6] | 76.8 [74.2, 79.4] | 50.0 [46.7, 53.1] | 15.8 [11.9, 20.2] | 16.2 [12.7, 19.8] | 15.6 [12.8, 18.5] |
| sop_mlp_i2_j0 | shallow_arg | 2 | 15.8 [13.7, 18.1] | 15.3 [11.4, 19.0] | 13.5 [12.2, 14.8] | 13.7 [12.0, 15.2] | 13.0 [10.5, 15.5] | 12.5 [9.9, 15.1] | 12.1 [9.4, 14.9] |
| sop_mlp_i2_j0 | shallow_soft | 2 | 99.6 [99.3, 99.9] | 95.2 [90.4, 99.0] | 66.0 [61.2, 70.8] | 44.4 [41.4, 47.4] | 14.5 [10.7, 18.3] | 16.4 [13.7, 19.2] | 15.2 [12.2, 18.2] |
| sopc_deeper_j0 | arg | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 99.1 [98.2, 99.8] | 30.6 [23.4, 38.2] | 56.8 [48.8, 64.7] | 36.5 [28.0, 45.2] |
| sopc_deeper_j0 | base | 2 | 100.0 [100.0, 100.0] | 99.8 [99.4, 100.0] | 97.0 [95.8, 98.0] | 63.7 [60.1, 67.4] | 12.2 [9.0, 15.4] | 11.4 [8.3, 14.5] | 13.9 [10.2, 18.0] |
| sopc_deeper_j0 | thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_j0 | base | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 89.6 [86.8, 92.2] | 78.6 [73.2, 83.5] | 12.3 [9.1, 15.5] | 28.0 [19.0, 37.6] | 10.3 [7.5, 13.4] |
| sopc_i2_j0 | mask_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_j0 | shallow_soft | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 93.2 [89.5, 96.1] | 25.4 [19.0, 32.1] | 28.2 [18.5, 37.8] | 26.3 [18.6, 34.3] |
| sopc_i2_j0 | shallow_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_j0 | thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 80.9 [68.9, 100.0] | 85.5 [75.8, 100.0] | 52.8 [24.7, 100.0] | 100.0 [100.0, 100.0] | 60.7 [34.6, 100.0] |
| sopc_i2_j3 | base | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 89.6 [86.6, 92.3] | 78.2 [72.7, 83.6] | 12.4 [9.2, 15.7] | 27.4 [17.9, 38.5] | 10.4 [7.5, 13.5] |
| sopc_i2_j3 | mask_thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_j3 | shallow_soft | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 92.9 [89.1, 96.5] | 24.9 [17.3, 32.9] | 27.4 [17.9, 38.5] | 25.5 [17.2, 35.2] |
| sopc_i2_j3 | shallow_thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_j3 | thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 71.8 [68.0, 75.8] | 78.1 [74.7, 81.6] | 29.0 [22.2, 36.1] | 100.0 [100.0, 100.0] | 40.1 [32.0, 49.0] |
| sopc_j0 | base | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 62.5 [57.9, 67.0] | 64.5 [58.5, 71.0] | 10.3 [7.3, 13.4] | 74.4 [56.1, 100.0] | 12.2 [8.5, 15.8] |
| sopc_j0 | mask_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_j0 | shallow_soft | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 99.9 [99.7, 100.0] | 78.1 [62.0, 100.0] | 74.4 [55.6, 100.0] | 81.9 [67.2, 100.0] |
| sopc_j0 | shallow_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_j0 | thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 44.2 [40.3, 48.0] | 41.9 [38.1, 45.8] | 9.9 [7.5, 12.8] | 100.0 [100.0, 100.0] | 10.0 [7.2, 12.9] |
| sopc_learned_i2_j0 | base | 2 | 91.1 [80.1, 100.0] | 56.4 [10.8, 100.0] | 53.6 [18.5, 88.9] | 42.4 [15.4, 70.3] | 11.4 [8.8, 14.1] | 15.4 [12.5, 18.5] | 12.8 [8.2, 17.8] |
| sopc_learned_i2_j0 | mask_thr | 2 | 21.0 [8.4, 35.1] | 12.6 [9.6, 15.8] | 9.5 [8.2, 11.0] | 10.1 [8.7, 11.3] | 8.9 [6.5, 11.3] | 12.5 [9.5, 15.5] | 9.6 [6.9, 12.5] |
| sopc_learned_i2_j0 | root_thr | 2 | 83.7 [64.8, 100.0] | 57.1 [12.0, 100.0] | 57.1 [12.8, 100.0] | 57.1 [13.2, 100.0] | 56.5 [11.1, 100.0] | 57.2 [12.3, 100.0] | 57.4 [12.5, 100.0] |
| sopc_learned_i2_j0 | shallow_soft | 2 | 67.4 [61.0, 73.8] | 12.2 [8.4, 16.0] | 15.1 [11.2, 19.3] | 12.2 [8.6, 16.1] | 11.9 [6.7, 17.3] | 11.6 [8.3, 14.7] | 12.8 [8.2, 18.0] |
| sopc_learned_i2_j0 | shallow_thr | 2 | 49.5 [29.2, 70.0] | 13.7 [10.6, 16.9] | 12.0 [8.8, 15.3] | 11.6 [8.1, 15.3] | 10.8 [6.9, 14.9] | 13.5 [10.5, 16.5] | 12.0 [7.5, 17.0] |
| sopc_learned_i2_j0 | thr | 2 | 91.3 [80.4, 100.0] | 56.2 [10.4, 100.0] | 43.5 [14.1, 74.1] | 44.6 [10.1, 80.5] | 18.3 [6.9, 32.7] | 56.1 [10.3, 100.0] | 24.8 [8.2, 45.3] |
| sopc_noaux_i2_j0 | base | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 90.5 [87.5, 93.2] | 77.2 [68.7, 85.2] | 12.3 [8.9, 15.7] | 26.9 [12.5, 43.5] | 10.5 [7.7, 13.5] |
| sopc_noaux_i2_j0 | mask_thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_noaux_i2_j0 | shallow_soft | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [99.9, 100.0] | 89.1 [80.9, 96.6] | 20.3 [12.9, 28.8] | 27.0 [12.7, 43.5] | 21.5 [14.2, 30.2] |
| sopc_noaux_i2_j0 | shallow_thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_noaux_i2_j0 | thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_shallow_i2_j0 | arg | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 94.2 [85.7, 100.0] | 100.0 [100.0, 100.0] | 96.2 [90.5, 100.0] |
| sopc_shallow_i2_j0 | base | 2 | 100.0 [100.0, 100.0] | 99.7 [99.1, 100.0] | 98.5 [96.5, 100.0] | 65.8 [56.5, 74.9] | 12.5 [9.4, 15.9] | 12.2 [9.1, 15.5] | 12.6 [8.5, 17.8] |
| sopc_shallow_i2_j0 | thr | 2 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| visc_j0 | base | 2 | 85.1 [68.2, 100.0] | 71.8 [40.0, 100.0] | 27.3 [24.3, 30.9] | 19.0 [16.8, 21.3] | 11.8 [9.5, 14.5] | 13.4 [10.9, 15.7] | 14.1 [11.0, 17.5] |

Source: `shared/eddy/E5_exploratory_grid/analysis/arms.csv`.

### 3.2 E6: the main configuration trained on depths 1 to 2 and 1 to 3

| Design | Variant | Seeds | A_in_range | B_longer | C_deeper | D_deeper_longer | E_far | shape_complete | dev_d12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sopc_i2_d123_j0 | base | 3 | 95.2 [93.7, 96.7] | 22.5 [18.4, 26.8] | 33.3 [30.3, 36.5] | 21.7 [19.4, 23.9] | 11.4 [8.6, 14.2] | 9.5 [7.1, 12.2] | 11.8 [8.9, 15.0] |
| sopc_i2_d123_j0 | mask_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_d123_j0 | shallow_soft | 3 | 97.0 [95.8, 98.0] | 22.5 [18.4, 26.9] | 40.9 [37.6, 44.3] | 24.6 [21.9, 27.1] | 11.4 [8.5, 14.0] | 9.5 [7.2, 12.1] | 11.2 [8.2, 14.5] |
| sopc_i2_d123_j0 | shallow_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_d123_j0 | thr | 3 | 96.0 [94.2, 97.6] | 96.5 [93.2, 99.2] | 82.1 [78.9, 85.3] | 81.7 [78.4, 84.8] | 79.9 [73.0, 86.1] | 100.0 [100.0, 100.0] | 71.6 [62.9, 79.8] |
| sopc_i2_d12_j0 | base | 3 | 70.7 [67.1, 74.1] | 14.0 [11.0, 17.0] | 18.5 [16.5, 20.4] | 15.6 [13.9, 17.2] | 11.3 [8.9, 13.7] | 14.7 [11.5, 18.1] | 16.5 [13.2, 20.0] |
| sopc_i2_d12_j0 | mask_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_d12_j0 | shallow_soft | 3 | 71.9 [68.3, 75.1] | 14.2 [11.2, 17.4] | 19.9 [17.9, 21.9] | 16.2 [14.5, 18.0] | 11.5 [9.1, 14.1] | 14.7 [11.5, 18.1] | 17.0 [13.5, 20.8] |
| sopc_i2_d12_j0 | shallow_thr | 3 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| sopc_i2_d12_j0 | thr | 3 | 96.1 [94.3, 97.6] | 96.5 [93.1, 99.2] | 82.0 [78.7, 85.2] | 81.7 [78.5, 84.9] | 80.1 [73.3, 86.3] | 100.0 [100.0, 100.0] | 71.6 [62.9, 79.8] |

Source: `shared/eddy/E6_training_depth_grid/analysis/arms.csv`.

### 3.3 E2 pilots: one seed, dev splits and far depths

Answer accuracy at 2T on the dev split at depth 12 (400 expressions) and the far split at depth 32 (100 expressions). Validation depth 5 and the other far depths are in the source file. One seed per row, so no interval.

| Run | base, dev_d12 | thr, dev_d12 | shallow_thr, dev_d12 | root_thr, dev_d12 | mask_thr, dev_d12 | thr, far_d32 | shallow_thr, far_d32 | root_thr, far_d32 | mask_thr, far_d32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sop_circ_deeper_s0 | 13.8 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sop_circ_init-2_d123_s0 | 12.0 | 71.2 | 100.0 | 100.0 | 100.0 | 73.0 | 100.0 | 100.0 | 100.0 |
| sop_circ_init-2_d12_s0 | 16.5 | 71.2 | 100.0 | 100.0 | 100.0 | 73.0 | 100.0 | 100.0 | 100.0 |
| sop_circ_init-2_deeper_s0 | 15.5 | 100.0 | 100.0 | 100.0 | 100.0 | 97.0 | 97.0 | 97.0 | 97.0 |
| sop_circ_init-2_deeper_st_s0 | 31.2 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sop_circ_init-2_learned_noaux_s0 | 10.2 | 100.0 | 9.0 | 100.0 | 11.0 | 97.0 | 11.0 | 97.0 | 10.0 |
| sop_circ_init-2_learned_s0 | 16.0 | 10.5 | 10.0 | 10.0 | 10.2 | 11.0 | 11.0 | 11.0 | 11.0 |
| sop_circ_init-2_pool100_s0 | 12.2 | 12.5 | 100.0 | 100.0 | 100.0 | 10.0 | 100.0 | 100.0 | 100.0 |
| sop_circ_init-2_pool25_s0 | 10.8 | 13.0 | 15.8 | 15.8 | 15.8 | 10.0 | 7.0 | 7.0 | 7.0 |
| sop_circ_init-2_s0 | 10.0 | 41.0 | 100.0 | 100.0 | 100.0 | 10.0 | 100.0 | 100.0 | 100.0 |
| sop_circ_init-2_shallow_s0 | 14.2 | 100.0 | 100.0 | 100.0 | 100.0 | 99.0 | 99.0 | 99.0 | 99.0 |
| sop_circ_shallow_s0 | 13.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sop_geo_given_j0_circuit_s0 | 14.0 | 9.0 | 100.0 | 100.0 | 100.0 | 11.0 | 100.0 | 100.0 | 100.0 |
| sop_geo_given_j0_s0 | 11.2 | 11.2 | 10.5 | 10.5 | 10.5 | 9.0 | 13.0 | 13.0 | 10.0 |
| sop_geo_given_j0_st_ft5_s0 | 17.8 | 12.5 | 95.8 | 95.8 | 96.5 | 9.0 | 92.0 | 92.0 | 90.0 |
| sop_geo_given_j0_st_ft_s0 | 15.0 | 17.5 | 99.2 | 99.2 | 99.2 | 10.0 | 97.0 | 97.0 | 97.0 |
| sop_geo_given_s0 | 13.0 | 13.0 | 12.5 | 12.5 | 13.0 | 14.0 | 14.0 | 14.0 | 14.0 |
| vis_rel_given_j0_circuit_s0 | 16.2 |  |  |  |  |  |  |  |  |

Source: `shared/eddy/E2_cloud_pilots/dev_checks.csv`.

### 3.4 The learned program read as a rule

The thresholded table (match when p is at least 1/2) for the rows the circuit executor reads, compared entry by entry with the parse rule of fully parenthesized infix; and the operator tables compared with arithmetic modulo 7 (`scripts/read_rule.py`).

| Set | Run | Prior | Counter orientation | Table entries that differ from the parse rule | Operator-table cells that differ from arithmetic |
| --- | --- | --- | --- | --- | --- |
| E2 | sop_circ_init-2_learned_noaux_s0 | none | -1 | 8 of 210 | 0 of 147 |
| E2 | sop_circ_init-2_learned_noaux_s0 | root | -1 | 8 of 210 | 0 of 147 |
| E2 | sop_circ_init-2_pool100_s0 | shallow | 1 | 1 of 210 | 0 of 147 |
| E2 | sop_circ_init-2_pool25_s0 | shallow | 1 | 4 of 210 | 4 of 147 |
| E2 | sop_circ_init-2_s0 | none | 1 | 4 of 210 | 0 of 147 |
| E2 | sop_circ_init-2_s0 | shallow | 1 | 0 of 210 | 0 of 147 |
| E2 | sop_geo_given_j0_circuit_s0 | shallow | 1 | 81 of 210 | 0 of 147 |
| E5 | sopc_deeper_j0_s0 | none | 1 | 127 of 210 | 0 of 147 |
| E5 | sopc_deeper_j0_s0 | shallow | 1 | 94 of 210 | 0 of 147 |
| E5 | sopc_deeper_j0_s1 | none | 1 | 126 of 210 | 0 of 147 |
| E5 | sopc_deeper_j0_s1 | shallow | 1 | 90 of 210 | 0 of 147 |
| E5 | sopc_i2_j0_s0 | none | 1 | 4 of 210 | 0 of 147 |
| E5 | sopc_i2_j0_s0 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_i2_j0_s1 | none | 1 | 4 of 210 | 0 of 147 |
| E5 | sopc_i2_j0_s1 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_i2_j0_s2 | none | 1 | 3 of 210 | 0 of 147 |
| E5 | sopc_i2_j0_s2 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_i2_j3_s0 | none | 1 | 5 of 210 | 0 of 147 |
| E5 | sopc_i2_j3_s0 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_i2_j3_s1 | none | 1 | 5 of 210 | 0 of 147 |
| E5 | sopc_i2_j3_s1 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_j0_s0 | none | 1 | 91 of 210 | 0 of 147 |
| E5 | sopc_j0_s0 | shallow | 1 | 81 of 210 | 0 of 147 |
| E5 | sopc_j0_s1 | none | 1 | 89 of 210 | 0 of 147 |
| E5 | sopc_j0_s1 | shallow | 1 | 81 of 210 | 0 of 147 |
| E5 | sopc_j0_s2 | none | 1 | 91 of 210 | 0 of 147 |
| E5 | sopc_j0_s2 | shallow | 1 | 81 of 210 | 0 of 147 |
| E5 | sopc_learned_i2_j0_s0 | none | -1 | 6 of 210 | 0 of 147 |
| E5 | sopc_learned_i2_j0_s0 | root | -1 | 2 of 210 | 0 of 147 |
| E5 | sopc_learned_i2_j0_s0 | shallow | -1 | 8 of 210 | 0 of 147 |
| E5 | sopc_learned_i2_j0_s1 | none | 1 | 26 of 210 | 0 of 147 |
| E5 | sopc_learned_i2_j0_s1 | root | 1 | 23 of 210 | 0 of 147 |
| E5 | sopc_learned_i2_j0_s1 | shallow | 1 | 23 of 210 | 0 of 147 |
| E5 | sopc_noaux_i2_j0_s0 | none | 1 | 3 of 210 | 0 of 147 |
| E5 | sopc_noaux_i2_j0_s0 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_noaux_i2_j0_s1 | none | 1 | 3 of 210 | 0 of 147 |
| E5 | sopc_noaux_i2_j0_s1 | shallow | 1 | 0 of 210 | 0 of 147 |
| E5 | sopc_shallow_i2_j0_s0 | shallow | 1 | 4 of 210 | 0 of 147 |
| E5 | sopc_shallow_i2_j0_s0 | shallow | 1 | 4 of 210 | 0 of 147 |
| E5 | sopc_shallow_i2_j0_s1 | shallow | 1 | 4 of 210 | 0 of 147 |
| E5 | sopc_shallow_i2_j0_s1 | shallow | 1 | 4 of 210 | 0 of 147 |
| E6 | sopc_i2_d123_j0_s0 | none | 1 | 4 of 210 | 0 of 147 |
| E6 | sopc_i2_d123_j0_s0 | shallow | 1 | 0 of 210 | 0 of 147 |
| E6 | sopc_i2_d123_j0_s1 | none | 1 | 4 of 210 | 0 of 147 |
| E6 | sopc_i2_d123_j0_s1 | shallow | 1 | 0 of 210 | 0 of 147 |
| E6 | sopc_i2_d123_j0_s2 | none | 1 | 4 of 210 | 0 of 147 |
| E6 | sopc_i2_d123_j0_s2 | shallow | 1 | 0 of 210 | 0 of 147 |
| E6 | sopc_i2_d12_j0_s0 | shallow | 1 | 0 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s3 | none | 1 | 3 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s3 | shallow | 1 | 0 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s4 | none | 1 | 3 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s4 | shallow | 1 | 0 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s5 | none | 1 | 3 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s5 | shallow | 1 | 0 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s6 | none | 1 | 3 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s6 | shallow | 1 | 0 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s7 | none | 1 | 4 of 210 | 0 of 147 |
| E7 | sopc_i2_j0_s7 | shallow | 1 | 0 of 210 | 0 of 147 |

Source: `shared/eddy/*/runs/*/rule_check*.json`. Orientation -1 means the counter rises at `)` and falls at `(`, the opposite of the bracket count.

### 3.5 Relations the correct program meets only out of range

A relation is (head, query type, direction, clamped depth difference, key type). Counted by following the true parse with nearest-match scanning (`scripts/unseen_relations.py`). The last two columns count unseen relations that the run's table would wrongly match, without and with the shallow prior.

| Run | Training depths | Relations met in training | Test depth | Relations met | Never met in training | Rejections at those relations | Wrongly matched, no prior | Wrongly matched, shallow prior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2 sop_circ_init-2_d123_s0 | 1, 2, 3 | 55 | 8 | 99 | 44 | 11,348 | 1 | 0 |
| E2 sop_circ_init-2_d123_s0 | 1, 2, 3 | 55 | 12 | 99 | 44 | 36,660 | 1 | 0 |
| E2 sop_circ_init-2_d123_s0 | 1, 2, 3 | 55 | 32 | 97 | 44 | 227,312 | 1 | 0 |
| E2 sop_circ_init-2_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 1 | 0 |
| E2 sop_circ_init-2_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 1 | 0 |
| E2 sop_circ_init-2_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 1 | 0 |
| E5 sopc_deeper_j0_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 20 | 1 |
| E5 sopc_deeper_j0_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 20 | 1 |
| E5 sopc_deeper_j0_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 20 | 1 |
| E5 sopc_deeper_j0_s1 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 20 | 1 |
| E5 sopc_deeper_j0_s1 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 20 | 1 |
| E5 sopc_deeper_j0_s1 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 20 | 1 |
| E5 sopc_i2_j0_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 1 | 0 |
| E5 sopc_i2_j0_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 1 | 0 |
| E5 sopc_i2_j0_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 1 | 0 |
| E5 sopc_i2_j0_s1 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 1 | 0 |
| E5 sopc_i2_j0_s1 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 1 | 0 |
| E5 sopc_i2_j0_s1 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 1 | 0 |
| E5 sopc_i2_j0_s2 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 0 | 0 |
| E5 sopc_i2_j0_s2 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 0 | 0 |
| E5 sopc_i2_j0_s2 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 0 | 0 |
| E5 sopc_i2_j3_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 1 | 0 |
| E5 sopc_i2_j3_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 1 | 0 |
| E5 sopc_i2_j3_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 1 | 0 |
| E5 sopc_i2_j3_s1 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 1 | 0 |
| E5 sopc_i2_j3_s1 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 1 | 0 |
| E5 sopc_i2_j3_s1 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 1 | 0 |
| E5 sopc_j0_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 8 | 0 |
| E5 sopc_j0_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 8 | 0 |
| E5 sopc_j0_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 8 | 0 |
| E5 sopc_j0_s1 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 6 | 0 |
| E5 sopc_j0_s1 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 6 | 0 |
| E5 sopc_j0_s1 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 6 | 0 |
| E5 sopc_j0_s2 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 6 | 0 |
| E5 sopc_j0_s2 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 6 | 0 |
| E5 sopc_j0_s2 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 6 | 0 |
| E5 sopc_noaux_i2_j0_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 0 | 0 |
| E5 sopc_noaux_i2_j0_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 0 | 0 |
| E5 sopc_noaux_i2_j0_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 0 | 0 |
| E5 sopc_noaux_i2_j0_s1 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 0 | 0 |
| E5 sopc_noaux_i2_j0_s1 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 0 | 0 |
| E5 sopc_noaux_i2_j0_s1 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 0 | 0 |
| E5 sopc_shallow_i2_j0_s0 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 0 | 0 |
| E5 sopc_shallow_i2_j0_s0 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 0 | 0 |
| E5 sopc_shallow_i2_j0_s0 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 0 | 0 |
| E5 sopc_shallow_i2_j0_s1 | 1, 2, 3, 4 | 78 | 8 | 99 | 21 | 980 | 1 | 1 |
| E5 sopc_shallow_i2_j0_s1 | 1, 2, 3, 4 | 78 | 12 | 99 | 21 | 4,820 | 1 | 1 |
| E5 sopc_shallow_i2_j0_s1 | 1, 2, 3, 4 | 78 | 32 | 97 | 21 | 57,744 | 1 | 1 |

Source: `shared/eddy/*/runs/*/unseen_relations.json`.

## 4. E7: preregistered replication and the deeper-expressions test

Confirmatory. Five new seeds of `sopc_i2_j0` on new evaluation data, with predictions fixed in `shared/eddy/E7_replication/PREREGISTRATION.md` before any run and in `AMENDMENT_deeper.md` before any model was evaluated beyond depth 32. Probabilities are those the model gives the correct answer at CLS.

### 4.1 Replication, H1 to H3

| ID | Supported if | Runs meeting it | Verdict |
| --- | --- | --- | --- |
| H1 | every run at least 99% on Test E (chosen budget) and at depth 32 (2T), shallow_thr | 5 of 5 | supported |
| H2 | every run: Test E shallow_thr minus shallow_soft at least 50 points | 5 of 5 | supported |
| H3 | every run: thresholded table under the shallow prior equals the parse rule (210 of 210) and operator tables equal arithmetic mod 7 (147 of 147) | 5 of 5 | supported |

Source: `shared/eddy/E7_replication/analysis/verdicts.json`.

| Run | Test E, shallow_thr | Depth 32, shallow_thr | Test E, shallow_soft | Test E, as trained (base) | Table entries that differ from the parse rule | Operator-table cells that differ from arithmetic |
| --- | --- | --- | --- | --- | --- | --- |
| sopc_i2_j0_s3 | 100.0 | 100.0 | 19.4 | 11.9 | 0 | 0 |
| sopc_i2_j0_s4 | 100.0 | 100.0 | 16.9 | 11.3 | 0 | 0 |
| sopc_i2_j0_s5 | 100.0 | 100.0 | 19.0 | 11.7 | 0 | 0 |
| sopc_i2_j0_s6 | 100.0 | 100.0 | 22.2 | 11.1 | 0 | 0 |
| sopc_i2_j0_s7 | 100.0 | 100.0 | 21.4 | 11.1 | 0 | 0 |

Source: `shared/eddy/E7_replication/analysis/verdicts.json`.

### 4.2 Deeper expressions, H4 to H6

Reading `shallow_thr` at 2T, with the operator tables as trained (soft) and with every table cell made one-hot on its largest entry (hard).

First attempt: the evaluations of sopc_i2_j0_s4 and sopc_i2_j0_s6 were stopped by the system for lack of memory while all five ran at once, and a missing run counts as a failure (H4 3 of 5, H5 3 of 5, H6 3 of 5; `shared/eddy/E7_replication/analysis/verdicts_deeper_first_attempt.json`). `PREREGISTRATION.md` allows one restart of a run stopped for a technical reason; both were restarted once, one at a time, with the same seed, script and settings. The verdicts below include them.

| ID | Supported if | Runs meeting it | Verdict |
| --- | --- | --- | --- |
| H4 | hardened tables: every run 100% at depths 64, 128 and 256, and the probability of the correct answer at least 0.99 for every expression at every depth | 5 of 5 | supported |
| H5 | tables as trained: in every run the mean probability of the correct answer falls from depth 16 to 64 to 256, and is below 0.5 at depth 256 | 5 of 5 | supported |
| H6 | tables as trained: in every run accuracy at depth 64 is at least 99% while the mean probability of the correct answer there is below 0.9 | 5 of 5 | supported |

Source: `shared/eddy/E7_replication/analysis/verdicts_deeper.json`.

Range over the 5 runs at each depth.

| Depth | Expressions per run | Most operators | Soft: mean probability | Soft: accuracy | Hard: accuracy | Hard: smallest probability |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 40 | 63 | 0.654 to 0.672 | 100.0 | 100.0 | 1.000 |
| 32 | 40 | 121 | 0.524 to 0.543 | 100.0 | 100.0 | 1.000 |
| 64 | 40 | 255 | 0.249 to 0.264 | 100.0 | 100.0 | 1.000 |
| 128 | 20 | 470 | 0.196 to 0.204 | 60.0 to 65.0 | 100.0 | 1.000 |
| 256 | 20 | 962 | 0.139 to 0.142 | 40.0 to 45.0 | 100.0 | 1.000 |

Source: `shared/eddy/E7_replication/runs/*/deep_shallow_thr_{soft,hard}.json`. A probability slightly above 1 is rounding in the product of one-hot tables.
