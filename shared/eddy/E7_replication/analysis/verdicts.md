# Preregistered verdicts: sopc_i2_j0, 5 of 5 runs

| Hypothesis | Rule | Runs meeting it | Verdict |
| --- | --- | --- | --- |
| H1 | every run at least 99% on Test E (chosen budget) and at depth 32 (2T), shallow_thr | 5 of 5 | supported |
| H2 | every run: Test E shallow_thr minus shallow_soft at least 50 points | 5 of 5 | supported |
| H3 | every run: thresholded table under the shallow prior equals the parse rule (210 of 210) and operator tables equal arithmetic mod 7 (147 of 147) | 5 of 5 | supported |

Per run (accuracy as a fraction):

| run           |   E_shallow_thr |   d32_shallow_thr |   E_shallow_soft |   table_entries_differ |   operator_cells_wrong |   A_shallow_thr |   D_shallow_thr |   E_mask_thr |   E_base |   train_acc_d4 | H1   | H2   | H3   |
|:--------------|----------------:|------------------:|-----------------:|-----------------------:|-----------------------:|----------------:|----------------:|-------------:|---------:|---------------:|:-----|:-----|:-----|
| sopc_i2_j0_s3 |          1.0000 |            1.0000 |           0.1935 |                      0 |                      0 |          1.0000 |          1.0000 |       1.0000 |   0.1190 |         1.0000 | True | True | True |
| sopc_i2_j0_s4 |          1.0000 |            1.0000 |           0.1694 |                      0 |                      0 |          1.0000 |          1.0000 |       1.0000 |   0.1129 |         1.0000 | True | True | True |
| sopc_i2_j0_s5 |          1.0000 |            1.0000 |           0.1895 |                      0 |                      0 |          1.0000 |          1.0000 |       1.0000 |   0.1169 |         1.0000 | True | True | True |
| sopc_i2_j0_s6 |          1.0000 |            1.0000 |           0.2218 |                      0 |                      0 |          1.0000 |          1.0000 |       1.0000 |   0.1109 |         1.0000 | True | True | True |
| sopc_i2_j0_s7 |          1.0000 |            1.0000 |           0.2137 |                      0 |                      0 |          1.0000 |          1.0000 |       1.0000 |   0.1109 |         1.0000 | True | True | True |
