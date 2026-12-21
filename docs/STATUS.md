# Status

Updated Sunday 20 December 2026, 20:50 ET. Keep this page short and current; history goes in
`JOURNAL.md`.

## Where the results stand

| Set | State | Analysis |
| --- | --- | --- |
| E1, preregistered grid | complete | confirmatory and sensitivity analyses, diagnostics, figures |
| E2, cloud pilots | complete | `dev_checks.csv`, rule checks, unseen relations |
| E3, Mac pilots | complete | per-run summaries |
| E4, reference runs without jitter | complete | per-run summaries |
| E5, exploratory grid | running on Eddy's Mac: the ablations `visc`, `sop_mlp_i2` and `oraclec` are unfinished | `analysis_partial/` on the finished runs |
| E6, training-depth grid | complete | `analysis/` |
| Helen's sets | not in the repository yet | |

## Before the deadline (Monday 21 December, 5:30pm ET)

- [ ] E5 finishes; its full analysis, rule checks (`scripts/read_rule.py`) and far-depth evaluation
  (`scripts/eval_far.py`) are added, and `analysis_partial/` is replaced. (Eddy's side, Monday
  morning.)
- [ ] The exploratory figure (`scripts/fig_explore.py`). (Eddy's side.)
- [ ] Helen's results in `shared/helen/`, with how her protocol differs. (Helen.)
- [ ] Decide the framing (D-26 is a proposal from E1 alone) and what goes in the main text versus the
  supplement. (Eddy and Helen.)
- [ ] Write the main text, without AI. (Eddy and Helen.)
- [ ] Statement on AI use, from `AI_USE.md`. (Eddy and Helen.)
- [ ] Assemble the supplement. (Either side; AI may help.)
- [ ] Final check: page count, the seven sections, names, the AI statement, the repository link,
  submitted before 5:30pm ET.
