# Status

Updated Monday 21 December 2026, 08:34 ET. Keep this page short and current; history goes in
`JOURNAL.md`.

## Where the results stand

| Set | State | Analysis |
| --- | --- | --- |
| E1, preregistered grid | complete | confirmatory and sensitivity analyses, diagnostics, figures |
| E2, cloud pilots | complete | `dev_checks.csv`, rule checks, unseen relations |
| E3, Mac pilots | complete | per-run summaries |
| E4, reference runs without jitter | complete | per-run summaries |
| E5, exploratory grid | complete (all 21 runs) | `analysis/`, rule checks, far depths, ORACLE's hardened tables, unseen relations, learned-counter runs under the root-oriented prior, `figures/fig_explore_depth.png` |
| E6, training-depth grid | complete | `analysis/` |
| E7, preregistered replication | complete: H1 to H6 each supported, 5 of 5 | `analysis/` (verdicts), `docs/FINDINGS.md` section 4 |
| Helen's runs | her repository github.com/SavagePancake/stt-nested-arithmetic (STT, Transformer, recurrence only, LSTM; mod 5, length generalization); not yet in `shared/helen/` | her README and run files |

## Before the deadline (Monday 21 December, 5:30pm ET)

- [x] E5 finished; full analysis, rule checks and far depths added (20 December evening).
- [x] E7, the preregistered replication of the exploratory result, with the deeper-expressions
  amendment: complete, every prediction supported in 5 of 5 runs (21 December, 00:46 ET).
- [x] Related work: `docs/RELATED_WORK.md` (21 December, 00:36 ET).
- [x] Paper-style analysis and interpretation for the supplement: `docs/ANALYSIS.md` (21 December).
- [x] Writeup scope (Eddy, 21:31 and 21:53): both experiments, Helen's prioritized (D-37); Eddy's side
  is E1, the overnight grid (D-35). Exploratory results go in only if meaningful and only after Eddy
  confirms them.
- [x] The exploratory figure: `shared/eddy/E5_exploratory_grid/figures/fig_explore_depth.png`
  (`scripts/fig_explore.py`, 21 December, 06:35 ET). For the supplement only if Eddy includes the exploration.
- [x] Morning check (21 December, 06:30 ET): learned-counter runs under the root-oriented prior (one of
  two runs exact, `docs/CLAIMS.md` X6) and unseen relations for E5.
- [ ] Helen's results in `shared/helen/`, with how her protocol differs. (Helen.)
- [x] What goes in the main text and in what order: Eddy's two-stage model first, Helen's runs second,
  then E5 and E7 as a labelled exploratory part (D-43, D-44; Eddy, 21 December).
- [x] Main text, all seven sections, drafted with AI at Eddy's request (21 December, D-42), kept outside
  this repository; its statement on AI use is drafted from `AI_USE.md`.
- [ ] Review and edit the draft, add the state-tracking citation, confirm Helen's part of the AI
  statement, and check the page count. (Eddy and Helen.)
- [ ] Assemble the supplement. (Either side; AI may help.)
- [ ] Final check: page count, the seven sections, names, the AI statement, the repository link,
  submitted before 5:30pm ET.
