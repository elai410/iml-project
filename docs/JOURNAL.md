# Shared research journal

Newest first. An entry says when (date and ET time), who (person, and the agent if one did the
work), what was done, what came out with the file that holds it, and what is open. Numbers belong in
files; an entry points to them. Eddy's fuller private journal is the source of the early entries.

---

### 2026-12-20, 21:58 ET: Writeup covers both experiments, Helen's first (Eddy; Claude did the work)

- Eddy, 21:53: "I thought HSST was our experiment." So the run he named is E1 (D-35 confirmed); HSTT is a
  model from Helen's earlier work and was not run in this project. Eddy's model is the two-stage compiler
  and executor.
- Eddy, 21:53: the writeup covers both experiments, with Helen's prioritized (D-37). The fact sheet for
  the main text was reordered so her experiment leads each section; `CLAUDE.md` says so for both sides'
  agents.
- Open: whether the breakdown of Helen's accuracy by bracket depth may be used (her agreement needed);
  which exploratory results, if any, go in.

### 2026-12-20, 21:45 ET: Writeup materials cover E1 and Helen's runs; numbers checked (Eddy; Claude did the work)

- "The run from last night" read as E1, which ran overnight from 00:17 ET on 20 December (D-35, proposed).
  Helen's repository has STT results and no HSTT results; Eddy was asked whether "HSTT" meant STT.
- Helen's results recomputed from her result files (`results/arith*/*.json` in her repository): token and
  whole-value accuracy by length match her README. Two statements in an earlier message to Eddy were
  corrected: on + and - only, STT leads plain recurrence up to length 127 and ties at 255; STT's lead over
  her Transformer with multiplication at length 255 is 24.7 points.
- A fact sheet for the main text, in article-style prose, was prepared for Eddy as reference notes outside
  this repository; it covers E1 and Helen's runs only (`docs/AI_USE.md` updated).
- Open: HSTT; whether the breakdown of Helen's accuracy by bracket depth may be used (her agreement
  needed); which exploratory results, if any, go in.

### 2026-12-20, 21:36 ET: E5 complete; writeup scope; Helen's repository (Eddy; Claude did the work)

- E5 finished (all 21 runs) by about 20:40 ET; copied from the Mac with paths rewritten, logs, the
  runner's archive and per-variant per-operator files left out; `analysis/` replaces `analysis_partial/`.
  Rule checks rerun with the head-order check.
- ORACLE with the circuit executor: its operator tables are right in every cell but soft; hardened at test
  time with `scripts/harden_tables.py` (new), it answers every expression of Test D, Test E and the
  complete trees. One seed; exploratory (`docs/CLAIMS.md` P-8).
- Eddy, 21:31: the writeup focuses on the run he named; exploratory results go in only if meaningful and
  after he confirms them (D-34). Eddy, 21:32: Helen's runs, in github.com/SavagePancake/stt-nested-arithmetic,
  will be in the writeup; read as data: STT, Transformer, recurrence only, LSTM on mod-5 nested
  arithmetic, length generalization; no HSTT results there.
- Open: which run the writeup centres on.

### 2026-12-20, 20:50 ET: Shared repository set up (Eddy; Claude did the work)

Eddy asked for a repository that he, Helen and their agents can all pull from to write the paper, with
every result annotated and context for Helen's agents, who may change anything (D-33).

- Results E1 to E6 copied from Eddy's Mac and the cloud workspace into `shared/eddy/`, each with
  `set.json`, `EXPERIMENT.md`, a generated `run_settings.csv` (every run's command rebuilt from its
  config) and `MANIFEST.sha256`. Logs and absolute paths left out; every file was scanned for paths
  and account names.
- New scripts: `scripts/index_results.py` (the index), `scripts/findings.py` (`docs/FINDINGS.md`, every
  number read from files), `scripts/dev_checks.py` (E2's test-time variants on validation, dev and far
  splits, recomputed from the saved models).
- `scripts/analyze_explore.py` run on the finished E5 runs: `shared/eddy/E5_exploratory_grid/analysis_partial/`.
- Documents: `CLAUDE.md`, `docs/` (context, experiments, findings, claims, decisions, status, paper,
  AI use, references), `shared/helen/` with a template.
- `scripts/read_rule.py` now tries both head orders: two seeds (`sopc_i2_j0_s1`, `sopc_i2_d123_j0_s1`) use
  the second head for the left child, with the subtraction table transposed to match, which the old check
  reported as differences. All rule checks were rerun.
- `.gitignore` anchored to the repository root, so run folders and model files under `shared/` are tracked.
- Every commit in the history checked: author and committer are Edward Lai, with no co-author lines.
- Open: E5's ablations still running on the Mac; E5's full analysis, rule checks and far-depth
  evaluation come in the morning.

### 2026-12-20, evening: E5 and E6 started (Eddy's Mac)

E5, the exploratory grid of D-31, and E6, the training-depth grid, started on the Mac. E6 finished in
the evening and was analysed (`shared/eddy/E6_training_depth_grid/analysis/`).

### 2026-12-20, 15:13 to 18:30 ET: Exploratory round (Eddy's direction; Claude ran it)

Eddy asked for many tests and architectures, iteration, and abandoning dead ends (D-28). Pilots in the
cloud (E2) and on the Mac (E3, E4), chosen on validation and dev splits (D-29). Outcome: the
configuration of D-30, structure-only programs with the circuit executor, a table that starts at "no
match", and a monotone prior or a nesting mask, read as threshold programs.

### 2026-12-20, morning: E1 finished and analysed

All runs of the preregistered grid finished. Confirmatory analysis, sensitivity analysis (runs that
trained), exploratory diagnostics and figures: `shared/eddy/E1_preregistered_grid/analysis/` and
`figures/`. Verdicts: `docs/FINDINGS.md` section 2. A first framing was proposed (D-26).

### 2026-12-20, 00:10 to 00:17 ET: Preregistration frozen; E1 started

`PREREGISTRATION.md` committed (`899ff00`); budgets and seed tiers revised before any confirmatory
run (`9edaa33`); E1 started on the Mac, four runs at a time. A protocol note for a second design was written for
Helen (`docs/EXPERIMENTS.md`, last section).

### 2026-12-16 to 19: Design, code and pilots

Project start from Eddy's proposal; literature survey; design (D-1 to D-20 in Eddy's journal); the
data generator, models, training script and tests (`ae845cc`, 17 December); pilots that shaped the
budget and the curriculum (listed in `PREREGISTRATION.md`, not in `shared/`).
