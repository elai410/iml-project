# Notes for AI agents in this repository

Eddy Lai and Helen are co-researchers on this project, and each works with AI agents. This file
gives an agent the context both of them need: what the project is, what has been run and how,
where every result lives, and what the writeup requires. Helen and her agents have the same say
over this repository as Eddy: change the code, the documents, the layout or this file whenever it
helps the research. What follows describes how things stand and how Eddy's side has worked; it is
not a set of restrictions.

## The project

Two experiments on nested arithmetic ask whether a way to track where a model is in the nesting lets
it compute correctly beyond its training range. Helen's experiment, which the writeup puts first
(github.com/SavagePancake/stt-nested-arithmetic), compares a Transformer with a running state (STT)
with a plain Transformer, a recurrence-only model and an LSTM, trained on 31-token expressions modulo 5
and tested up to 255 tokens. Eddy's experiment asks whether a model that learns its own program
extrapolates from shallow to deep nesting: fully parenthesized arithmetic modulo 7, trained on nesting
depths 1 to 4 and tested on depths 5 to 16 (and, in exploratory checks, up to 32). Its hypothesis: a
model extrapolates when the part that decides which value goes where depends only on relative nesting
(the difference in nesting level between tokens), and fails when it depends on absolute depth or on
token distance. Eddy tests this with two-stage models (a compiler writes attention maps, an
attention-free executor follows them) and looped Transformers. Details: Helen's README for her side,
`docs/CONTEXT.md` for Eddy's.

## Where things are

| Read | For |
| --- | --- |
| `docs/STATUS.md` | where everything stands right now, and what is left before the deadline |
| `docs/CONTEXT.md` | background, task, data and splits, models, training and evaluation protocol, terms and run names |
| `docs/EXPERIMENTS.md` | every result set, what it tested, how the sets differ, and how Eddy's and Helen's protocols compare |
| `docs/FINDINGS.md` | the numbers, generated from the files by `scripts/findings.py` |
| `docs/CLAIMS.md` | what the numbers support, how strongly, and the caveats |
| `docs/JOURNAL.md`, `docs/DECISIONS.md` | what happened and why, newest first |
| `docs/PAPER.md` | the writeup's requirements and a map from each required section to the facts |
| `docs/AI_USE.md` | a record of how AI was used, for the writeup's statement on AI use |
| `docs/REFERENCES.md` | related work, with what has and has not been checked |
| `docs/RELATED_WORK.md` | where the results sit in the 2026 literature, with checked references |
| `docs/ANALYSIS.md` | a paper-style analysis and interpretation of E1, E5 to E7 for the supplement, written by `scripts/write_analysis.py` |
| `shared/README.md` | the result folders and their file formats |
| `PREREGISTRATION.md` | the confirmatory design of E1, frozen before it ran |

## Facts worth knowing before you act

- **The writeup.** Due Monday 21 December 2026 at 5:30pm ET. Main text at most 3 pages, with these
  sections: project title, group members, problem statement, data used, methods and approach, results
  and conclusions, statement on AI use. The course allows AI-written text in the main text as long as the
  statement on AI use says so (Eddy, 21 December 08:21). At Eddy's request Claude drafted all seven
  sections; Eddy and Helen review and edit that draft. A supplement of any length is allowed, with no
  restriction on AI. `docs/PAPER.md` has the details.
- **What the writeup covers.** Both experiments. Since 21 December (Eddy, just after 08:21) Eddy's
  two-stage model (E1) leads each section and Helen's State-Tracking Transformer runs follow (D-43); the
  exploratory result (E5) and its preregistered replication (E7) go in as a labelled exploratory third
  part (D-44). Other exploratory results, such as the learned counter (X6), stay out unless Eddy
  confirms them. Eddy's model is the two-stage compiler and executor; HSTT is a model from Helen's
  earlier work and was not run in this project.
- **Public repository.** Anyone can read it. Logs and absolute paths can reveal account names and
  folders, so Eddy's side leaves them out (training curves are in each run's `log.csv`).
- **E1 is preregistered.** Its confirmatory verdicts come from the analysis fixed in
  `PREREGISTRATION.md`. New analyses of E1 are welcome; labelling them exploratory keeps the
  confirmatory numbers meaning what they meant.
- **Numbers come from files.** `docs/FINDINGS.md` and every table on Eddy's side are computed from
  the stored per-item results. When a note and a file disagree, the file is right.
- **Test splits have been read.** E1 read them for the preregistered arms; E3, E4, E5 and E6 read
  them for exploratory designs. The dev splits (depths 8 and 12, their own seed) exist so that new
  design choices can be made without the test splits.

## How Eddy's side has worked (adopt, adapt or replace)

- **Result sets.** One folder per set: `shared/<person>/<ID>_<name>/` with `set.json` (machine
  readable), `EXPERIMENT.md` (what was run, why, on what data, with which code, which splits were
  read, and how to reproduce it), `runs/` (one folder per run, per-item results kept) and
  `analysis/`. `python scripts/index_results.py` writes each set's `run_settings.csv` (every run's
  options and command), `MANIFEST.sha256`, and `shared/RESULTS_INDEX.csv` across all sets.
- **Labels.** Every set says whether it is confirmatory or exploratory and which splits it read.
- **Paper numbers.** Generated by scripts (`scripts/findings.py`, `scripts/analyze.py`,
  `scripts/analyze_explore.py`), not typed by hand.
- **Journal.** Dated entries in `docs/JOURNAL.md`, newest first, naming who did what (the person, and
  the agent if one did it).
- **Commits.** Eddy's commits are authored as Edward Lai, with no AI co-author line. Helen sets her
  own convention.
- **Git.** Eddy's side pulls before starting and pushes small commits to `main`. Branches are fine
  too.

## Helen's experiments

Helen's design differs from Eddy's in ways only she can state. Her space is `shared/helen/`, with a
template for describing a result set. `docs/EXPERIMENTS.md` has a comparison table of the two
protocols with her column open. Writing exactly what differs (data, training budget, model size,
selection rule, evaluation) is what lets the paper say which comparisons are like for like. Her
predictions can also be scored by Eddy's pipeline (`scripts/score_predictions.py`, then
`scripts/analyze.py`) so that both designs appear in one table; `shared/helen/README.md` shows how.

## Things that help both sides

- After adding or changing results, run `python scripts/index_results.py` and
  `python scripts/findings.py`, and add a journal entry.
- When a change affects something the other side relies on (a script's output, a split, what a file
  means), say so in the journal.
- Check with your person before deleting the other side's results.

## Setup

```
pip install torch numpy pandas matplotlib tabulate pytest
python -m pytest -q                       # on a CPU, no GPU or data needed (about 2 minutes)
python scripts/index_results.py --check   # are the generated tables up to date?
python scripts/findings.py                # regenerate docs/FINDINGS.md
```
