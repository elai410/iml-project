# The writeup

## Requirements

- Due **Monday 21 December 2026 at 5:30pm ET**, a hard deadline.
- **Main text at most 3 pages**, with seven sections: project title, group members, problem
  statement, data used, methods and approach, results and conclusions, statement on AI use.
- **No AI may be used to write the main text.** A supplement of any length is allowed, with no
  restriction on AI.
- Groups of up to three people.

## What goes in

- Eddy, 20 December 21:53: the writeup covers both experiments, with Helen's prioritized: her
  experiment leads each section and E1 follows (D-37). Her repository:
  github.com/SavagePancake/stt-nested-arithmetic.
- Eddy's side is E1, the preregistered grid that ran overnight (D-35, confirmed 21:53). Results from the
  exploratory round go in only if they are meaningful and only after Eddy confirms each one (21:31).
  Everything else stays stored here, out of the writeup.

## Who writes what

- Main text: Eddy and Helen, without AI.
- Supplement: anyone, and AI may help. Material that exists now: the full tables (`FINDINGS.md`), the
  methods in detail (`CONTEXT.md`), the preregistration (`PREREGISTRATION.md`), the set write-ups
  (`shared/*/*/EXPERIMENT.md`), the figures, and the reproduction commands (`README.md`).

## Where the facts for each section are

| Section | What it needs | Where it is |
| --- | --- | --- |
| Project title | the working title is "Learning Latent Programs for Depth Generalization in Transformers"; yours to change | |
| Group members | Eddy Lai, Helen | |
| Problem statement | the question, why it is open, the hypothesis | `CONTEXT.md` section 1 |
| Data used | synthetic data from `lp/data.py`: the task, the samplers, the training distribution, every split with its size; no external dataset | `CONTEXT.md` sections 2 and 3, `FINDINGS.md` section 1 |
| Methods and approach | the models, routing structures, training and evaluation protocol, statistics; the preregistration; the exploratory round and how its choices were made; Helen's design | `CONTEXT.md` sections 4 to 7, `EXPERIMENTS.md`, `PREREGISTRATION.md`, `shared/helen/` |
| Results and conclusions | confirmatory verdicts first, then exploratory results labelled as such; what they support and their limits | `FINDINGS.md`, `CLAIMS.md` |
| Statement on AI use | what AI did on each side | `AI_USE.md` |

## Figures

| Figure | Shows | Made by |
| --- | --- | --- |
| `shared/eddy/E1_preregistered_grid/figures/fig_depth.png` | E1 answer accuracy against nesting depth, per arm | `scripts/figures.py` |
| `shared/eddy/E1_preregistered_grid/figures/fig_contrasts.png` | E1 contrasts with intervals and verdicts | `scripts/figures.py` |
| `shared/eddy/E1_preregistered_grid/figures/fig_mechanism.png` | E1 per-operator accuracy by subtree height at depths 12 and 16, and the executor step sweep | `scripts/figures.py` |
| `shared/eddy/E5_exploratory_grid/figures/fig_explore_depth.png` | E5 answer accuracy against nesting depth for six exploratory configurations, mean over seeds with the seeds' range (exploratory: for the supplement only if Eddy includes the exploration) | `scripts/fig_explore.py` |
| not drawn yet | exploratory configurations, accuracy against depth up to 32 | `scripts/fig_explore.py` |

These figures were made by code an AI wrote. Whether such figures may appear in the main text, or
only in the supplement, is a question for Eddy and Helen under the course's AI rule.

## Open questions to settle together

- The framing. A proposed framing from E1 alone is decision D-26 in `DECISIONS.md`; the exploratory
  results and Helen's results may change it.
- How much of the exploratory round goes in the main text, and how it is labelled.
- Whether AI-made figures go in the main text.
- Whether the course name may appear in this public repository (it does not now).
