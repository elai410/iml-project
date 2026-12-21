# Context: the question, the task, the models, the protocol

Everything an agent or a reader needs to interpret the results. Design parameters are stated here;
results are not (they are in `FINDINGS.md`).

## 1. The question

Transformers trained on shallow nested expressions tend to fail on deeper ones. A recent diagnosis
on a similar task reports that the failures come from finding the operands, not from computing with
them (Guilhot, Blayney and Dong, 2026; see `REFERENCES.md` for its check status). This project asks
which kind of routing extrapolates.

**Hypothesis.** A model trained on nesting depths 1 to 4 extrapolates to deeper nesting when the part
that decides which value goes where depends only on relative nesting, and fails when that part
depends on absolute depth or on token distance.

**Why relative nesting.** Past depth 4, absolute depths are inputs the model never saw. The difference
in nesting level between an operator and its children is the same at every depth: 0 for a digit
child, +1 for an operator child.

**Eddy's design.** Split the model in two. A compiler reads the expression and writes a program: a few
attention maps over the input positions. An attention-free executor moves the real values along those
maps. The routing, and only the routing, then decides extrapolation, and the compiler's attention can
be given one routing structure or another.

## 2. The task

- **Expressions.** Full binary trees. Internal nodes hold +, - or x, leaves hold operands in Z_7, and
  all arithmetic is modulo 7. Depth is the number of operator levels on the longest root-to-leaf path;
  N is the number of operators.
- **Serialization.** Fully parenthesized infix, `( L op R )`, 4N + 1 tokens, after a CLS token at
  position 0. Example: `[CLS] ( ( 3 + 2 ) * 5 )` has depth 2 and answer (3 + 2) x 5 = 25 = 4 mod 7.
  Token ids: PAD, CLS, `(`, `)`, `+`, `-`, `*`, MASK, then the digits 0 to 6 (`lp/data.py`).
- **Nesting level** (the "given" counter): for token i, the number of `(` at or before i minus the
  number of `)` before i. An operator sits at the level of its own bracket pair.
- **Height** of an operator: the height of its subtree (1 when both children are digits).
- **Templates.** A template is a tree with its operators and no operand values; an operand set fills
  its leaves. Splits group expressions by template so that statistics can resample templates.
- **Operand samplers.** `uniform`: every leaf uniform in Z_7 (training, and Test D uniform).
  `noabs` ("no absorption"): no multiplication has a zero operand, so every operand changes the answer
  when it changes; values are drawn from the root down, so the answer is uniform given the root
  operator (every test split except D uniform).
- **Training data.** A sampler over depths 1 to 4 with at most 10 operators and uniform operands. The
  templates of the validation set and of Test A are held out of training. `scripts/export_data.py`
  writes the test sets and a fixed training stream to JSON-lines files for models outside this code.

## 3. Evaluation sets

`FINDINGS.md`, section 1, lists every split with its depths, operator range, sampler, shape and size,
counted by building it. Their roles:

| Sets | Role |
| --- | --- |
| `val` (depths 1 to 5) | choosing the checkpoint and the executor's step budget; nothing else |
| `A_in_range`, `B_longer`, `C_deeper`, `D_deeper_longer` (primary), `D_uniform`, `E_far`, `shape_left_chain`, `shape_right_chain`, `shape_complete` | test splits |
| `dev_d8`, `dev_d12` | exploratory design choices, so the test splits are not used for them; their own data seed |
| `far_d16`, `far_d24`, `far_d32` | exploratory checks far out; built with the dev splits' data seed, but each split's name enters its random stream, so no draw is shared |

## 4. Models

### 4.1 Two-stage models

- **Compiler.** A looped Transformer encoder (width 64, 4 heads) over the compiler's view of the
  expression. Pointer heads turn its states into Hp = 2 attention maps over the input: the program.
  With a static program (`--program static`), the maps are computed once and reused at every
  executor step.
- **What the compiler reads** (the arm): VIS, the true digits; ANCHOR, random digits drawn fresh for
  every operand set, unrelated to the executed ones; BLIND, operands masked.
- **Executor.** Attention-free. At each step every position updates its value state from the positions
  its program rows point to: v_t = u + MLP(u), with u = v~ + sum_h A_h v~ W_h, where v~ is the
  normalized state with the token embedding added again. It runs T = depth + 2 steps (or 2T). The
  answer is read at CLS. With `--exec_codes none` the compiler reaches the executor only through the
  maps; `--exec_codes compiler` also passes the compiler's state vectors.
- **ORACLE.** The executor given the true child pointers, no compiler: an upper bound on execution.

### 4.2 One-stage baselines

- **LOOP.** One Transformer block applied 2T times over the full expression (`--loop_mult 2`).
  `--family geometric` gives a Neural Data Router style baseline (nearest-match attention and a copy
  gate).
- **STD.** A standard Transformer encoder, 12 untied layers.

### 4.3 Routing structure (`--struct`, `--coord`)

- `none`: attention from content and relative position (T5-style buckets) only.
- `abs`: an embedding of each token's absolute nesting level added to its input.
- `rel`: the depth-relative bias. A learned table indexed by head, direction (key left of, at, or right
  of the query), the clamped level difference c_j - c_i (clamped to -3 ... +3) and the key's token type
  is added to every attention score. Adding a constant to every level changes nothing.
- `--coord given`: the level from bracket counts. `--coord learned`: a running sum of one learned
  increment per token type, which must discover counting.
- `--rand_pos M`: train and test with random increasing positions drawn from [0, M).

### 4.4 Pointer families

- **Softmax** pointers, with a distance penalty.
- **Nearest match** ("geometric"): each key j gets a match probability p_ij = sigmoid(score); the weight
  on key j is p_ij times the product of (1 - p_ik) over the keys k closer to i. A row may match
  nothing. No distance enters, so nothing grows with length.

### 4.5 Exploratory: structure-only programs and the circuit executor

`docs/FOLLOWUP_MODEL.md` describes this model in full: parts, training, test-time readings and checks.

- **Structure-only pointer** (SOP, `--arm sop`). The program is a lookup table indexed by head, the
  query's token type, the direction, the clamped level difference and the key's token type: 2 heads x 6
  query types x 3 directions x 8 difference bins (-3 ... +3 and one spare) x 6 key types (pad, CLS, `(`,
  `)`, operator, operand). There is no content path: the program cannot depend on values or on
  absolute positions. Nearest-match weights by default.
- **Starting value** (`--sop_init`): every entry starts there. At -2 (`i2` in run names), p =
  sigmoid(-2) is about 0.12, so a relation never met in training stays a non-match.
- **Shape priors** on the level-difference axis (`--sop_shape`, or at test time `scripts/evaluate.py
  --shape`); both only lower entries. `shallow`: moving to shallower keys never raises the match logit.
  `root`: the same, oriented by the CLS row, so it also fits a learned counter that counts with the
  opposite sign. `unimodal`: every slice falls away from its largest entry.
- **Nesting mask** (`--sop_mask deeper`, or `--mask deeper` at test time): operator rows never match a
  key at a shallower level. A hard version of the prior.
- **Discrete programs.** Threshold: each row takes the nearest key with p at least 1/2. Argmax: each
  row keeps its largest weight. At test time (`--disc`), or in training with straight-through
  gradients (`--sop_st`, or `--sop_st_after N` to switch at step N).
- **Circuit executor** (`--executor circuit`). Every position holds a distribution over Z_7. Operands
  hold their own value; brackets and padding the uniform distribution. At each step an operator
  combines the distributions its two heads bring through a learned table for its symbol,
  q(z) = sum over x, y of l(x) r(y) softmax_z W_op[x, y, z]; CLS averages its two heads; a row whose
  weights sum to s < 1 adds (1 - s) of the uniform distribution. The tables W (3 x 7 x 7 x 7) are the
  only executor parameters, so a wrong or blurred program cannot be compensated: only the true parse
  makes the loss small.
- A structure-only model with the circuit executor has a few thousand parameters (`n_params` in
  each set's `run_settings.csv`), against about 104,000 for E1's two-stage arms.

## 5. Training protocol

E1 (preregistered), every arm:

- AdamW, learning rate 1e-3, weight decay 0.01, 200 warm-up steps; batches of 8 templates x 8 operand
  sets (64 expressions).
- Depth curriculum: the next depth starts once training accuracy at the current depth passes 95%, or
  after 3,000 steps at a stage.
- Loss on the answer plus a loss on every subexpression's value (weight 1; `--aux_w 0` removes it).
  No arm is trained on the parse itself; ORACLE receives it as input.
- Step jitter 3: in training the executor runs 0 to 3 random extra steps.
- 20,000 updates or 90 minutes of training, whichever comes first; one CPU core per run.
- Checkpoint: best validation accuracy at depth 5, checked every 1,000 steps, ties broken at depth 4.

Exploratory sets: the same protocol with no step jitter unless a run is named `j3`, the dev splits
added, and other time caps (E2: 5 to 40 minutes; E3: 45; E4: 90; E5 and E6: 150). Each set's
`EXPERIMENT.md` and `run_settings.csv` give the exact options.

## 6. Evaluation protocol

- Every split at T and 2T executor steps, T = depth + 2. The budget is chosen per run on validation
  depth 5 (ties to T); test splits never choose anything.
- Answer accuracy (`acc`) is the main metric. Per-operator accuracy (`node_acc`) is the share of
  operators whose subexpression value is right. Chance is 1/7.
- Per-item answers (`per_item.csv.gz`) and per-operator values (`per_node.csv.gz`) are stored for every
  run, so every number can be recomputed without training.

## 7. Statistics

- Two-level bootstrap with 2,000 draws: test templates resampled once per draw and shared by every
  arm (paired over items), then each arm's seeds resampled; the statistic is the mean over seeds.
  Two-sided bootstrap p-values.
- P1 to P4 are Holm-adjusted together. S1 is an equivalence test: within 0.10 when the 90% interval
  lies inside (-0.10, 0.10).
- With one seed, an interval reflects template variation only.

## 8. Run names

| Part | Meaning |
| --- | --- |
| `anchor_`, `vis_`, `blind_` | the compiler's view (E1 names: `<view>_<structure>_<counter>`) |
| `_none`, `_abs`, `_rel` | routing structure |
| `_given`, `_learned` | nesting counter |
| `_codes` | the executor also receives the compiler's states |
| `_randpos` | random positions in training and testing |
| `sop` | structure-only pointer |
| `sopc` | structure-only pointer with the circuit executor |
| `sop_mlp` | structure-only pointer with the MLP executor |
| `visc`, `oraclec` | VIS or ORACLE with the circuit executor |
| `geo`, `soft` | nearest-match or softmax pointers |
| `circ`, `circuit` | circuit executor |
| `i2`, `init-1`, `init-2` | table starts at -2 or -1 |
| `shallow`, `deeper` | shape prior or nesting mask built into training |
| `st`, `after8k`, `argmax` | discrete programs straight-through; from step 8,000; argmax instead of threshold |
| `ft`, `ft5` | fine-tuned from another run (25 or 5 minutes) |
| `noaux` | no subexpression loss |
| `d12`, `d123` | trained on depths 1 to 2, or 1 to 3 |
| `pool25`, `pool100` | a fixed pool of 25 or 100 templates (8 operand sets each) |
| `j0`, `j3` | step jitter 0 or 3 |
| `s0`, `s1`, `s2` | seed |
| `__explore_r2b` | a Mac pilot of the exploratory round (E3) |

Test-time variants: `base` (as trained), `thr` (threshold), `arg` (argmax), `shallow_*` and `root_*`
(shape prior, then soft, threshold or argmax), `mask_*` (nesting mask, then soft, threshold or argmax).

## 9. Labels that look alike

Result sets are E1 to E6 (Eddy) and whatever IDs Helen gives hers. The preregistration mentions
earlier pilots named F1, F2, G1, G2, H1 and H2; they are not in `shared/` and are unrelated to any
set ID. Older planning labels in Eddy's private research journal are unrelated too.
