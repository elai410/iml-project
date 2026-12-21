# The follow-up model (E5 to E7): architecture and test-time readings

This is the model behind the exploratory sets E5 and E6 and the preregistered replication E7. It keeps
E1's two-stage idea (a program says where each operator's operands are; an executor moves values
along it) but makes every part as rigid as possible. Code: `lp/models.py` (`StructPointer`,
`StructBias`, `CircuitExecutor`, `TwoStage` with `arm="sop"`, `executor="circuit"`). Results:
`docs/FINDINGS.md` sections 3 and 4, `docs/CLAIMS.md` X1 to X6 and R1 to R3.

## 1. What changed from E1

| Part | E1 two-stage arms | Follow-up model |
| --- | --- | --- |
| Program | a looped Transformer compiler reads the tokens and writes 2 attention maps | a lookup table over token types and nesting levels writes the 2 maps; no content path, no compiler network |
| What the program can depend on | token content (true, random or masked digits) and positions | only token types, direction and the difference in nesting level |
| Executor | attention-free MLP executor on vector states | circuit executor on probability distributions over Z_7, with one learned table per operator |
| Routing at test time | soft maps as trained | soft, or read exactly (threshold), with or without a prior |
| Parameters | about 104,000 | 2,757 (1,728 table entries for the program, 1,029 for the operator tables) |

## 2. The program: structure-only pointer (`--arm sop`)

**Nesting level.** Each token gets a level c from the bracket count (`--coord given`; the main
configuration), or from a learned running sum of one increment per token type (`--coord learned`,
the learned-counter runs).

**Table.** For each of the 2 heads, a logit is stored for every combination of

- the query's token type (6 types: pad, CLS, `(`, `)`, operator, digit),
- the direction (key left of, at, or right of the query),
- the level difference c_key - c_query, clamped to -3 ... +3 (8 bins with one spare),
- the key's token type (6 types).

That is 2 x 6 x 3 x 8 x 6 = 1,728 entries. Because only differences of levels enter, shifting every
level by a constant changes nothing, so the same table applies at any depth.

**Starting value.** Every entry starts at `--sop_init` = -2 (`i2` in run names): match probability
sigmoid(-2), about 0.12, so a relation that training never reaches stays a non-match.

**Nearest-match weights.** Key j gets match probability p_ij = sigmoid(table entry). The weight on key
j is p_ij times the product of (1 - p_ik) over the keys k closer to the query than j: the nearest key
that matches wins. A row may match nothing. No distance term enters, so nothing grows with length.

Head 0 is meant to find an operator's left operand and head 1 its right operand (the rule check
allows the two to be swapped).

## 3. The executor: circuit executor (`--executor circuit`)

- Every position holds a distribution over the 7 values. Digits start as one-hot on their value;
  brackets and padding as uniform.
- At each step, an operator at position i takes l = what head 0 brings and r = what head 1 brings,
  and outputs q_i(z) = sum over x, y of l(x) r(y) softmax_z W_op[x, y, z], with one table W_op
  (7 x 7 x 7) for each of +, -, x.
- A program row whose weights sum to s < 1 adds (1 - s) of the uniform distribution, so a row that
  matches nothing brings no information.
- CLS takes the average of what its two heads bring; the answer is the distribution at CLS.
- It runs T = depth + 2 steps (or 2T).

The operator tables are the executor's only parameters. It cannot compensate for a wrong or blurred
program: only the true parse makes the loss small.

## 4. Training

The same data and protocol as E1 except where noted (`run_settings.csv` of each set has every run's
command). Main configuration (`sopc_i2_j0`):

- depths 1 to 4, at most 10 operators, depth curriculum (next depth after 95% training accuracy or
  3,000 steps), up to 20,000 updates or 150 minutes;
- AdamW, learning rate 0.001, weight decay 0.01, batches of 64 expressions (8 templates x 8 operand sets);
- loss on the final answer plus the value of every subexpression (`--aux_w 1`; the `noaux` runs drop
  it);
- no random extra executor steps (`--jitter 0`, `j0`; the `j3` runs keep E1's jitter of 3);
- shape prior and mask off during training: they are applied at test time.

## 5. Test-time readings (the variants)

`scripts/evaluate.py` and `scripts/train_then_eval.py --post` evaluate one trained model under
several readings, without retraining. Names as in the results:

| Variant | Prior on the table | Routing |
| --- | --- | --- |
| `base` | none | soft (as trained) |
| `thr` | none | threshold: each row takes the nearest key with p at least 1/2 |
| `shallow_soft` | shallow | soft |
| `shallow_thr` | shallow | threshold (the main reading) |
| `mask_thr` | nesting mask | threshold |
| `root_thr` | root | threshold (for learned counters) |
| `shallow_arg` | shallow | argmax: each row keeps its largest weight |

- **Shallow prior.** Along the level-difference axis, moving to a shallower key never raises the match
  logit. It only lowers entries, and it settles the relations that training at depths 1 to 4 never
  shows (21 relations at depth 8, none added at depths 12 or 32; `scripts/unseen_relations.py`).
- **Root prior.** The same, with its direction read from the CLS row, so it also fits a learned
  counter that counts with the opposite sign.
- **Nesting mask.** Operator rows never match a key at a shallower level: a hard version of the prior.
- **Hardened tables** (`scripts/harden_tables.py`, and `--tables hard` in `scripts/eval_deep.py`):
  each operator-table cell is replaced by a one-hot distribution on its own largest entry, which
  removes the small error each soft step adds.

## 6. Checks on what the model learned

- **Rule check** (`scripts/read_rule.py`): the table is thresholded at 1/2 for the rows the executor
  reads (operators and CLS) and compared with the parse rule of fully parenthesized infix: an
  operator's left head matches a digit at its own level or an operator one level deeper, on its left;
  its right head the same on its right; CLS matches an operator one level deeper on its right. That is
  210 entries. The operator tables are compared with arithmetic modulo 7 (147 cells: 3 operators x 7
  x 7 inputs).
- **Unseen relations** (`scripts/unseen_relations.py`): which relations the correct program meets at
  each depth, and which of them training never meets.
- **Deep test** (`scripts/eval_deep.py`, E7's amendment): depths 16 to 256 with soft and hardened
  tables; reports accuracy and the probability the model puts on the correct answer.

## 7. Run names

`sopc` = structure-only program with the circuit executor; `i2` = start value -2; `j0` / `j3` = step
jitter; `noaux` = no subexpression loss; `shallow` / `deeper` = prior or mask applied in training;
`learned` = learned counter; `sop_mlp` = the same program with E1's MLP executor; `visc`, `oraclec` =
E1's VIS compiler or the true parse with the circuit executor. `docs/CONTEXT.md` section 8 lists all
run names.
