"""Write the task's data to plain files that any framework can read.

  python scripts/export_data.py --out data                 # test sets plus 1,000,000 training expressions

data/splits/<split>.jsonl  the evaluation sets of the overnight grid (default_splits(0.25),
                           data seed 1234, p = 7, infix), one expression per line
data/train.jsonl.gz        training expressions from the sampler the grid uses: depths 1 to 4,
                           at most 10 operators, uniform operands, never a template of the
                           validation set or Test A; written in blocks of 8 templates x 8
                           operand sets (the `group` field numbers the template in its block)

Each line is a JSON object:
  split, idx, group  where the expression sits (idx is its row in the split)
  depth, n_ops       nesting depth (a single operator has depth 1) and number of operators
  tokens             "[CLS]" first, then "(", ")", "+", "-", "*" and the digits "0" to "6"
  answer             the value of the whole expression mod 7
  ops                one entry per operator: pos (its token position), value (its
                     subexpression's value mod 7), height (1 for an operator whose children
                     are both digits), level (0 for the root), left and right (positions of
                     its children: a digit, or the child operator's token)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lp import data as D  # noqa: E402

NAMES = {D.PAD: "[PAD]", D.CLS: "[CLS]", D.LP: "(", D.RP: ")", D.ADD: "+", D.SUB: "-", D.MUL: "*", D.MASK: "[MASK]"}


def tok_str(t: int) -> str:
    return NAMES[t] if t < D.DIGIT0 else str(t - D.DIGIT0)


def record(ex, split, idx):
    return {"split": split, "idx": idx, "group": ex.group, "depth": ex.depth, "n_ops": ex.n_ops,
            "tokens": [tok_str(t) for t in ex.tokens], "answer": ex.answer,
            "ops": [{"pos": o, "value": v, "height": h, "level": lv, "left": lp, "right": rp}
                    for (o, v, h, lv, lp, rp) in ex.nodes]}


def eval_sets(scale: float, p: int, fmt: str, data_seed: int):
    specs = D.default_splits(scale)
    sets = {s.name: D.build_split(s, p, fmt, data_seed) for s in specs}
    exclude = set()
    for name in ("val", "A_in_range"):
        exclude |= D.heldout_templates(sets[name])
    return sets, frozenset(exclude)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", default="data")
    a.add_argument("--scale", type=float, default=0.25, help="0.25 is what the overnight grid evaluates on")
    a.add_argument("--train_n", type=int, default=1_000_000)
    a.add_argument("--train_seed", type=int, default=1)
    a.add_argument("--p", type=int, default=7)
    a.add_argument("--fmt", default="infix", choices=["infix", "postfix"])
    a.add_argument("--data_seed", type=int, default=1234)
    args = a.parse_args(argv)

    out = Path(args.out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    sets, exclude = eval_sets(args.scale, args.p, args.fmt, args.data_seed)
    for name, exs in sets.items():
        with open(out / "splits" / f"{name}.jsonl", "w") as f:
            for i, ex in enumerate(exs):
                f.write(json.dumps(record(ex, name, i)) + "\n")
        print(f"{name}: {len(exs)} expressions, depths {sorted({e.depth for e in exs})}, "
              f"longest {max(len(e.tokens) for e in exs)} tokens")
    if args.train_n > 0:
        sampler = D.TrainSampler(args.p, args.fmt, (1, 2, 3, 4), 10, "uniform", exclude, seed=args.train_seed)
        n = 0
        with gzip.open(out / "train.jsonl.gz", "wt") as f:
            while n < args.train_n:
                for ex in sampler.batch(8, 8):
                    if n >= args.train_n:
                        break
                    f.write(json.dumps(record(ex, "train", n)) + "\n")
                    n += 1
        print(f"train: {n} expressions -> {out / 'train.jsonl.gz'}")
    json.dump({"scale": args.scale, "p": args.p, "fmt": args.fmt, "data_seed": args.data_seed,
               "train_n": args.train_n, "train_seed": args.train_seed, "held_out_templates": len(exclude)},
              open(out / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
