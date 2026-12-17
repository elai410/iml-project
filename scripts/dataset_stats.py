"""How much of a deep expression can change its answer?

For each condition and depth, on random expressions from the November sampler (one child
of every node has depth d - 1, the other a depth uniform in 0..d-1, no size bound):

  ignorable       share of operands that no value of theirs can change the answer
  deepest_dead    share of expressions in which no operand at the deepest level matters
  top4_random     accuracy of evaluating the top 4 operator levels exactly and replacing
                  every subtree below them with a uniform random value
  top4_mode       the same, but predicting the most frequent result over 64 such draws
  answer0         share of answers equal to 0
  majority        share of the most frequent answer

Usage: python scripts/dataset_stats.py --n 4000 --out dataset_stats.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lp import data as D  # noqa: E402


def leaf_levels(node, level=0):
    if node.is_leaf:
        yield level
    else:
        yield from leaf_levels(node.left, level + 1)
        yield from leaf_levels(node.right, level + 1)


def truncated_eval(node, p, rng, keep, level=0):
    """Exact above level `keep`; a subtree rooted at level `keep` becomes a random value."""
    if node.is_leaf:
        return node.value
    if level >= keep:
        return rng.randrange(p)
    a = truncated_eval(node.left, p, rng, keep, level + 1)
    b = truncated_eval(node.right, p, rng, keep, level + 1)
    return D.apply_op(node.op, a, b, p)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=4000)
    a.add_argument("--depths", default="1,2,3,4,5,6,7,8")
    a.add_argument("--draws", type=int, default=64)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="dataset_stats.csv")
    args = a.parse_args(argv)
    conditions = [("mod10_uniform", 10, "uniform"), ("mod7_uniform", 7, "uniform"), ("mod7_noabs", 7, "noabs")]
    rows = []
    for name, p, operands in conditions:
        for d in (int(x) for x in args.depths.split(",")):
            rng = random.Random(f"{name}|{d}|{args.seed}")
            ign = tot = dead = r_ok = m_ok = 0
            answers = Counter()
            n_ops = 0
            for _ in range(args.n):
                t = D.sample_november_shape(rng, d)
                (D.assign_noabs if operands == "noabs" else D.assign_uniform)(rng, t, p)
                y = D.evaluate(t, p)
                answers[y] += 1
                n_ops += t.n_ops()
                flags = D.ignorable_operands(t, p)
                levels = list(leaf_levels(t))
                ign += sum(flags)
                tot += len(flags)
                deepest = max(levels)
                dead += all(f for f, lv in zip(flags, levels) if lv == deepest)
                draws = [truncated_eval(t, p, rng, 4) for _ in range(args.draws)]
                r_ok += draws[0] == y
                m_ok += Counter(draws).most_common(1)[0][0] == y
            rows.append({"condition": name, "p": p, "depth": d, "n": args.n,
                         "mean_ops": round(n_ops / args.n, 2),
                         "ignorable": round(ign / tot, 4), "deepest_dead": round(dead / args.n, 4),
                         "top4_random": round(r_ok / args.n, 4), "top4_mode": round(m_ok / args.n, 4),
                         "answer0": round(answers[0] / args.n, 4),
                         "majority": round(answers.most_common(1)[0][1] / args.n, 4)})
            print(rows[-1], flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
