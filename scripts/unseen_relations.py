"""Which relations does the correct program meet out of range that it never meets in training?

  python scripts/unseen_relations.py --run runs/explore_night/sopc_i2_j0_s0 [--depths 8,12,32]

Follows the true parse with nearest-match scanning (offsets -1, +1, -2, +2, ...): every key a
row (operators and CLS, both heads) must reject before it reaches its true child is counted
under its relation (head, query type, direction, clamped depth difference, key type). The
training count uses expressions from the training sampler (the run's own depths and size
limit, a fixed seed); the test counts use dev-style splits at the given depths (seed
data_seed + 7919). For every relation met at a test depth but never in training, reports the
run's match probability with and without the shallow prior. Writes unseen_relations.json in
the run folder. Exploratory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from argparse import Namespace
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402

TYPES = ["pad", "CLS", "(", ")", "op", "num"]


def consulted(exs, structure, p, fmt, bs=32, K=3) -> Counter:
    cnt = Counter()
    for s in range(0, len(exs), bs):
        b = D.collate(exs[s:s + bs], p)
        types, c = structure(b["tok_exec"])
        rows = (b["aux_target"] >= 0)
        rows[:, 0] = True
        L = types.shape[1]
        for h, ptr in ((0, b["ptr_left"]), (1, b["ptr_right"])):
            for bi, i in rows.nonzero().tolist():
                j = int(ptr[bi, i])
                dj = abs(j - i)
                for k in range(max(0, i - dj), min(L, i + dj + 1)):
                    if k == i or k == j or int(types[bi, k]) == 0:
                        continue
                    if abs(k - i) == dj and k > i:
                        continue                     # on a tie the left key comes first
                    dc = int(max(-K, min(K, int(c[bi, k] - c[bi, i]))))
                    cnt[(h, TYPES[int(types[bi, i])], "L" if k < i else "R", dc, TYPES[int(types[bi, k])])] += 1
    return cnt


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True, nargs="+")
    a.add_argument("--depths", default="8,12,32")
    a.add_argument("--n_train_batches", type=int, default=32)
    o = a.parse_args()
    for run in o.run:
        args = Namespace(**json.load(open(os.path.join(run, "config.json"))))
        model = train.model_from_args(args)
        model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=True))
        depths_train = tuple(int(x) for x in args.train_depths.split(","))
        sampler = D.TrainSampler(args.p, args.fmt, depths_train, args.train_nmax, "uniform", frozenset(), seed=12345)
        train_exs = [e for _ in range(o.n_train_batches) for e in sampler.batch(8, 8)]
        with torch.no_grad():
            c_train = consulted(train_exs, model.structure, args.p, args.fmt)
            sb = model.pointers.sbias
            probs = {}
            for shape in ("none", "shallow"):
                sb.shape = shape
                probs[shape] = torch.sigmoid(sb.closed())
        TY = {n: i for i, n in enumerate(TYPES)}
        out = {"run": os.path.basename(os.path.normpath(run)), "train_depths": list(depths_train),
               "train_expressions": len(train_exs), "train_relations": len(c_train), "depths": {}}
        for d in (int(x) for x in o.depths.split(",")):
            spec = D.SplitSpec(f"rel_d{d}", (d,), d, 4 * d, "noabs", templates_per_depth=25)
            exs = D.build_split(spec, args.p, args.fmt, args.data_seed + 7919)
            with torch.no_grad():
                c_test = consulted(exs, model.structure, args.p, args.fmt, bs=16)
            new = {k: v for k, v in c_test.items() if k not in c_train}
            rows = []
            for (h, q, dirn, dc, k), v in sorted(new.items(), key=lambda kv: -kv[1]):
                idx = (h, TY[q], 0 if dirn == "L" else 2, dc + sb.K, TY[k])
                rows.append({"head": h, "query": q, "direction": dirn, "depth_difference": dc, "key": k, "rejections": v,
                             "p_no_prior": round(float(probs["none"][idx]), 4),
                             "p_shallow_prior": round(float(probs["shallow"][idx]), 4)})
            out["depths"][str(d)] = {"expressions": len(exs), "relations": len(c_test), "unseen": len(new),
                                     "unseen_rejections": int(sum(new.values())),
                                     "unseen_matching_no_prior": sum(r["p_no_prior"] >= 0.5 for r in rows),
                                     "unseen_matching_shallow_prior": sum(r["p_shallow_prior"] >= 0.5 for r in rows),
                                     "unseen_relations": rows}
        json.dump(out, open(os.path.join(run, "unseen_relations.json"), "w"), indent=1)
        print(json.dumps({"run": out["run"], "train_relations": out["train_relations"],
                          **{d: {k: v for k, v in r.items() if k != "unseen_relations"} for d, r in out["depths"].items()}}))


if __name__ == "__main__":
    main()
