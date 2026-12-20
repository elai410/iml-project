"""Evaluate trained runs far beyond the test splits (exploratory): depths 16, 24 and 32.

  python scripts/eval_far.py --run runs/explore_night/sopc_i2_j0_s0 --variant shallow_thr=-:shallow:thresh

The far splits are drawn like the dev splits (no-absorption operands, 4 operand sets per
template, at most 4 x depth operators) from their own seed (data_seed + 7919) and names
(far_d16, far_d24, far_d32), so they share no draw with any test or dev split. Each variant
is TAG=MASK:SHAPE:DISC as in scripts/train_then_eval.py. Budget 2T (T = depth + 2), the
larger of the two budgets every run was evaluated with. Writes far_<tag>.json and
per_item_far_<tag>.csv.gz in the run folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
import evaluate  # noqa: E402
from train_then_eval import parse_post  # noqa: E402


def far_splits(depths, templates):
    return [D.SplitSpec(f"far_d{d}", (d,), d, 4 * d, "noabs", templates_per_depth=templates[i]) for i, d in enumerate(depths)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True, nargs="+")
    a.add_argument("--variant", action="append", default=[])
    a.add_argument("--depths", default="16,24,32")
    a.add_argument("--templates", default="50,25,25")
    a.add_argument("--mult", type=int, default=2)
    a.add_argument("--batch_size", type=int, default=16)
    a.add_argument("--threads", type=int, default=1)
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    depths = [int(x) for x in o.depths.split(",")]
    templates = [int(x) for x in o.templates.split(",")]
    for run in o.run:
        model, args = evaluate.load(run)
        sets = {s.name: D.build_split(s, args.p, args.fmt, args.data_seed + 7919) for s in far_splits(depths, templates)}
        for spec in o.variant:
            tag, mask, shape, disc = parse_post(spec)
            model, args = evaluate.load(run)
            evaluate.set_variant(model, mask, shape, disc)
            res, rows, t0 = {}, [], time.time()
            for name, exs in sets.items():
                items, _ = train.evaluate_split(model, exs, args, mult=o.mult, batch_size=o.batch_size)
                res[name] = {"acc": train.accuracy_by_depth(items)[1], "n": len(exs)}
                rows.append(pd.DataFrame(items).assign(split=name))
            res["seconds"] = round(time.time() - t0, 1)
            res["variant"] = {"mask": mask, "shape": shape, "disc": disc, "mult": o.mult}
            json.dump(res, open(os.path.join(run, f"far_{tag}.json"), "w"), indent=1)
            pd.concat(rows).to_csv(os.path.join(run, f"per_item_far_{tag}.csv.gz"), index=False)
            print(json.dumps({"run": os.path.basename(os.path.normpath(run)), "variant": tag,
                              **{k: round(v["acc"], 4) for k, v in res.items() if k.startswith("far_")}}), flush=True)


if __name__ == "__main__":
    main()
