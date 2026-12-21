"""Exploratory dev checks: trained runs under test-time variants, on the sets used for decisions.

  python scripts/dev_checks.py --run RUN [RUN ...] --out dev_checks.csv [--far]

Sets (none of them is a test split):
  val_d5    the first 400 depth-5 expressions of the validation split built at scale 1.0
  dev_d8    the dev split at depth 8 (400 expressions, seed data_seed + 7919; see lp/train.py dev_splits)
  dev_d12   the dev split at depth 12 (400 expressions, same seed)
  far_d16, far_d24, far_d32 (with --far, threshold and argmax variants only): the far splits of
            scripts/eval_far.py (200, 100 and 100 expressions, seed data_seed + 7919)

Variants (TAG=MASK:SHAPE:DISC as in scripts/train_then_eval.py; "-" keeps what the run trained
with): base, thr, arg, shallow_soft, shallow_thr, shallow_arg, root_thr, mask_thr, mask_arg.
Mask and shape variants apply to structure-only pointer runs (arm sop) only. Budget 2T.
One CSV row per run, variant and set: run, tag, mask, shape, disc, set, n, acc.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
import evaluate  # noqa: E402
from eval_far import far_splits  # noqa: E402
from train_then_eval import parse_post  # noqa: E402

VARIANTS = ["base=-:-:soft", "thr=-:-:thresh", "arg=-:-:argmax", "shallow_soft=-:shallow:soft",
            "shallow_thr=-:shallow:thresh", "shallow_arg=-:shallow:argmax", "root_thr=-:root:thresh",
            "mask_thr=deeper:-:thresh", "mask_arg=deeper:-:argmax"]


def check_sets(args, far: bool):
    a = train.parse_args(["--arm", "sop", "--scale", "1.0", "--splits", "val", "--data_seed", str(args.data_seed),
                          "--p", str(args.p), "--fmt", args.fmt, "--out", "unused"])
    val, _ = train.build_eval_sets(a)
    sets = {"val_d5": [e for e in val["val"] if e.depth == 5][:400]}
    for spec in train.dev_splits():
        sets[spec.name] = D.build_split(spec, args.p, args.fmt, args.data_seed + 7919)
    far_sets = {}
    if far:
        for spec in far_splits([16, 24, 32], [50, 25, 25]):
            far_sets[spec.name] = D.build_split(spec, args.p, args.fmt, args.data_seed + 7919)
    return sets, far_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--far", action="store_true")
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--threads", type=int, default=1)
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    new = not os.path.exists(o.out)
    with open(o.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["run", "tag", "mask", "shape", "disc", "set", "n", "acc"])
        for run in o.run:
            name = os.path.basename(os.path.normpath(run))
            cfg = json.load(open(os.path.join(run, "config.json")))
            model, args = evaluate.load(run)
            sets, far_sets = check_sets(args, o.far)
            for spec in VARIANTS:
                tag, mask, shape, disc = parse_post(spec)
                if (mask or shape or disc == "thresh") and cfg.get("arm") != "sop":
                    continue
                model, args = evaluate.load(run)
                evaluate.set_variant(model, mask, shape, disc)
                todo = dict(sets)
                if disc != "soft" or tag == "base":
                    todo.update(far_sets)
                for set_name, exs in todo.items():
                    items, _ = train.evaluate_split(model, exs, args, mult=o.mult, batch_size=16)
                    acc = train.accuracy_by_depth(items)[1]
                    w.writerow([name, tag, mask or "as trained", shape or "as trained", disc, set_name, len(exs), f"{acc:.4f}"])
                    fh.flush()
            print(json.dumps({"done": name}), flush=True)


if __name__ == "__main__":
    main()
