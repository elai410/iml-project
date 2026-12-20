"""Evaluate a trained run on every split (the test splits and the exploratory dev splits),
for runs that trained with a reduced evaluation (pilots). The pilot's own files are kept as
per_item_pilot.csv.gz, per_node_pilot.csv.gz and summary_pilot.json; the new per_item.csv.gz,
per_node.csv.gz and summary.json cover every split, so analyze.py and the figures read them.

  python scripts/evaluate.py --run runs/explore/sop_geo_given_s0 [--mults 1,2,4]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from argparse import Namespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp import train  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--mults", default="1,2,4")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--hard", action="store_true",
                   help="evaluate with discrete programs (each row keeps its largest weight); writes *_hard files")
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    cfg = json.load(open(os.path.join(o.run, "config.json")))
    args = Namespace(**cfg)
    args.splits, args.dev = "all", True
    model = train.model_from_args(args)
    model.load_state_dict(torch.load(os.path.join(o.run, "model.pt"), map_location="cpu", weights_only=True))
    model.eval()
    if o.hard:
        model.hard_maps = True
        sets, _ = train.build_eval_sets(args)
        summary = {"splits": {}, "hard_programs": True}
        t0 = time.time()
        train.final_eval(model, sets, args, o.run, summary, [int(m) for m in o.mults.split(",")], tag="_hard")
        summary["full_eval_seconds"] = round(time.time() - t0, 1)
        json.dump(summary, open(os.path.join(o.run, "summary_hard.json"), "w"), indent=1)
        print(json.dumps({k: v["acc"] for k, v in summary["splits"].items()}), flush=True)
        return
    for stem in ("per_item", "per_node"):
        src = os.path.join(o.run, f"{stem}.csv.gz")
        dst = os.path.join(o.run, f"{stem}_pilot.csv.gz")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.move(src, dst)
    old = os.path.join(o.run, "summary.json")
    summary = json.load(open(old)) if os.path.exists(old) else {"splits": {}}
    if os.path.exists(old) and not os.path.exists(os.path.join(o.run, "summary_pilot.json")):
        shutil.copy2(old, os.path.join(o.run, "summary_pilot.json"))
    t0 = time.time()
    sets, _ = train.build_eval_sets(args)
    summary["splits"] = {}
    train.final_eval(model, sets, args, o.run, summary, [int(m) for m in o.mults.split(",")])
    summary["full_eval_seconds"] = round(time.time() - t0, 1)
    json.dump(summary, open(old, "w"), indent=1)
    print(json.dumps({k: v["acc"] for k, v in summary["splits"].items()}), flush=True)


if __name__ == "__main__":
    main()
