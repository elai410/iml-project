"""Evaluate a trained run on every split (the test splits and the exploratory dev splits).

Without variant options it re-evaluates a pilot that trained with a reduced evaluation: the
pilot's own files are kept as per_item_pilot.csv.gz, per_node_pilot.csv.gz and
summary_pilot.json, and the new per_item.csv.gz, per_node.csv.gz and summary.json cover every
split, so analyze.py and the figures read them.

With a test-time variant it leaves the run's own files alone and writes per_item_<tag>.csv.gz,
per_node_<tag>.csv.gz and summary_<tag>.json. Variants (structure-only pointer, arm sop):
  --mask deeper      operator rows never match a key at a shallower nesting level
  --shape shallow    the learned table under a monotone prior: moving to shallower keys never
                     raises a match logit (unimodal: non-increasing away from each slice's peak)
  --disc argmax      discrete programs: each row keeps its largest weight (also --hard)
  --disc thresh      discrete programs: each row takes the nearest key with match probability >= 1/2

  python scripts/evaluate.py --run runs/explore/sop_geo_given_s0 [--mults 1,2,4]
  python scripts/evaluate.py --run runs/explore/sopc_j0_s0 --mults 1,2 --shape shallow --disc thresh --tag shallow_thr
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


def load(run: str):
    args = Namespace(**json.load(open(os.path.join(run, "config.json"))))
    args.splits, args.dev = "all", True
    model = train.model_from_args(args)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=True))
    model.eval()
    return model, args


def set_variant(model, mask: str | None = None, shape: str | None = None, disc: str = "soft"):
    """Test-time switches. mask/shape None keep what the run trained with."""
    p = getattr(model, "pointers", None)
    if mask is not None or shape is not None or disc == "thresh":
        assert hasattr(p, "sbias") and hasattr(p, "mask"), "mask, shape and thresh apply to the structure-only pointer"
    if mask is not None:
        p.mask = mask
    if shape is not None:
        p.sbias.shape = shape
    if disc == "soft":
        model.hard_maps = False
        if hasattr(p, "st"):
            p.st = False
    elif disc == "argmax":
        model.hard_maps = True
        if hasattr(p, "st"):
            p.st = False
    elif disc == "thresh":
        model.hard_maps = False
        p.st, p.st_mode = True, "threshold"
    else:
        raise ValueError(disc)


def run_variant(run: str, mults, tag: str, mask=None, shape=None, disc="soft") -> dict:
    model, args = load(run)
    set_variant(model, mask, shape, disc)
    sets, _ = train.build_eval_sets(args)
    summary = {"splits": {}, "variant": {"mask": mask, "shape": shape, "disc": disc}}
    t0 = time.time()
    train.final_eval(model, sets, args, run, summary, list(mults), tag=f"_{tag}")
    summary["full_eval_seconds"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(run, f"summary_{tag}.json"), "w"), indent=1)
    return summary


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--mults", default="1,2,4")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--hard", action="store_true", help="same as --disc argmax --tag hard")
    a.add_argument("--mask", default=None, choices=[None, "none", "deeper"])
    a.add_argument("--shape", default=None, choices=[None, "none", "shallow", "root", "unimodal"])
    a.add_argument("--disc", default="soft", choices=["soft", "argmax", "thresh"])
    a.add_argument("--tag", default="")
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    mults = [int(m) for m in o.mults.split(",")]
    if o.hard:
        o.disc, o.tag = "argmax", o.tag or "hard"
    if o.mask is not None or o.shape is not None or o.disc != "soft":
        assert o.tag, "a test-time variant needs --tag (its files are written as *_<tag>)"
        s = run_variant(o.run, mults, o.tag, o.mask, o.shape, o.disc)
        print(json.dumps({k: v["acc"] for k, v in s["splits"].items()}), flush=True)
        return
    model, args = load(o.run)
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
    train.final_eval(model, sets, args, o.run, summary, mults)
    summary["full_eval_seconds"] = round(time.time() - t0, 1)
    json.dump(summary, open(old, "w"), indent=1)
    print(json.dumps({k: v["acc"] for k, v in summary["splits"].items()}), flush=True)


if __name__ == "__main__":
    main()
