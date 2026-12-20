"""Exploratory, 20 December: test-time interventions on trained runs, no retraining.

For each run, evaluates dev splits (depth 8 and 12, their own seed; never the test sets)
and validation depths 4 and 5 under:
  base       the model as trained
  cap40      every relative-position offset beyond 40 tokens is treated as 40 (no distance
             penalty or position bucket beyond what training lengths reach)
  comp2/4    two-stage only: the compiler runs at most 2 or 4 steps (the executor still runs T)
  hard       two-stage only: each program row keeps only its largest weight
  cap40hard  both
at T and 2T executor steps. Writes one row per expression and prints accuracy tables.

  python scripts/probe_test_time.py --runs runs/overnight --names anchor_rel_given_s0,... --out results/exploratory/probe.csv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time
from argparse import Namespace
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
from lp.models import RelPos, TwoStage  # noqa: E402


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    args = Namespace(**cfg)
    model = train.model_from_args(args)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=True))
    return model.eval(), args


def probe_sets(args, n_per_depth, n_dev=400):
    """Dev splits keep whole templates: the first n_dev // 4 templates with their 4 operand sets."""
    sets = {}
    for s in train.dev_splits(1.0):
        sets[s.name] = D.build_split(s, args.p, args.fmt, args.data_seed + 7919)[:n_dev]
    val_spec = [s for s in D.default_splits(1.0) if s.name == "val"][0]
    val = D.build_split(val_spec, args.p, args.fmt, args.data_seed)
    for d in (4, 5):
        sets[f"val_d{d}"] = [ex for ex in val if ex.depth == d][:n_per_depth]
    return sets


def set_variant(model, v):
    two = isinstance(model, TwoStage) and model.arm not in ("oracle", "sop")
    for m in model.modules():
        if isinstance(m, RelPos):
            m.cap = 40 if "cap40" in v else 0
    if two:
        model.comp_steps = {"comp2": 2, "comp4": 4}.get(v, 0)
        model.hard_maps = "hard" in v
    if isinstance(model, TwoStage) and model.arm == "sop":
        model.hard_maps = "hard" in v
        model.pointers.sharp = float(v[5:]) if v.startswith("sharp") else 1.0
    return two


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True)
    a.add_argument("--names", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n_per_depth", type=int, default=400)
    a.add_argument("--n_dev", type=int, default=400)
    a.add_argument("--variants", default="base,cap40,comp2,comp4,hard,cap40hard")
    a.add_argument("--mults", default="1,2")
    a.add_argument("--threads", type=int, default=1)
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    os.makedirs(os.path.dirname(o.out) or ".", exist_ok=True)
    with gzip.open(o.out, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "variant", "mult", "split", "depth", "correct"])
        for name in o.names.split(","):
            t0 = time.time()
            model, args = load_run(os.path.join(o.runs, name))
            sets = probe_sets(args, o.n_per_depth, o.n_dev)
            two = isinstance(model, TwoStage) and model.arm not in ("oracle", "sop")
            sop = isinstance(model, TwoStage) and model.arm == "sop"
            variants = [v for v in o.variants.split(",")
                        if two or v in ("base", "cap40") or (sop and (v == "hard" or v.startswith("sharp")))]
            mults = [int(m) for m in o.mults.split(",")]
            acc = defaultdict(list)
            for v in variants:
                set_variant(model, v)
                for mult in mults:
                    for split, exs in sets.items():
                        items, _ = train.evaluate_split(model, exs, args, mult=mult)
                        for (_, _, d, _, y, yhat) in items:
                            w.writerow([name, v, mult, split, d, int(y == yhat)])
                            acc[(v, mult, split)].append(int(y == yhat))
            set_variant(model, "base")
            print(f"{name} ({time.time() - t0:.0f} s)", flush=True)
            for v in variants:
                print("  " + v.ljust(10) + "  ".join(
                    f"{s}@{m}T {sum(acc[(v, m, s)]) / len(acc[(v, m, s)]):.3f}" for s in sets for m in mults), flush=True)


if __name__ == "__main__":
    main()
