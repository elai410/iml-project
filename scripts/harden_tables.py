"""Exploratory: evaluate a run with the circuit executor after hardening its operator tables.

  python scripts/harden_tables.py --run runs/explore_night/oraclec_j0_s0 [--far]

Each cell of the learned tables W[op, x, y, :] is replaced by a one-hot distribution on its own
largest entry (logits 50 on it, 0 elsewhere); nothing is retrained. Every test split and the dev
splits are evaluated at T and 2T (and, with --far, the far splits of scripts/eval_far.py at 2T).
Writes summary_hardtables.json, per_item_hardtables.csv.gz and per_node_hardtables.csv.gz in the run
folder, in the format of scripts/evaluate.py (so scripts/analyze_explore.py reads it as a variant), plus far_hardtables.json with --far, and reports the tables' sharpness: the
mean and smallest probability of the arithmetic answer, before hardening.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
import evaluate  # noqa: E402
from eval_far import far_splits  # noqa: E402


def sharpness(W: torch.Tensor) -> dict:
    P = W.softmax(-1).detach()
    p = P.shape[1]
    ops = [lambda x, y: (x + y) % p, lambda x, y: (x - y) % p, lambda x, y: (x * y) % p]
    best = None
    for swap in (False, True):                      # either head may carry the left child
        vals = [float(P[o, x, y, ops[o](y, x) if swap else ops[o](x, y)])
                for o, x, y in itertools.product(range(3), range(p), range(p))]
        wrong = sum(int(int(P[o, x, y].argmax()) != (ops[o](y, x) if swap else ops[o](x, y)))
                    for o, x, y in itertools.product(range(3), range(p), range(p)))
        cand = {"left_head": int(swap), "cells": len(vals), "cells_wrong": wrong,
                "mean_p_true": round(sum(vals) / len(vals), 4), "min_p_true": round(min(vals), 4)}
        if best is None or cand["cells_wrong"] < best["cells_wrong"]:
            best = cand
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--far", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    for run in o.run:
        model, args = evaluate.load(run)
        assert hasattr(model, "executor") and hasattr(model.executor, "W"), "needs the circuit executor"
        before = sharpness(model.executor.W)
        with torch.no_grad():
            W = model.executor.W
            W.copy_(50.0 * torch.nn.functional.one_hot(W.argmax(-1), W.shape[-1]).float())
        t0 = time.time()
        mults = [int(m) for m in str(args.step_mults).split(",")]
        sets, _ = train.build_eval_sets(args)
        summary = {"splits": {}, "variant": {"tables": "hardened (argmax, one-hot)"}, "tables_before": before}
        train.final_eval(model, sets, args, run, summary, mults, tag="_hardtables")
        summary["full_eval_seconds"] = round(time.time() - t0, 1)
        json.dump(summary, open(os.path.join(run, "summary_hardtables.json"), "w"), indent=1)
        if o.far:
            res = {}
            for spec in far_splits([16, 24, 32], [50, 25, 25]):
                exs = D.build_split(spec, args.p, args.fmt, args.data_seed + 7919)
                items, _ = train.evaluate_split(model, exs, args, mult=2, batch_size=16)
                res[spec.name] = {"acc": round(train.accuracy_by_depth(items)[1], 4), "n": len(exs)}
            res["variant"] = {"tables": "hardened (argmax, one-hot)", "mult": 2}
            json.dump(res, open(os.path.join(run, "far_hardtables.json"), "w"), indent=1)
        print(json.dumps({"run": os.path.basename(os.path.normpath(run)), "tables_before": before,
                          "D_deeper_longer@2T": summary["splits"].get("D_deeper_longer@2T", {}).get("acc"),
                          "E_far@2T": summary["splits"].get("E_far@2T", {}).get("acc")}), flush=True)


if __name__ == "__main__":
    main()
