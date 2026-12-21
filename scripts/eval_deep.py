"""Evaluate runs with the circuit executor far deeper than the far splits, and measure the
probability the model gives the correct answer, not only whether its answer is right.

  python scripts/eval_deep.py --run runs/replication/sopc_i2_j0_s3 --variant shallow_thr=-:shallow:thresh

For each run and test-time reading (TAG=MASK:SHAPE:DISC, as in scripts/train_then_eval.py) the
model is evaluated twice: with its operator tables as trained ("soft": each table cell is a
softmax over the 7 values) and with the tables hardened ("hard": each cell becomes a one-hot
distribution on its own largest entry, as in scripts/harden_tables.py). Nothing is retrained.

The deep splits are drawn like the far splits of scripts/eval_far.py (no-absorption operands,
4 operand sets per template, at most 4 x depth operators), from the dev seed (data_seed + 7919)
and their own names (deep_d<depth>), so they share no draw with any test, dev or far split.
Budget 2T (T = depth + 2). For every depth: accuracy, and the probability of the correct answer
at CLS (mean, median, smallest). An answer can be right while that probability shrinks: that is
error the answer hides. Writes deep_<tag>.json and per_item_deep_<tag>.csv.gz in the run folder.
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


def deep_splits(depths, templates):
    return [D.SplitSpec(f"deep_d{d}", (d,), d, 4 * d, "noabs", templates_per_depth=templates[i])
            for i, d in enumerate(depths)]


def harden(model) -> None:
    with torch.no_grad():
        W = model.executor.W
        W.copy_(50.0 * torch.nn.functional.one_hot(W.argmax(-1), W.shape[-1]).float())


@torch.no_grad()
def score(model, examples, args, mult: int, batch_size: int):
    """Per expression: depth, operators, answer, prediction, probability of the answer at CLS."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    rows = []
    for s, chunk in train.chunks_by_size(examples, batch_size):
        b = train.add_positions(D.collate(chunk, args.p, args.anchor_mode, gen, args.fmt), args, gen)
        out = model(b, train.steps_for(b) * mult)
        prob = out["ans"].exp()
        for i, ex in enumerate(chunk):
            rows.append({"idx": s + i, "depth": ex.depth, "n_ops": ex.n_ops, "answer": ex.answer,
                         "pred": int(prob[i].argmax()), "p_true": float(prob[i, ex.answer])})
    return rows


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", required=True, nargs="+")
    a.add_argument("--variant", action="append", default=[])
    a.add_argument("--depths", default="16,32,64,128")
    a.add_argument("--templates", default="10,10,5,5", help="templates per depth; 4 operand sets each")
    a.add_argument("--mult", type=int, default=2)
    a.add_argument("--batch_size", type=int, default=4)
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--tables", default="soft,hard")
    o = a.parse_args()
    torch.set_num_threads(o.threads)
    depths = [int(x) for x in o.depths.split(",")]
    templates = [int(x) for x in o.templates.split(",")]
    for run in o.run:
        _, args = evaluate.load(run)
        t0 = time.time()
        sets = {s.name: D.build_split(s, args.p, args.fmt, args.data_seed + 7919) for s in deep_splits(depths, templates)}
        built = round(time.time() - t0, 1)
        for spec in o.variant or ["shallow_thr=-:shallow:thresh"]:
            tag, mask, shape, disc = parse_post(spec)
            for tables in o.tables.split(","):
                model, args = evaluate.load(run)
                evaluate.set_variant(model, mask, shape, disc)
                if tables == "hard":
                    harden(model)
                res, frames = {"build_seconds": built}, []
                for name, exs in sets.items():
                    t1 = time.time()
                    rows = score(model, exs, args, o.mult, o.batch_size)
                    df = pd.DataFrame(rows).assign(split=name)
                    frames.append(df)
                    res[name] = {"acc": float((df.answer == df.pred).mean()), "n": len(df),
                                 "p_true_mean": float(df.p_true.mean()), "p_true_median": float(df.p_true.median()),
                                 "p_true_min": float(df.p_true.min()), "max_ops": int(df.n_ops.max()),
                                 "seconds": round(time.time() - t1, 1)}
                    print(json.dumps({"run": os.path.basename(os.path.normpath(run)), "reading": tag, "tables": tables,
                                      "split": name, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                        for k, v in res[name].items()}}), flush=True)
                res["reading"] = {"tag": tag, "mask": mask, "shape": shape, "disc": disc, "tables": tables, "mult": o.mult}
                out = f"deep_{tag}_{tables}"
                json.dump(res, open(os.path.join(run, f"{out}.json"), "w"), indent=1)
                pd.concat(frames).to_csv(os.path.join(run, f"per_item_{out}.csv.gz"), index=False)


if __name__ == "__main__":
    main()
