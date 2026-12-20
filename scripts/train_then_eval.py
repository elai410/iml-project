"""Train one run, then evaluate it under test-time variants (exploratory grid of 20 December).

  python scripts/train_then_eval.py --post shallow_thr=-:shallow:thresh --post thr=-:-:thresh -- <lp.train args>

Each --post is TAG=MASK:SHAPE:DISC (see scripts/evaluate.py; "-" keeps what the run trained
with). After training, every variant whose summary_<TAG>.json is missing is evaluated on every
split at the run's budgets (--step_mults), and post_done.json marks the run as finished. When
the run's summary.json already exists, training is skipped and only missing variants run, so a
grid restarted after an interruption redoes only what is unfinished.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from lp import train  # noqa: E402
import evaluate  # noqa: E402


def parse_post(spec: str):
    tag, rest = spec.split("=", 1)
    mask, shape, disc = rest.split(":")
    return tag, (None if mask == "-" else mask), (None if shape == "-" else shape), disc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = argparse.ArgumentParser()
    a.add_argument("--post", action="append", default=[])
    o, rest = a.parse_known_args(argv)
    rest = [x for x in rest if x != "--"]
    targs = train.parse_args(rest)
    out = targs.out
    if not os.path.exists(os.path.join(out, "summary.json")):
        train.main(rest)
    if not os.path.exists(os.path.join(out, "summary.json")):
        sys.exit("training did not finish")
    torch.set_num_threads(max(1, getattr(targs, "threads", 1) or 1))
    mults = [int(m) for m in str(targs.step_mults).split(",")]
    done = {}
    for spec in o.post:
        tag, mask, shape, disc = parse_post(spec)
        f = os.path.join(out, f"summary_{tag}.json")
        if not os.path.exists(f):
            t0 = time.time()
            s = evaluate.run_variant(out, mults, tag, mask, shape, disc)
            print(json.dumps({"post": tag, "seconds": round(time.time() - t0, 1),
                              "acc": {k: v["acc"] for k, v in s["splits"].items()}}), flush=True)
        done[tag] = spec
    json.dump({"post": done, "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(out, "post_done.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
