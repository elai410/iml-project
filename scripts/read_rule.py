"""Read a structure-only program as a rule and compare it with the parse rule (exploratory).

  python scripts/read_rule.py --run runs/explore_night/sopc_i2_j0_s0 [--shape shallow]

Thresholds the learned table (a key matches when its match probability is at least one half,
as in threshold programs) for the rows the circuit executor reads (operators and CLS) and
compares every entry with the parse rule of fully parenthesized infix under the given
counter: an operator's left head matches a number at its own level or an operator one level
deeper, on its left; its right head the same on its right; CLS matches an operator one level
deeper on its right. Either head may be the left one; the order that fits better is reported
as left_head, and the operator tables are checked in that order. Also checks the circuit executor's operator tables against arithmetic
modulo p. Writes rule_check[_<shape>].json in the run folder.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from argparse import Namespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp import train  # noqa: E402
from lp.models import N_TYPES, token_types  # noqa: E402

TYPES = ["pad", "CLS", "(", ")", "op", "num"]       # the order of lp.models.token_types
assert len(TYPES) == N_TYPES
TY = {n: i for i, n in enumerate(TYPES)}
DIRS = {0: "left", 2: "right"}


def parse_rule(head: int, qtype: int, direction: int, dc: int, ktype: int, left_head: int = 0) -> bool:
    if qtype == TY["op"]:
        side = 0 if head == left_head else 2
        return direction == side and ((ktype == TY["num"] and dc == 0) or (ktype == TY["op"] and dc == 1))
    return direction == 2 and ktype == TY["op"] and dc == 1   # CLS


def check(run: str, shape: str | None = None) -> dict:
    args = Namespace(**json.load(open(os.path.join(run, "config.json"))))
    model = train.model_from_args(args)
    model.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu", weights_only=True))
    sb = model.pointers.sbias
    if shape is not None:
        sb.shape = shape
    with torch.no_grad():
        P = torch.sigmoid(sb.closed())                      # [heads, qtype, direction, bin, ktype]
    K = sb.K
    # a learned counter may count depth with either sign: read the orientation off the CLS row (CLS has a
    # child and no parent; its strongest match with an operator on its right lies on the children's side)
    sign = 1 if int(P[:, TY["CLS"], 2, :2 * K + 1, TY["op"]].max(0).values.argmax()) >= K else -1
    keys = (TY["CLS"], TY["("], TY[")"], TY["op"], TY["num"])

    def compare(left_head: int):
        differ, n = [], 0
        for head, q, d, b, k in itertools.product(range(P.shape[0]), (TY["op"], TY["CLS"]), (0, 2), range(2 * K + 1), keys):
            if q == TY["CLS"] and d == 0:
                continue                                     # nothing lies left of CLS
            dc = b - K
            learned = bool(P[head, q, d, b, k] >= 0.5)
            n += 1
            if learned != parse_rule(head, q, d, sign * dc, k, left_head):
                differ.append({"head": head, "query": TYPES[q], "direction": DIRS[d], "depth_difference": dc,
                               "key": TYPES[k], "p": round(float(P[head, q, d, b, k]), 4)})
        return differ, n

    # either head may take the left child; the executor's operator tables then follow the same order
    (differ, n), left_head = min(((compare(h), h) for h in (0, 1)), key=lambda t: (len(t[0][0]), t[1]))
    out = {"run": os.path.basename(os.path.normpath(run)), "shape": sb.shape, "orientation": sign,
           "left_head": left_head, "entries": n, "differ": len(differ),
           "differences": differ, "ambiguous_at_one_half": int(((P - 0.5).abs() < 1e-6).sum())}
    ex = getattr(model, "executor", None)
    if hasattr(ex, "W"):
        W = ex.W.softmax(-1)
        p = W.shape[1]
        ops = [lambda x, y: (x + y) % p, lambda x, y: (x - y) % p, lambda x, y: (x * y) % p]
        wrong, pmin = 0, 1.0
        for o, x, y in itertools.product(range(3), range(p), range(p)):
            z = ops[o](x, y) if left_head == 0 else ops[o](y, x)   # x arrives through head 0
            wrong += int(int(W[o, x, y].argmax()) != z)
            pmin = min(pmin, float(W[o, x, y, z]))
        out.update({"operator_cells": 3 * p * p, "operator_cells_wrong": wrong, "min_p_true_value": round(pmin, 4)})
    tag = f"_{shape}" if shape else ""
    json.dump(out, open(os.path.join(run, f"rule_check{tag}.json"), "w"), indent=1)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True, nargs="+")
    a.add_argument("--shape", default=None, choices=[None, "none", "shallow", "root", "unimodal"])
    o = a.parse_args()
    for r in o.run:
        res = check(r, o.shape)
        print(json.dumps({k: v for k, v in res.items() if k != "differences"}))
        for d in res["differences"][:10]:
            print("   differs:", d)


if __name__ == "__main__":
    main()
