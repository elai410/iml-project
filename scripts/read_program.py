"""Exploratory: print what a structure-only router (SOP arm, or a LOOP with --content none)
learned. For each head and query type, the keys it matches most: direction, level difference
and key type, with the match probability (nearest match) or bias. For a learned counter,
prints its increment per token type.

  python scripts/read_program.py --run runs/explore/sop_geo_given_s0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from argparse import Namespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp import train  # noqa: E402

TYPES = ["pad", "CLS", "(", ")", "op", "num"]
DIRS = ["left", "self", "right"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--top", type=int, default=3)
    o = a.parse_args()
    args = Namespace(**json.load(open(os.path.join(o.run, "config.json"))))
    model = train.model_from_args(args)
    model.load_state_dict(torch.load(os.path.join(o.run, "model.pt"), map_location="cpu", weights_only=True))
    if args.arm == "sop":
        sb, structure, geo = model.pointers.sbias, model.structure, model.pointers.attn == "geometric"
    else:
        sb, structure, geo = model.encoder.sbias, model.encoder.structure, args.family == "geometric"
    if hasattr(structure, "inc"):
        print("learned counter increments:", {TYPES[i]: round(float(v), 3) for i, v in enumerate(structure.inc)})
    T = sb.table.detach()
    K = sb.K
    for h in range(T.shape[0]):
        for q in (1, 4, 5):  # CLS, operator, operand rows
            flat = T[h, q]                                   # [3, nb, N_TYPES]
            vals, idx = flat.flatten().topk(o.top)
            items = []
            for v, i in zip(vals.tolist(), idx.tolist()):
                d, rem = divmod(i, flat.shape[1] * flat.shape[2])
                lv, kt = divmod(rem, flat.shape[2])
                if lv > 2 * K:
                    continue  # spare interpolation slot
                score = torch.sigmoid(torch.tensor(v)).item() if geo else v
                items.append(f"{DIRS[d]} dc={lv - K:+d} {TYPES[kt]} ({'p' if geo else 'b'}={score:.2f})")
            print(f"head {h} query {TYPES[q]:>3}: " + "; ".join(items))


if __name__ == "__main__":
    main()
