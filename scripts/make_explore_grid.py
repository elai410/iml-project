"""Exploratory grid of 20 December (overnight on the Mac). Same protocol as the
preregistered overnight grid (curriculum with patience 3000, scale 0.25, validation every
1000 steps, at most 20,000 steps, budgets T and 2T), plus the dev splits, and no step
jitter unless an entry says otherwise. Writes configs/explore_overnight.json.

  python scripts/make_explore_grid.py [--minutes 60] [--out configs/explore_overnight.json]
"""
from __future__ import annotations

import argparse
import json

PROTO = ["--max_steps", "20000", "--curriculum", "--curriculum_patience", "3000", "--D", "64", "--H", "4",
         "--eval_every", "1000", "--scale", "0.25", "--step_mults", "1,2", "--diag_n", "0", "--anchor_mode", "fresh",
         "--data_seed", "1234", "--dev"]

SOPC = ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--executor", "circuit"]

# test-time variants run after training (scripts/train_then_eval.py): TAG=MASK:SHAPE:DISC
POST_SOP = ["thr=-:-:thresh", "shallow_soft=-:shallow:soft", "shallow_thr=-:shallow:thresh", "mask_thr=deeper:-:thresh"]
POST_BUILTIN = ["thr=-:-:thresh", "arg=-:-:argmax"]           # mask or shape prior built in during training
POST_MLP = ["shallow_soft=-:shallow:soft", "mask_soft=deeper:-:soft", "shallow_arg=-:shallow:argmax"]
POST = {"sopc": POST_SOP, "sopc_i2": POST_SOP, "sopc_learned_i2": POST_SOP, "sopc_noaux_i2": POST_SOP,
        "sopc_shallow_i2": POST_BUILTIN, "sopc_shallow": POST_BUILTIN, "sopc_deeper": POST_BUILTIN,
        "sop_mlp": POST_MLP, "sop_mlp_i2": POST_MLP, "sopc_i2_d12": POST_SOP, "sopc_i2_d123": POST_SOP,
        "sopc_learned_noaux_i2": POST_SOP}

ARMS = {
    # final configurations (20 December, night): structure-only programs, circuit executor
    "sopc_i2":           [*SOPC, "--coord", "given", "--sop_init", "-2"],
    "sopc_shallow_i2":   [*SOPC, "--coord", "given", "--sop_init", "-2", "--sop_shape", "shallow"],
    "sopc_shallow":      [*SOPC, "--coord", "given", "--sop_shape", "shallow"],
    "sopc_learned_i2":   [*SOPC, "--coord", "learned", "--sop_init", "-2"],
    "sopc_noaux_i2":     [*SOPC, "--coord", "given", "--sop_init", "-2", "--aux_w", "0"],
    "sop_mlp":           ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "given"],
    "sop_mlp_i2":        ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "given", "--sop_init", "-2"],
    "sopc_i2_d12":       [*SOPC, "--coord", "given", "--sop_init", "-2", "--train_depths", "1,2"],
    "sopc_i2_d123":      [*SOPC, "--coord", "given", "--sop_init", "-2", "--train_depths", "1,2,3"],
    "sopc_learned_noaux_i2": [*SOPC, "--coord", "learned", "--sop_init", "-2", "--aux_w", "0"],
    # final configuration and its ablations (20 December, evening)
    "sopc_deeper":         [*SOPC, "--coord", "given", "--sop_mask", "deeper"],
    "sopc":                [*SOPC, "--coord", "given"],
    "sopc_deeper_learned": [*SOPC, "--coord", "learned", "--sop_mask", "deeper"],
    "sopc_deeper_noaux":   [*SOPC, "--coord", "given", "--sop_mask", "deeper", "--aux_w", "0"],
    "sopc_deeper_postfix": [*SOPC, "--coord", "given", "--sop_mask", "deeper", "--fmt", "postfix"],
    "sopc_smax_deeper":    ["--arm", "sop", "--sop_attn", "softmax", "--struct", "rel", "--executor", "circuit",
                            "--coord", "given", "--sop_mask", "deeper"],
    "sop_mlp_deeper":      ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "given", "--sop_mask", "deeper"],
    "visc":                ["--arm", "vis", "--family", "softmax", "--program", "static", "--struct", "rel", "--coord", "given",
                            "--executor", "circuit"],
    "oraclec":             ["--arm", "oracle", "--family", "softmax", "--program", "static", "--executor", "circuit"],
    # structure-only programs
    "sop_st":        ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "given", "--sop_st"],
    "sop_st_ops":    ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "given", "--sop_st", "--sop_rows", "ops"],
    "sop_soft":      ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "given"],
    "sop_smax":      ["--arm", "sop", "--sop_attn", "softmax", "--struct", "rel", "--coord", "given"],
    "sop_st_learned": ["--arm", "sop", "--sop_attn", "geometric", "--struct", "rel", "--coord", "learned", "--sop_st"],
    # references and controls
    "vis_rel":       ["--arm", "vis", "--family", "softmax", "--program", "static", "--struct", "rel", "--coord", "given"],
    "anchor_rel":    ["--arm", "anchor", "--family", "softmax", "--program", "static", "--struct", "rel", "--coord", "given"],
    "loop_rel":      ["--arm", "loop", "--family", "softmax", "--struct", "rel", "--coord", "given"],
    "oracle":        ["--arm", "oracle", "--family", "softmax", "--program", "static"],
}


def entry(arm, seed, minutes, jitter=0):
    tag = f"{arm}_j{jitter}_s{seed}"
    e = {"name": tag, "args": ["--seed", str(seed), *PROTO, "--minutes", str(minutes), "--jitter", str(jitter), *ARMS[arm]]}
    if arm in POST:
        e["cmd"] = ["scripts/train_then_eval.py", *[x for spec in POST[arm] for x in ("--post", spec)], "--"]
        e["done"] = "post_done.json"
    return e


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--minutes", type=float, default=60)
    a.add_argument("--plan", required=True, help="comma list of arm:seeds[:jitter], e.g. sop_st:0-2,vis_rel:0-2,sop_st:0-1:3")
    a.add_argument("--out", default="configs/explore_overnight.json")
    a.add_argument("--data_seed", type=int, default=1234,
                   help="seed of every evaluation split (validation, test, dev, far); 1234 reproduces E5")
    o = a.parse_args()
    PROTO[PROTO.index("--data_seed") + 1] = str(o.data_seed)
    grid = []
    for item in o.plan.split(","):
        parts = item.split(":")
        arm, seeds = parts[0], parts[1]
        jitter = int(parts[2]) if len(parts) > 2 else 0
        lo, hi = (int(x) for x in seeds.split("-")) if "-" in seeds else (int(seeds), int(seeds))
        grid += [entry(arm, s, o.minutes, jitter) for s in range(lo, hi + 1)]
    json.dump(grid, open(o.out, "w"), indent=1)
    print(len(grid), "runs:", ", ".join(g["name"] for g in grid))


if __name__ == "__main__":
    main()
