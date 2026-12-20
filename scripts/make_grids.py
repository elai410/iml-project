"""Write the grid files in configs/.

  python scripts/make_grids.py

overnight.json: the controlled comparison of routing structures in the same two-stage
model, run with seeds interleaved (all arms at seed 0 first, then seed 1, ...) so that a
grid cut short still has every arm. Priority A comes before priority B.
"""
from __future__ import annotations

import json
from pathlib import Path

COMMON = ["--family", "softmax", "--program", "static", "--curriculum", "--curriculum_patience", "3000",
          "--minutes", "80", "--D", "64", "--H", "4",
          "--eval_every", "1000", "--scale", "0.25", "--step_mults", "1,2", "--diag_n", "300",
          "--anchor_mode", "fresh", "--data_seed", "1234"]


def run(name, seed, steps, *extra):
    return {"name": f"{name}_s{seed}", "args": ["--seed", str(seed), "--max_steps", str(steps), *COMMON, *extra]}


def overnight(steps: int = 16000):
    # (name, seeds, extra args); priority A first
    A = [
        ("oracle", 2, ["--arm", "oracle"]),
        ("anchor_none", 3, ["--arm", "anchor", "--struct", "none"]),
        ("anchor_abs", 3, ["--arm", "anchor", "--struct", "abs", "--coord", "given"]),
        ("anchor_rel_given", 3, ["--arm", "anchor", "--struct", "rel", "--coord", "given"]),
        ("anchor_rel_learned", 3, ["--arm", "anchor", "--struct", "rel", "--coord", "learned"]),
        ("vis_rel_given", 3, ["--arm", "vis", "--struct", "rel", "--coord", "given"]),
        ("loop_none", 2, ["--arm", "loop", "--struct", "none"]),
        ("loop_rel_given", 2, ["--arm", "loop", "--struct", "rel", "--coord", "given"]),
        ("vis_rel_learned", 2, ["--arm", "vis", "--struct", "rel", "--coord", "learned"]),
    ]
    B = [
        ("vis_none", 2, ["--arm", "vis", "--struct", "none"]),
        ("vis_rel_given_codes", 2, ["--arm", "vis", "--struct", "rel", "--coord", "given", "--exec_codes", "compiler"]),
        ("blind_rel_given", 2, ["--arm", "blind", "--struct", "rel", "--coord", "given"]),
        ("anchor_rel_learned_randpos", 1, ["--arm", "anchor", "--struct", "rel", "--coord", "learned", "--rand_pos", "256"]),
        ("std", 1, ["--arm", "std"]),
    ]
    out = []
    for block in (A, B):
        for seed in range(3):
            for name, n_seeds, extra in block:
                if seed < n_seeds:
                    out.append(run(name, seed, steps, *extra))
    return out


def main():
    root = Path(__file__).resolve().parents[1] / "configs"
    root.mkdir(exist_ok=True)
    g = overnight()
    json.dump(g, open(root / "overnight.json", "w"), indent=1)
    print(f"configs/overnight.json: {len(g)} runs")


if __name__ == "__main__":
    main()
