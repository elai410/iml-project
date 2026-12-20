"""Write the grid files in configs/.

  python scripts/make_grids.py

overnight.json: the controlled comparison of routing structures in the same two-stage
model, in three tiers (seeds 0 and 1 of the confirmatory arms, then a third seed, then
secondary arms), so that a grid cut short keeps what matters most.
"""
from __future__ import annotations

import json
from pathlib import Path

COMMON = ["--family", "softmax", "--program", "static", "--curriculum", "--curriculum_patience", "3000",
          "--minutes", "90", "--D", "64", "--H", "4",
          "--eval_every", "1000", "--scale", "0.25", "--step_mults", "1,2", "--diag_n", "300",
          "--anchor_mode", "fresh", "--data_seed", "1234"]

ARMS = {
    "oracle": ["--arm", "oracle"],
    "anchor_none": ["--arm", "anchor", "--struct", "none"],
    "anchor_abs": ["--arm", "anchor", "--struct", "abs", "--coord", "given"],
    "anchor_rel_given": ["--arm", "anchor", "--struct", "rel", "--coord", "given"],
    "anchor_rel_learned": ["--arm", "anchor", "--struct", "rel", "--coord", "learned"],
    "vis_rel_given": ["--arm", "vis", "--struct", "rel", "--coord", "given"],
    "loop_rel_given": ["--arm", "loop", "--struct", "rel", "--coord", "given"],
    "loop_none": ["--arm", "loop", "--struct", "none"],
    "vis_none": ["--arm", "vis", "--struct", "none"],
    "vis_rel_given_codes": ["--arm", "vis", "--struct", "rel", "--coord", "given", "--exec_codes", "compiler"],
    "blind_rel_given": ["--arm", "blind", "--struct", "rel", "--coord", "given"],
    "anchor_rel_learned_randpos": ["--arm", "anchor", "--struct", "rel", "--coord", "learned", "--rand_pos", "256"],
    "vis_rel_learned": ["--arm", "vis", "--struct", "rel", "--coord", "learned"],
    "std": ["--arm", "std"],
}

# (arm, seed) in the order the runner starts them; a grid cut short keeps the earliest tiers
TIERS = [
    # tier 1: seeds 0 and 1 of the arms in the confirmatory contrasts
    [("oracle", 0), ("anchor_none", 0), ("anchor_abs", 0), ("anchor_rel_given", 0), ("anchor_rel_learned", 0),
     ("vis_rel_given", 0), ("loop_rel_given", 0), ("loop_none", 0),
     ("anchor_none", 1), ("anchor_abs", 1), ("anchor_rel_given", 1), ("anchor_rel_learned", 1),
     ("vis_rel_given", 1), ("loop_rel_given", 1)],
    # tier 2: a third seed of the two-stage arms
    [("anchor_none", 2), ("anchor_abs", 2), ("anchor_rel_given", 2), ("anchor_rel_learned", 2), ("vis_rel_given", 2)],
    # tier 3: secondary arms
    [("vis_none", 0), ("vis_rel_given_codes", 0), ("blind_rel_given", 0), ("anchor_rel_learned_randpos", 0),
     ("vis_rel_learned", 0), ("oracle", 1), ("loop_none", 1), ("std", 0)],
]


def run(name, seed, steps, *extra):
    return {"name": f"{name}_s{seed}", "args": ["--seed", str(seed), "--max_steps", str(steps), *COMMON, *extra]}


def overnight(steps: int = 20000):
    return [run(arm, seed, steps, *ARMS[arm]) for tier in TIERS for (arm, seed) in tier]


def main():
    root = Path(__file__).resolve().parents[1] / "configs"
    root.mkdir(exist_ok=True)
    g = overnight()
    json.dump(g, open(root / "overnight.json", "w"), indent=1)
    print(f"configs/overnight.json: {len(g)} runs")


if __name__ == "__main__":
    main()
