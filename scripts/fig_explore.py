"""Figure of the exploratory grid: answer accuracy against nesting depth, per configuration.

  from fig_explore import collect, draw      # in a cell, after the figure style is applied
  df = collect("runs/explore_night", "results/explore_night/by_depth.csv")
  fig = draw(df, "figures/fig_explore_depth.png")

Depths 1 to 4 come from Test A, 5 to 8 from Test D (up to 24 operators), 12 and 16 from
Test E, and 24 and 32 from the far splits (scripts/eval_far.py, exploratory, 100
expressions each per run). Each line is the mean over seeds at the budget chosen on
validation depth 5 (2T for the far splits); whiskers span the seeds' lowest and highest. The
nesting-mask reading of sopc_i2_j0 (mask_thr) is 100% at every depth, the same as the main line,
so it is left out rather than drawn underneath it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# (arm, variant) -> label, in legend order; the first is the configuration the text is about
CONFIGS = [
    (("sopc_i2_j0", "shallow_thr"), "structure-only program, circuit executor, shallow prior, threshold"),
    (("sopc_i2_j0", "thr"), "same, no prior"),
    (("sopc_i2_j0", "shallow_soft"), "same prior, soft programs"),
    (("sop_mlp_i2_j0", "shallow_soft"), "MLP executor, shallow prior"),
    (("visc_j0", "base"), "content compiler, circuit executor"),
    (("oraclec_j0", "base"), "true parse, circuit executor"),
]
SPLIT_DEPTHS = {"A_in_range": (1, 2, 3, 4), "D_deeper_longer": (5, 6, 7, 8), "E_far": (12, 16)}
FAR_DEPTHS = {"far_d24": 24, "far_d32": 32}


def collect(runs_dir: str, by_depth_csv: str) -> pd.DataFrame:
    bd = pd.read_csv(by_depth_csv)
    keep = []
    for split, depths in SPLIT_DEPTHS.items():
        keep.append(bd[(bd.split == split) & bd.depth.isin(depths)])
    df = pd.concat(keep)[["run", "arm", "seed", "variant", "depth", "acc", "n"]]
    rows = []
    for d in sorted(Path(runs_dir).iterdir()):
        for f in d.glob("far_*.json") if d.is_dir() else []:
            tag = f.stem[len("far_"):]
            res = json.load(open(f))
            arm, seed = d.name.rsplit("_s", 1)
            for split, depth in FAR_DEPTHS.items():
                if split in res:
                    rows.append({"run": d.name, "arm": arm, "seed": int(seed), "variant": tag, "depth": depth,
                                 "acc": res[split]["acc"], "n": res[split]["n"]})
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (arm, variant), label in CONFIGS:
        g = df[(df.arm == arm) & (df.variant == variant)]
        for depth, gd in g.groupby("depth"):
            out.append({"label": label, "arm": arm, "variant": variant, "depth": int(depth), "mean": gd.acc.mean(),
                        "lo": gd.acc.min(), "hi": gd.acc.max(), "seeds": gd.seed.nunique()})
    return pd.DataFrame(out)


def draw(df: pd.DataFrame, out_png: str, p: int = 7, figsize=(7.2, 3.2)):
    import matplotlib.pyplot as plt

    s = summary(df)
    fig, ax = plt.subplots(figsize=figsize)
    greys = ["#4d4d4d", "#7a7a7a", "#a6a6a6"]
    colors = ["#0b5fa5", "#5b9bd5", "#c0504d", "#e39b3a", "#8064a2", "#6b6b6b", "#2e8b57"]
    markers = ["o", "s", "v", "^", "D", "P", "X"]
    for i, ((arm, variant), label) in enumerate(CONFIGS):
        g = s[(s.arm == arm) & (s.variant == variant)].sort_values("depth")
        if g.empty:
            continue
        lw = 2.2 if i == 0 else 1.2
        ax.errorbar(g.depth, 100 * g["mean"], yerr=[100 * (g["mean"] - g.lo), 100 * (g.hi - g["mean"])],
                    color=colors[i], marker=markers[i], ms=4, lw=lw, capsize=2, label=label, zorder=10 - i)
    ax.axhline(100 / p, color=greys[1], lw=0.8, ls=":", label=f"chance (1/{p})")
    ax.axvspan(0.8, 4.5, color="#e0e0e0", alpha=0.5, lw=0)
    ax.text(1.0, 103, "training depths", fontsize=7, color="#4d4d4d", va="bottom")
    ax.set_xscale("log", base=2)
    ticks = [1, 2, 4, 8, 12, 16, 24, 32]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(0.8, 38)
    ax.set_ylim(0, 108)
    ax.set_xlabel("nesting depth of the test expression")
    ax.set_ylabel("answer accuracy (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=7)
    fig.savefig(out_png, bbox_inches="tight")
    return fig, s
