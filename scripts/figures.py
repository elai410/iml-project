"""Draw the write-up's figures from the analysis outputs.

  python scripts/figures.py --analysis results/confirmatory --runs runs/overnight --out figures

fig_depth.png      answer and per-operator accuracy by nesting depth for the main arms
fig_contrasts.png  the preregistered contrasts, with intervals and decision thresholds
fig_mechanism.png  per-operator accuracy against subtree height at depths 12 and 16, and (with
                   scripts/diagnostics.py outputs) answers there against executor steps

The drawing functions take data frames and return the figure, so a notebook can apply its
own style first; main() applies a plain matplotlib style.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHANCE = 1 / 7
# depths and the split each comes from: training range from Test A, 5 to 8 from Test D, 12 and 16 from Test E
SOURCE = {**{d: "A_in_range" for d in (1, 2, 3, 4)}, **{d: "D_deeper_longer" for d in (5, 6, 7, 8)},
          12: "E_far", 16: "E_far"}
XPOS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 12: 9.4, 16: 10.4}

# arm -> (label, colour, marker, linestyle); colours colour-vision safe (Okabe-Ito based)
ARMS = {
    "oracle": ("ORACLE (true parse)", "#000000", "D", (0, (4, 2))),
    "vis_rel_given": ("VIS, relative", "#0072B2", "^", "-"),
    "anchor_rel_given": ("ANCHOR, relative", "#D55E00", "o", "-"),
    "loop_rel_given": ("LOOP, relative", "#009E73", "s", "-"),
    "anchor_rel_learned": ("ANCHOR, learned counter", "#CC79A7", "v", (0, (2, 1.5))),
    "anchor_abs": ("ANCHOR, absolute depth", "#7F7F7F", "P", "-"),
    "anchor_none": ("ANCHOR, offsets only", "#B0B0B0", "X", "-"),
}


def depth_table(by_depth: pd.DataFrame, metric: str = "acc") -> pd.DataFrame:
    """One row per arm, run and depth, each depth taken from its split in SOURCE."""
    rows = []
    for d, split in SOURCE.items():
        sel = by_depth[(by_depth.split == split) & (by_depth.depth == d)]
        for _, r in sel.iterrows():
            rows.append({"arm": r["arm"], "run": r["run"], "depth": d, "value": r[metric], "n": r["n"]})
    return pd.DataFrame(rows)


def _depth_axis(ax):
    ax.axvspan(0.5, 4.5, color="#EDEDED", zorder=0, lw=0)
    ax.text(2.5, 45, "training\ndepths", ha="center", va="center", fontsize=plt.rcParams["legend.fontsize"],
            color="#6B6B6B")
    ax.axhline(100 * CHANCE, color="#6B6B6B", lw=0.8, ls=":", zorder=1)
    ax.set_xticks([XPOS[d] for d in XPOS])
    ax.set_xticklabels([str(d) for d in XPOS])
    ax.set_xlim(0.5, 10.9)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Nesting depth")
    # break marks on the x axis between 8 and 12
    for x in (8.6, 8.8):
        ax.plot([x - 0.06, x + 0.06], [-2.2, 2.2], color="black", lw=0.8, clip_on=False, zorder=5,
                transform=ax.transData)


def draw_depth(by_depth: pd.DataFrame, arms=None, figsize=(6.5, 2.7),
               titles=("Answer accuracy by depth", "Per-operator accuracy by depth")):
    arms = [a for a in (arms or ARMS) if a in set(by_depth.arm)]
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, metric, title in ((axes[0], "acc", titles[0]), (axes[1], "node_acc", titles[1])):
        tab = depth_table(by_depth, metric)
        _depth_axis(ax)
        for arm in arms:
            label, color, marker, ls = ARMS[arm]
            t = tab[tab.arm == arm]
            for seg in ((1, 2, 3, 4, 5, 6, 7, 8), (12, 16)):
                s = t[t.depth.isin(seg)]
                if s.empty:
                    continue
                for run, g in s.groupby("run"):  # each seed, thin
                    g = g.sort_values("depth")
                    ax.plot([XPOS[d] for d in g.depth], 100 * g.value, color=color, lw=0.6, alpha=0.35, zorder=2)
                m = s.groupby("depth").value.mean().sort_index()
                ax.plot([XPOS[d] for d in m.index], 100 * m.values, color=color, lw=1.6, ls=ls, marker=marker,
                        ms=4, zorder=3, label=label if seg[0] == 1 else None)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].tick_params(labelleft=False)
    axes[1].text(10.85, 100 * CHANCE + 1.5, "chance", ha="right", va="bottom", color="#6B6B6B",
                 fontsize=plt.rcParams["legend.fontsize"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=False,
               handlelength=1.6, columnspacing=0.9)
    fig.subplots_adjust(bottom=0.36, wspace=0.06, top=0.86)
    return fig


CONTRAST_LABELS = {
    "P1": "P1  depth-relative vs token offsets",
    "P2": "P2  depth-relative vs absolute depth",
    "P3": "P3  two-stage vs LOOP (both relative)",
    "P4": "P4  ANCHOR vs VIS (both relative)",
    "S1": "S1  learned vs given counter",
    "S3": "S3  as P1, at most 10 operators",
    "S6": "S6  LOOP: relative vs token offsets",
}
# what each preregistered rule needs, in points of answer accuracy (Test D; S3 on Test C)
RULES = {"P1": ("min", 20), "P2": ("min", 20), "P3": ("min", 0), "P4": ("noninf", -5), "S1": ("equiv", 10),
         "S3": ("min", 0), "S6": ("min", 0)}


def verdict(row) -> str:
    rule = RULES.get(row["id"])
    d, lo, hi = 100 * row["diff"], 100 * row["lo"], 100 * row["hi"]
    if rule is None:
        return "secondary"
    kind, v = rule
    if kind == "min":
        ok = d >= v and (row.get("p_holm", np.nan) < 0.05 if row["id"].startswith("P") else lo > 0)
        return "met" if ok else ("same sign, too small" if lo > 0 else "not met")
    if kind == "noninf":
        return "met" if lo > v else "not met"
    if kind == "equiv":
        return "met" if (100 * row["lo90"] > -v and 100 * row["hi90"] < v) else "not met"
    return ""


def draw_contrasts(con: pd.DataFrame, ids=("P1", "P2", "P3", "P4", "S1", "S3", "S6"), figsize=(6.5, 2.6),
                   title="Preregistered contrasts on depths 5 to 8"):
    con = con[con.id.isin(ids)].set_index("id").loc[[i for i in ids if i in set(con.id)]].reset_index()
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(con))[::-1]
    ax.axvline(0, color="black", lw=0.8, zorder=1)
    for yi, (_, r) in zip(y, con.iterrows()):
        d, lo, hi = 100 * r["diff"], 100 * r["lo"], 100 * r["hi"]
        ok = verdict(r)
        filled = ok == "met"
        ax.plot([lo, hi], [yi, yi], color="#0072B2", lw=1.6, zorder=2)
        ax.plot([d], [yi], marker="o", ms=5, color="#0072B2", mfc="#0072B2" if filled else "white", zorder=3)
        rule = RULES.get(r["id"])
        if rule and rule[0] == "min" and rule[1] > 0:
            ax.plot([rule[1]], [yi], marker="|", ms=9, mew=1.4, color="#D55E00", zorder=3)
        if rule and rule[0] == "noninf":
            ax.plot([rule[1]], [yi], marker="|", ms=9, mew=1.4, color="#D55E00", zorder=3)
        if rule and rule[0] == "equiv":
            ax.plot([-rule[1], rule[1]], [yi, yi], marker="|", ms=9, mew=1.4, color="#D55E00", lw=0, zorder=3)
        ax.text(1.01, yi, ok, transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=plt.rcParams["legend.fontsize"], color="#6B6B6B")
    ax.set_yticks(y)
    ax.set_yticklabels([CONTRAST_LABELS.get(i, i) for i in con.id])
    ax.set_xlabel("Difference in answer accuracy, depths 5 to 8 (points, 95% interval)")
    ax.set_title(title, loc="left")
    ax.margins(y=0.12)
    fig.subplots_adjust(left=0.37, right=0.80)
    lo_all = min(100 * con["lo"].min(), -12)
    hi_all = max(100 * con["hi"].max(), 22)
    ax.set_xlim(lo_all - 2, hi_all + 2)
    return fig


def load_diagnostics(runs_dir: str):
    prog, sweep = [], []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        name = os.path.basename(d)
        arm = name.rsplit("_s", 1)[0]
        p = os.path.join(d, "diag_program.csv.gz")
        if os.path.exists(p):
            t = pd.read_csv(p)
            t["run"], t["arm"] = name, arm
            prog.append(t)
        s = os.path.join(d, "diag_sweep.csv")
        if os.path.exists(s):
            t = pd.read_csv(s)
            t["run"], t["arm"] = name, arm
            sweep.append(t)
    return (pd.concat(prog, ignore_index=True) if prog else pd.DataFrame(),
            pd.concat(sweep, ignore_index=True) if sweep else pd.DataFrame())


def program_accuracy(prog: pd.DataFrame) -> pd.DataFrame:
    """Share of operators whose two maps both point at the true children, per run and depth,
    with the head order fixed per run by which order fits Test A better."""
    ops = prog[prog.height >= 1].copy()
    out = []
    for run, g in ops.groupby("run"):
        a = g[g.split == "A_in_range"]
        straight = (a.h0_left & a.h1_right).mean() if len(a) else 1.0
        crossed = (a.h0_right & a.h1_left).mean() if len(a) else 0.0
        both = (g.h0_left & g.h1_right) if straight >= crossed else (g.h0_right & g.h1_left)
        g = g.assign(both=both.astype(float))
        for d, split in SOURCE.items():
            s = g[(g.split == split) & (g.depth == d)]
            if len(s):
                out.append({"run": run, "arm": g.arm.iloc[0], "depth": d, "value": s.both.mean(), "n": len(s)})
    return pd.DataFrame(out)


def root_pointer(prog: pd.DataFrame) -> pd.DataFrame:
    """Share of expressions whose answer map (at CLS) has either head on the root operator, per run and depth.
    A learned program can also reach the root through its brackets, so the in-range rate is each run's baseline."""
    cls = prog[prog.height == -1]
    out = []
    for run, g in cls.groupby("run"):
        g = g.assign(hit=((g.h0_left == 1) | (g.h1_right == 1)).astype(float))
        for d, split in SOURCE.items():
            s = g[(g.split == split) & (g.depth == d)]
            if len(s):
                out.append({"run": run, "arm": g.arm.iloc[0], "depth": d, "value": s.hit.mean(), "n": len(s)})
    return pd.DataFrame(out, columns=["run", "arm", "depth", "value", "n"])


def draw_mechanism(by_height: pd.DataFrame, sweep: pd.DataFrame, arms=None, split: str = "E_far", figsize=(6.5, 2.8),
                   titles=("Operators by subtree height, depths 12 and 16", "Answers at depths 12 and 16 by steps")):
    """Left: per-operator accuracy against the height of the operator's subtree on one split (every run at
    its chosen budget). Right: answer accuracy on Test E against executor steps (diagnostics sweep)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    present = set(by_height.arm) | (set(sweep.arm) if len(sweep) else set())
    arms = [a for a in (arms or ARMS) if a in present]
    ax = axes[0]
    t_all = by_height[by_height.split == split]
    hmax = int(t_all.height.max()) if len(t_all) else 16
    ax.axvspan(0.5, 4.5, color="#EDEDED", zorder=0, lw=0)
    ax.text(2.5, 2, "trained", ha="center", va="bottom", fontsize=plt.rcParams["legend.fontsize"], color="#6B6B6B")
    ax.axhline(100 * CHANCE, color="#6B6B6B", lw=0.8, ls=":", zorder=1, label="chance (1/7)")
    for arm in arms:
        t = t_all[t_all.arm == arm]
        if t.empty:
            continue
        label, color, marker, ls = ARMS[arm]
        for run, g in t.groupby("run"):  # each seed, thin
            g = g.sort_values("height")
            ax.plot(g.height, 100 * g.node_acc, color=color, lw=0.6, alpha=0.35, zorder=2)
        m = t.groupby("height").node_acc.mean().sort_index()
        ax.plot(m.index, 100 * m.values, color=color, lw=1.6, ls=ls, marker=marker, ms=3, zorder=3, label=label)
    ax.set_xlim(0.5, hmax + 0.5)
    ax.set_ylim(0, 104)
    ax.set_xticks([1, 4, 8, 12, 16] if hmax >= 16 else list(range(1, hmax + 1)))
    ax.set_xlabel("Height of the operator's subtree")
    ax.set_ylabel("Operators computed right (%)")
    ax.set_title(titles[0], loc="left")
    ax = axes[1]
    if len(sweep):
        e = sweep[sweep.split == "E_far"]
        for arm in arms:
            t = e[e.arm == arm]
            if t.empty:
                continue
            label, color, marker, ls = ARMS[arm]
            tot = t.groupby("m")[["correct", "n"]].sum()
            ax.plot(tot.index, 100 * tot.correct / tot.n, color=color, lw=1.6, ls=ls, marker=marker, ms=4, label=label)
        ax.axhline(100 * CHANCE, color="#6B6B6B", lw=0.8, ls=":")
        ms = sorted(e.m.unique())
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.set_xticks(ms)
        ax.set_xticklabels([f"{m:g}T" for m in ms])
        ax.set_xlabel("Executor steps (T = depth + 2)")
        ax.set_ylabel("Answers right (%)")
        ax.set_ylim(0, 104)
    ax.set_title(titles[1], loc="left")
    seen = {}
    for a in axes:
        for h, lab in zip(*a.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    order = [ARMS[a][0] for a in arms if ARMS[a][0] in seen] + [lab for lab in ("chance (1/7)",) if lab in seen]
    fig.legend([seen[lab] for lab in order], order, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               frameon=False, handlelength=1.6, columnspacing=0.9)
    fig.subplots_adjust(bottom=0.36, wspace=0.3, top=0.86)
    return fig


# the arms and titles of the write-up's figures; the titles state this grid's result, so check them against new data
MAIN_ARMS = ["oracle", "vis_rel_given", "loop_rel_given", "anchor_rel_given", "anchor_rel_learned", "anchor_abs",
             "anchor_none"]
DEPTH_TITLES = ("Relative routing leads, until depth 12", "Per-operator accuracy falls more slowly")


def contrast_title(con: pd.DataFrame) -> str:
    d = 100 * con.set_index("id").loc[["P1", "P2"], "diff"]
    rule = RULES["P1"][1]
    verb = "short of" if d.min() < rule else "meeting"
    return f"Depth-relative routing beats both controls by {d.min():.0f} to {d.max():.0f} points,\n{verb} the preregistered {rule}"


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--analysis", required=True)
    a.add_argument("--runs", default=None)
    a.add_argument("--out", default="figures")
    args = a.parse_args(argv)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_depth = pd.read_csv(Path(args.analysis) / "by_depth.csv")
    fig = draw_depth(by_depth, arms=MAIN_ARMS, figsize=(6.5, 2.8), titles=DEPTH_TITLES)
    fig.savefig(out / "fig_depth.png")
    plt.close(fig)
    con = pd.read_csv(Path(args.analysis) / "contrasts.csv")
    fig = draw_contrasts(con, title=contrast_title(con) if {"P1", "P2"} <= set(con.id) else "Preregistered contrasts")
    fig.savefig(out / "fig_contrasts.png")
    plt.close(fig)
    if args.runs:
        _, sweep = load_diagnostics(args.runs)
        by_height = pd.read_csv(Path(args.analysis) / "by_height.csv")
        fig = draw_mechanism(by_height, sweep, arms=MAIN_ARMS)
        fig.savefig(out / "fig_mechanism.png")
        plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
