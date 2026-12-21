"""Analyse the exploratory grid of 20 December (runs/explore_night): every run under every
test-time variant it was evaluated with.

  python scripts/analyze_explore.py --runs runs/explore_night --out results/explore_night

A variant is a set of per-item predictions: "base" (per_item.csv.gz, the model as trained)
or a tag (per_item_<tag>.csv.gz, written by scripts/evaluate.py or train_then_eval.py).
The step budget (T or 2T) is chosen per run and variant on the depth-5 validation
expressions alone, as in the preregistered analysis (ties go to the smaller budget).

Intervals: a two-level bootstrap as in scripts/analyze.py. Each replicate resamples the
test templates of a split once (the same draw for every arm and variant, so comparisons
are paired over items), then resamples each arm's seeds; the mean over seeds is the
statistic. Everything here is exploratory: chosen after the preregistered analysis.

Writes in --out:
  runs.csv        one row per run, variant and split: chosen budget, accuracy, n
  by_depth.csv    accuracy per run, variant, split and depth at the chosen budget
  arms.csv        one row per arm, variant and split: mean over seeds, 95% interval, seeds
  numbers.json    every number a write-up may quote, under a fixed key
  analysis.md     the main table, readable
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TEST_SPLITS = ["A_in_range", "B_longer", "C_deeper", "D_deeper_longer", "D_uniform", "E_far",
               "shape_left_chain", "shape_right_chain", "shape_complete", "dev_d8", "dev_d12"]


def arm_of(run_name: str) -> str:
    return run_name.rsplit("_s", 1)[0]


def seed_of(run_name: str) -> int:
    return int(run_name.rsplit("_s", 1)[1])


def choose_mult(items: pd.DataFrame) -> int:
    v = items[(items.split == "val") & (items.depth == 5)]
    if v.empty:
        return int(items.mult.min())
    acc = v.assign(c=(v.answer == v.pred)).groupby("mult").c.mean()
    best = acc.max()
    return int(min(m for m, a in acc.items() if a >= best - 1e-12))


def variants_of(d: Path):
    out = {}
    if (d / "per_item.csv.gz").exists():
        out["base"] = d / "per_item.csv.gz"
    for f in sorted(d.glob("per_item_*.csv.gz")):
        tag = re.sub(r"^per_item_|\.csv\.gz$", "", f.name)
        if tag != "pilot" and not tag.startswith("far_"):    # far-depth files have their own format
            out[tag] = f
    return out


def load(runs_dir: Path):
    rows, depth_rows, items_all = [], [], []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir() and (p / "summary.json").exists()):
        cfg = json.load(open(d / "config.json"))
        for variant, f in variants_of(d).items():
            it = pd.read_csv(f)
            m = choose_mult(it)
            sel = it[it.mult == m].assign(correct=lambda x: (x.answer == x.pred).astype(float))
            sel = sel.assign(run=d.name, arm=arm_of(d.name), seed=seed_of(d.name), variant=variant)
            items_all.append(sel[["run", "arm", "seed", "variant", "split", "group", "idx", "depth", "correct"]])
            for split, g in sel.groupby("split"):
                rows.append({"run": d.name, "arm": arm_of(d.name), "seed": seed_of(d.name), "variant": variant,
                             "split": split, "mult": m, "acc": g.correct.mean(), "n": len(g),
                             "steps": cfg.get("max_steps")})
                for dep, gd in g.groupby("depth"):
                    depth_rows.append({"run": d.name, "arm": arm_of(d.name), "seed": seed_of(d.name),
                                       "variant": variant, "split": split, "depth": int(dep),
                                       "acc": gd.correct.mean(), "n": len(gd)})
    return pd.DataFrame(rows), pd.DataFrame(depth_rows), pd.concat(items_all, ignore_index=True)


def bootstrap(items: pd.DataFrame, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Mean over seeds per (arm, variant, split), with a two-level bootstrap interval."""
    rng = np.random.default_rng(seed)
    out = []
    for split, gs in items.groupby("split"):
        groups = np.sort(gs.group.unique())
        # per (arm, variant, seed): accuracy per template
        acc_t = gs.groupby(["arm", "variant", "seed", "group"]).correct.mean().unstack("group").reindex(columns=groups)
        draws = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        for (arm, variant), ga in acc_t.groupby(level=["arm", "variant"]):
            mat = ga.to_numpy()                       # seeds x templates
            seeds = ga.index.get_level_values("seed").tolist()
            point = float(np.nanmean(np.nanmean(mat, axis=1)))
            reps = np.empty(n_boot)
            for b in range(n_boot):
                s_idx = rng.integers(0, mat.shape[0], size=mat.shape[0])
                reps[b] = np.nanmean(np.nanmean(mat[s_idx][:, draws[b]], axis=1))
            lo, hi = np.nanpercentile(reps, [2.5, 97.5])
            per_seed = np.nanmean(mat, axis=1)
            out.append({"arm": arm, "variant": variant, "split": split, "mean": point, "lo": float(lo),
                        "hi": float(hi), "n_seeds": len(seeds),
                        "seeds": ";".join(f"s{s}={a:.4f}" for s, a in zip(seeds, per_seed)),
                        "min_seed": float(per_seed.min()), "max_seed": float(per_seed.max())})
    return pd.DataFrame(out)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n_boot", type=int, default=2000)
    o = a.parse_args(argv)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, by_depth, items = load(Path(o.runs))
    runs.to_csv(out / "runs.csv", index=False)
    by_depth.to_csv(out / "by_depth.csv", index=False)
    arms = bootstrap(items, o.n_boot)
    arms.to_csv(out / "arms.csv", index=False)
    numbers = {}
    for r in arms.itertuples():
        key = f"{r.arm}.{r.variant}.{r.split}"
        numbers[key] = {"mean": round(r.mean, 4), "lo": round(r.lo, 4), "hi": round(r.hi, 4), "n_seeds": r.n_seeds,
                        "min_seed": round(r.min_seed, 4), "max_seed": round(r.max_seed, 4)}
    json.dump(numbers, open(out / "numbers.json", "w"), indent=1, sort_keys=True)
    show = [s for s in TEST_SPLITS if s in set(arms.split)]
    wide = arms.assign(cell=lambda x: x.apply(lambda r: f"{100 * r['mean']:.1f} [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]", axis=1))
    table = wide.pivot_table(index=["arm", "variant"], columns="split", values="cell", aggfunc="first")[show]
    seeds = arms.groupby(["arm", "variant"]).n_seeds.max()
    table.insert(0, "seeds", seeds)
    with open(out / "analysis.md", "w") as f:
        f.write("# Exploratory grid (20 December): answer accuracy, percent\n\n")
        f.write("Mean over seeds at the budget chosen on validation depth 5, 95% two-level bootstrap interval "
                "(test templates, then seeds). Exploratory: chosen after the preregistered analysis.\n\n")
        try:
            f.write(table.reset_index().to_markdown(index=False))
        except ImportError:  # pandas needs the tabulate package for Markdown tables
            f.write("```\n" + table.reset_index().to_string(index=False) + "\n```")
        f.write("\n")
    print(table.reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
