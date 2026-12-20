"""Analyse a grid of runs.

  python scripts/analyze.py --runs runs/overnight --out results/overnight

Step budget. Each run is evaluated with T and 2T executor steps (T = depth + 2). The
budget is chosen per run on validation alone: the one with the higher accuracy on the
depth-5 validation expressions (ties go to the smaller budget). Test splits never choose.

Uncertainty. Arms are compared on the same test expressions. Intervals come from a
two-level bootstrap: resample the test templates once per replicate (shared by every arm,
so the comparison is paired over items), then resample each arm's seeds. P-values of the
preregistered contrasts (configs/contrasts.json) are two-sided bootstrap p-values,
Holm-adjusted within the confirmatory family. An equivalence contrast passes when its
90% interval lies inside (-bound, +bound).

Writes in --out:
  runs.csv       one row per run, split and budget: accuracy and per-operator accuracy
  selected.csv   one row per run: chosen budget, steps, training time, curriculum depth
  arms.csv       one row per arm and split at the chosen budgets: mean, interval, each seed
  by_depth.csv   accuracy per arm, seed, split and depth at the chosen budget
  by_height.csv  per-operator accuracy per arm, seed, split and subexpression height
  contrasts.csv  the preregistered contrasts with differences, intervals and p-values
  numbers.json   every number the write-up quotes, under a fixed key
  analysis.md    the main tables, readable
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def arm_of(run_name: str) -> str:
    return run_name.rsplit("_s", 1)[0]


def load_run(d: Path):
    items = pd.read_csv(d / "per_item.csv.gz")
    nodes = pd.read_csv(d / "per_node.csv.gz")
    summary = json.load(open(d / "summary.json"))
    log = pd.read_csv(d / "log.csv") if (d / "log.csv").exists() else pd.DataFrame()
    cfg = json.load(open(d / "config.json"))
    return items, nodes, summary, log, cfg


def choose_mult(items: pd.DataFrame) -> int:
    v = items[(items.split == "val") & (items.depth == 5)]
    if v.empty:  # an external run without validation predictions: its smallest budget
        return int(items.mult.min())
    acc = v.assign(c=(v.answer == v.pred)).groupby("mult").c.mean()
    best = acc.max()
    return int(min(m for m, a in acc.items() if a >= best - 1e-12))


def curriculum_depth(log: pd.DataFrame) -> int:
    cols = [c for c in log.columns if c.startswith("train_d")]
    return max((int(c[7:]) for c in cols if log[c].notna().any()), default=0)


class Table:
    """Per run: correct counts and totals per template group, for one split, metric and
    optional depth or height filter, at the run's chosen budget."""

    def __init__(self, runs):
        self.runs = runs  # name -> dict(items, nodes, mult)

    def counts(self, name, split, metric="acc", depth=None, height=None):
        r = self.runs[name]
        it = r["items"]
        it = it[(it.split == split) & (it.mult == r["mult"])]
        if metric == "acc":
            if depth is not None:
                it = it[it.depth == depth]
            c = (it.answer == it.pred).astype(int)
            g = pd.DataFrame({"group": it.group.values, "c": c.values})
        else:
            nd = r["nodes"]
            nd = nd[(nd.split == split) & (nd.mult == r["mult"])]
            if height is not None:
                nd = nd[nd.height == height]
            grp = it.set_index("idx").group
            if depth is not None:
                keep = set(it[it.depth == depth].idx)
                nd = nd[nd.idx.isin(keep)]
            g = pd.DataFrame({"group": grp.reindex(nd.idx.values).values, "c": nd.correct.values})
        agg = g.groupby("group").c.agg(["sum", "count"])
        return agg


def bootstrap(table: Table, arms: dict, spec: dict, B: int, rng: np.random.Generator):
    """Replicates of each arm's mean (over seeds) accuracy for one endpoint. Groups are
    resampled once per replicate and shared across arms."""
    per_arm = {}
    groups = None
    for arm, names in arms.items():
        mats = [table.counts(n, **spec) for n in names]
        per_arm[arm] = mats
        for m in mats:
            groups = m.index if groups is None else groups.union(m.index)
    G = len(groups)
    if G == 0:
        return {a: np.full(B, np.nan) for a in arms}, {a: [np.nan] * len(v) for a, v in arms.items()}
    S, N = {}, {}
    for arm, mats in per_arm.items():
        S[arm] = np.stack([m["sum"].reindex(groups, fill_value=0).values for m in mats])     # [seeds, G]
        N[arm] = np.stack([m["count"].reindex(groups, fill_value=0).values for m in mats])
    point_seed = {a: list(np.where(N[a].sum(1) > 0, S[a].sum(1) / np.maximum(N[a].sum(1), 1), np.nan)) for a in arms}
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=B).astype(float)                     # [B, G]
    reps = {}
    for arm in arms:
        k = S[arm].shape[0]
        acc_seed = (W @ S[arm].T) / np.maximum(W @ N[arm].T, 1)                              # [B, seeds]
        acc_seed[:, N[arm].sum(1) == 0] = np.nan                                             # no data for that run
        pick = rng.integers(0, k, size=(B, k))
        reps[arm] = np.take_along_axis(acc_seed, pick, axis=1).mean(1)
    return reps, point_seed


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--runs", required=True, help="folder with one sub-folder per run")
    a.add_argument("--out", required=True)
    a.add_argument("--contrasts", default=str(REPO / "configs" / "contrasts.json"))
    a.add_argument("--B", type=int, default=2000)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    runs, rows, sel_rows = {}, [], []
    for d in sorted(p for p in Path(args.runs).iterdir() if p.is_dir() and (p / "summary.json").exists()):
        items, nodes, summary, log, cfg = load_run(d)
        mult = choose_mult(items)
        runs[d.name] = {"items": items, "nodes": nodes, "mult": mult, "summary": summary}
        sel_rows.append({"run": d.name, "arm": arm_of(d.name), "seed": cfg.get("seed"), "mult": mult,
                         "steps": summary["steps"], "train_min": round(summary["train_seconds"] / 60, 1),
                         "curriculum_depth": curriculum_depth(log), "n_params": summary["n_params"],
                         "final_train_d4": (float(log["train_d4"].iloc[-1]) if "train_d4" in log and len(log)
                                            and pd.notna(log["train_d4"].iloc[-1]) else float("nan")),
                         **{f"diag_{k}_{m}": v for k, dd in summary.get("diagnostics", {}).items()
                            for m, v in dd.items()}})
        for key, s in summary["splits"].items():
            split, m = key.rsplit("@", 1)
            rows.append({"run": d.name, "arm": arm_of(d.name), "split": split, "mult": int(m[:-1]),
                         "acc": s["acc"], "node_acc": s["node_acc"]})
    if not runs:
        raise SystemExit(f"no finished runs in {args.runs}")
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    sel = pd.DataFrame(sel_rows)
    # preregistered: depth-4 training accuracy at least 90% (unknown for external runs without a log)
    sel["trained"] = np.where(sel.final_train_d4.notna(), sel.final_train_d4 >= 0.90, np.nan)
    sel.to_csv(out / "selected.csv", index=False)

    # every split's eval set must be the same across runs, or paired comparisons are wrong
    refs = {}
    for name, r in runs.items():
        it = r["items"][r["items"].mult == r["mult"]]
        for split, g in it.groupby("split"):
            key = g[["idx", "group", "answer"]].sort_values("idx").reset_index(drop=True)
            if split not in refs:
                refs[split] = key
            elif not key.equals(refs[split]):
                raise SystemExit(f"{name}: its {split} expressions differ from the other runs")
    ref = pd.concat([k.assign(split=sp) for sp, k in refs.items()], ignore_index=True)

    arms = {}
    for name in runs:
        arms.setdefault(arm_of(name), []).append(name)
    table = Table(runs)
    splits = sorted(ref.split.unique())
    numbers = {"n_runs": len(runs), "arms": {a: len(v) for a, v in arms.items()}}

    arm_rows, depth_rows, height_rows = [], [], []
    for split in splits:
        for metric in ("acc", "node_acc"):
            reps, point = bootstrap(table, arms, {"split": split, "metric": metric}, args.B, rng)
            for arm in arms:
                mean = float(np.nanmean(point[arm])) if np.isfinite(point[arm]).any() else float("nan")
                lo, hi = np.nanpercentile(reps[arm], [2.5, 97.5])
                arm_rows.append({"arm": arm, "split": split, "metric": metric, "mean": mean, "lo": lo, "hi": hi,
                                 "seeds": ";".join(f"{x:.4f}" for x in point[arm])})
                numbers[f"{arm}.{split}.{metric}"] = round(mean, 4)
                numbers[f"{arm}.{split}.{metric}.lo"] = round(float(lo), 4)
                numbers[f"{arm}.{split}.{metric}.hi"] = round(float(hi), 4)
        depths = sorted(pd.concat([r["items"].loc[r["items"].split == split, "depth"] for r in runs.values()]).unique())
        for dep in depths:
            for name, r in runs.items():
                if not ((r["items"].split == split).any()):
                    continue
                c = table.counts(name, split, "acc", depth=int(dep))
                n_c = table.counts(name, split, "node_acc", depth=int(dep))
                depth_rows.append({"arm": arm_of(name), "run": name, "split": split, "depth": int(dep),
                                   "acc": c["sum"].sum() / max(1, c["count"].sum()),
                                   "node_acc": n_c["sum"].sum() / max(1, n_c["count"].sum()),
                                   "n": int(c["count"].sum())})
        for name, r in runs.items():
            nd = r["nodes"]
            nd = nd[(nd.split == split) & (nd.mult == r["mult"])]
            for h, g in nd.groupby("height"):
                height_rows.append({"arm": arm_of(name), "run": name, "split": split, "height": int(h),
                                    "node_acc": g.correct.mean(), "n": len(g)})
    arms_df = pd.DataFrame(arm_rows)
    arms_df.to_csv(out / "arms.csv", index=False)
    by_depth = pd.DataFrame(depth_rows)
    by_depth.to_csv(out / "by_depth.csv", index=False)
    pd.DataFrame(height_rows).to_csv(out / "by_height.csv", index=False)
    for (arm, split, dep), g in by_depth.groupby(["arm", "split", "depth"]):
        numbers[f"{arm}.{split}.d{dep}.acc"] = round(float(g.acc.mean()), 4)

    # preregistered contrasts
    con_rows = []
    if Path(args.contrasts).exists():
        cons = json.load(open(args.contrasts))
        for c in cons:
            if c["a"] not in arms or c["b"] not in arms:
                con_rows.append({**c, "status": "missing arm"})
                continue
            spec = {"split": c["split"], "metric": c.get("metric", "acc")}
            if "depth" in c:
                spec["depth"] = c["depth"]
            reps, point = bootstrap(table, {c["a"]: arms[c["a"]], c["b"]: arms[c["b"]]}, spec, args.B, rng)
            diff = reps[c["a"]] - reps[c["b"]]
            est = float(np.mean(point[c["a"]]) - np.mean(point[c["b"]]))
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            lo90, hi90 = np.nanpercentile(diff, [5, 95])
            B = np.isfinite(diff).sum()
            p = min(1.0, 2 * min(((diff <= 0).sum() + 1) / (B + 1), ((diff >= 0).sum() + 1) / (B + 1)))
            row = {**{k: c[k] for k in ("id", "a", "b", "split")}, "metric": spec["metric"],
                   "depth": c.get("depth", ""), "kind": c.get("kind", "difference"), "family": c.get("family", "confirmatory"),
                   "predicted": c.get("predicted", ""), "diff": est, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90, "p": p}
            if row["kind"] == "equivalence":
                bound = float(c["bound"])
                row["bound"] = bound
                row["equivalent"] = bool(lo90 > -bound and hi90 < bound)
            if row["kind"] == "threshold":
                row["threshold"] = float(c["threshold"])
            con_rows.append(row)
        con = pd.DataFrame(con_rows)
        if len(con) and "p" in con:
            fam = (con.get("family") == "confirmatory") & con.p.notna() & (con.get("kind") == "difference")
            con.loc[fam, "p_holm"] = holm(con.loc[fam, "p"].values)
        con.to_csv(out / "contrasts.csv", index=False)
        for _, r in con.iterrows():
            if "diff" in r and pd.notna(r.get("diff")):
                for k in ("diff", "lo", "hi", "lo90", "hi90", "p", "p_holm"):
                    if k in r and pd.notna(r[k]):
                        numbers[f"contrast.{r['id']}.{k}"] = round(float(r[k]), 4)
    json.dump(numbers, open(out / "numbers.json", "w"), indent=1, sort_keys=True)

    # readable summary
    main_splits = [s for s in ("A_in_range", "B_longer", "C_deeper", "D_deeper_longer", "E_far") if s in splits]
    lines = ["# Results", "", f"{len(runs)} runs, {len(arms)} arms. Budget chosen per run on depth-5 validation.", "",
             "## Answer accuracy (mean over seeds, 95% bootstrap interval)", "",
             "| arm | seeds | " + " | ".join(main_splits) + " |", "|---|---|" + "---|" * len(main_splits)]
    for arm in sorted(arms):
        cells = []
        for s in main_splits:
            r = arms_df[(arms_df.arm == arm) & (arms_df.split == s) & (arms_df.metric == "acc")].iloc[0]
            cells.append(f"{100 * r['mean']:.1f} [{100 * r.lo:.1f}, {100 * r.hi:.1f}]")
        lines.append(f"| {arm} | {len(arms[arm])} | " + " | ".join(cells) + " |")
    lines += ["", "## Per-operator accuracy", "", "| arm | " + " | ".join(main_splits) + " |", "|---|" + "---|" * len(main_splits)]
    for arm in sorted(arms):
        cells = []
        for s in main_splits:
            r = arms_df[(arms_df.arm == arm) & (arms_df.split == s) & (arms_df.metric == "node_acc")].iloc[0]
            cells.append(f"{100 * r['mean']:.1f}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    if con_rows:
        lines += ["", "## Preregistered contrasts", "", "| id | a minus b | endpoint | diff | 95% interval | p | Holm p | note |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in pd.DataFrame(con_rows).merge(con[["id", "p_holm"]] if "p_holm" in con else con[["id"]], on="id", how="left").iterrows():
            if pd.isna(r.get("diff", np.nan)):
                lines.append(f"| {r['id']} | {r['a']} - {r['b']} | {r['split']} | missing | | | | |")
                continue
            note = ""
            if r.get("kind") == "equivalence":
                note = f"equivalent within {r['bound']:.2f}: {r['equivalent']}"
            ep = f"{r['split']} {r['metric']}" + (f" d{int(r['depth'])}" if str(r.get('depth', '')) not in ('', 'nan') else "")
            ph = f"{r['p_holm']:.3g}" if pd.notna(r.get("p_holm", np.nan)) else ""
            lines.append(f"| {r['id']} | {r['a']} - {r['b']} | {ep} | {100 * r['diff']:+.1f} | "
                         f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | {r['p']:.3g} | {ph} | {note} |")
    try:
        runs_table = sel.to_markdown(index=False)
    except ImportError:  # pandas needs tabulate for markdown
        runs_table = "```\n" + sel.to_string(index=False) + "\n```"
    lines += ["", "## Runs", "", runs_table]
    (out / "analysis.md").write_text("\n".join(lines) + "\n")
    print(f"analysed {len(runs)} runs in {len(arms)} arms -> {out}")


if __name__ == "__main__":
    main()
