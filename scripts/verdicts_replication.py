"""Preregistered verdicts for E7, the replication of the exploratory result
(shared/eddy/E7_replication/PREREGISTRATION.md). Written and committed before any E7 run.

For every run of the design it reads:
  - runs.csv from scripts/analyze_explore.py: accuracy per run, test-time reading and split, at the
    step budget chosen on validation depth 5;
  - far_shallow_thr.json from scripts/eval_far.py: depth 32 at 2T;
  - rule_check_shallow.json from scripts/read_rule.py --shape shallow;
  - log.csv: training accuracy at depth 4 (reported, never used to drop a run).
A missing value counts as a failure. Writes verdicts.json and verdicts.md to --out.

  python scripts/verdicts_replication.py --runs runs/replication --analysis results/replication \
      --out results/replication
"""
from __future__ import annotations

import argparse
import json
import math
import os

import pandas as pd

EXACT = 0.99      # H1: at least 99.0% on Test E and at depth 32, in every run
MARGIN = 0.50     # H2: threshold reading minus soft reading on Test E, at least 50 points, in every run


def load_json(path: str) -> dict:
    return json.load(open(path)) if os.path.exists(path) else {}


def last_train_d4(path: str) -> float:
    if not os.path.exists(path):
        return math.nan
    log = pd.read_csv(path)
    col = log["train_d4"].dropna() if "train_d4" in log else pd.Series(dtype=float)
    return float(col.iloc[-1]) if len(col) else math.nan


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True, help="folder holding one folder per run")
    a.add_argument("--analysis", required=True, help="folder holding runs.csv from analyze_explore.py")
    a.add_argument("--out", required=True)
    a.add_argument("--design", default="sopc_i2_j0")
    a.add_argument("--expect", type=int, default=5, help="number of runs the preregistration names")
    o = a.parse_args()

    tab = pd.read_csv(os.path.join(o.analysis, "runs.csv"))
    tab = tab[tab.arm == o.design]
    names = sorted(r for r in os.listdir(o.runs) if r.startswith(o.design + "_s"))

    def acc(run: str, reading: str, split: str) -> float:
        s = tab[(tab.run == run) & (tab.variant == reading) & (tab.split == split)]
        return float(s.acc.iloc[0]) if len(s) else math.nan

    rows = []
    for run in names:
        d = os.path.join(o.runs, run)
        far = load_json(os.path.join(d, "far_shallow_thr.json"))
        rule = load_json(os.path.join(d, "rule_check_shallow.json"))
        r = {"run": run,
             "E_shallow_thr": acc(run, "shallow_thr", "E_far"),
             "d32_shallow_thr": float(far.get("far_d32", {}).get("acc", math.nan)),
             "E_shallow_soft": acc(run, "shallow_soft", "E_far"),
             "table_entries_differ": rule.get("differ", math.nan),
             "operator_cells_wrong": rule.get("operator_cells_wrong", math.nan),
             "A_shallow_thr": acc(run, "shallow_thr", "A_in_range"),
             "D_shallow_thr": acc(run, "shallow_thr", "D_deeper_longer"),
             "E_mask_thr": acc(run, "mask_thr", "E_far"),
             "E_base": acc(run, "base", "E_far"),
             "train_acc_d4": last_train_d4(os.path.join(d, "log.csv"))}
        r["H1"] = bool(r["E_shallow_thr"] >= EXACT and r["d32_shallow_thr"] >= EXACT)
        r["H2"] = bool(r["E_shallow_thr"] - r["E_shallow_soft"] >= MARGIN)
        r["H3"] = bool(r["table_entries_differ"] == 0 and r["operator_cells_wrong"] == 0)
        rows.append(r)

    df = pd.DataFrame(rows)
    complete = len(df) == o.expect
    rules = {"H1": f"every run at least {EXACT:.0%} on Test E (chosen budget) and at depth 32 (2T), shallow_thr",
             "H2": f"every run: Test E shallow_thr minus shallow_soft at least {MARGIN * 100:.0f} points",
             "H3": "every run: thresholded table under the shallow prior equals the parse rule (210 of 210) "
                   "and operator tables equal arithmetic mod 7 (147 of 147)"}
    verdicts = {}
    for h, rule in rules.items():
        met = int(df[h].sum()) if len(df) else 0
        if not complete:
            v = f"not decided: {len(df)} of {o.expect} runs have results"
        else:
            v = "supported" if met == o.expect else "not supported"
        verdicts[h] = {"rule": rule, "runs_meeting": met, "runs": len(df), "verdict": v}

    os.makedirs(o.out, exist_ok=True)
    json.dump({"design": o.design, "expected_runs": o.expect, "complete": complete,
               "verdicts": verdicts, "runs": rows}, open(os.path.join(o.out, "verdicts.json"), "w"),
              indent=1, default=float)
    with open(os.path.join(o.out, "verdicts.md"), "w") as f:
        f.write(f"# Preregistered verdicts: {o.design}, {len(df)} of {o.expect} runs\n\n")
        f.write("| Hypothesis | Rule | Runs meeting it | Verdict |\n| --- | --- | --- | --- |\n")
        for h, v in verdicts.items():
            f.write(f"| {h} | {v['rule']} | {v['runs_meeting']} of {v['runs']} | {v['verdict']} |\n")
        f.write("\nPer run (accuracy as a fraction):\n\n")
        f.write(df.to_markdown(index=False, floatfmt=".4f") if len(df) else "no runs\n")
        f.write("\n")
    for h, v in verdicts.items():
        print(h, v["verdict"], f"({v['runs_meeting']} of {v['runs']})")


if __name__ == "__main__":
    main()
