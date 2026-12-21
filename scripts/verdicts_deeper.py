"""Preregistered verdicts for the E7 amendment on deeper expressions
(shared/eddy/E7_replication/AMENDMENT_deeper.md). Written and committed before any E7 model was
evaluated beyond depth 32.

Reads deep_shallow_thr_soft.json and deep_shallow_thr_hard.json, written by
scripts/eval_deep.py in every run folder, and applies the decision rules of the amendment.
A missing value counts as a failure. Writes verdicts_deeper.json and verdicts_deeper.md to --out.

  python scripts/verdicts_deeper.py --runs runs/replication --out results/replication
"""
from __future__ import annotations

import argparse
import json
import math
import os

import pandas as pd


def get(res: dict, depth: int, key: str) -> float:
    return float(res.get(f"deep_d{depth}", {}).get(key, math.nan))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--runs", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--design", default="sopc_i2_j0")
    a.add_argument("--expect", type=int, default=5)
    o = a.parse_args()
    names = sorted(r for r in os.listdir(o.runs) if r.startswith(o.design + "_s"))
    rows = []
    for run in names:
        d = os.path.join(o.runs, run)
        soft = json.load(open(os.path.join(d, "deep_shallow_thr_soft.json"))) if os.path.exists(os.path.join(d, "deep_shallow_thr_soft.json")) else {}
        hard = json.load(open(os.path.join(d, "deep_shallow_thr_hard.json"))) if os.path.exists(os.path.join(d, "deep_shallow_thr_hard.json")) else {}
        r = {"run": run}
        for t, res in (("soft", soft), ("hard", hard)):
            for dep in (16, 32, 64, 128, 256):
                r[f"{t}_acc_d{dep}"] = get(res, dep, "acc")
                r[f"{t}_p_mean_d{dep}"] = get(res, dep, "p_true_mean")
            r[f"{t}_p_min_all"] = min((get(res, dep, "p_true_min") for dep in (16, 32, 64, 128, 256)), default=math.nan)
        r["H4"] = bool(all(r[f"hard_acc_d{dep}"] == 1.0 for dep in (64, 128, 256)) and r["hard_p_min_all"] >= 0.99)
        r["H5"] = bool(r["soft_p_mean_d16"] > r["soft_p_mean_d64"] > r["soft_p_mean_d256"] and r["soft_p_mean_d256"] < 0.5)
        r["H6"] = bool(r["soft_acc_d64"] >= 0.99 and r["soft_p_mean_d64"] < 0.9)
        rows.append(r)
    df = pd.DataFrame(rows)
    complete = len(df) == o.expect
    rules = {"H4": "hardened tables: every run 100% at depths 64, 128 and 256, and the probability of the correct "
                   "answer at least 0.99 for every expression at every depth",
             "H5": "tables as trained: in every run the mean probability of the correct answer falls from depth 16 "
                   "to 64 to 256, and is below 0.5 at depth 256",
             "H6": "tables as trained: in every run accuracy at depth 64 is at least 99% while the mean probability "
                   "of the correct answer there is below 0.9"}
    verdicts = {}
    for h, rule in rules.items():
        met = int(df[h].sum()) if len(df) else 0
        v = (f"not decided: {len(df)} of {o.expect} runs have results" if not complete
             else "supported" if met == o.expect else "not supported")
        verdicts[h] = {"rule": rule, "runs_meeting": met, "runs": len(df), "verdict": v}
    os.makedirs(o.out, exist_ok=True)
    json.dump({"design": o.design, "expected_runs": o.expect, "complete": complete, "verdicts": verdicts,
               "runs": rows}, open(os.path.join(o.out, "verdicts_deeper.json"), "w"), indent=1, default=float)
    with open(os.path.join(o.out, "verdicts_deeper.md"), "w") as f:
        f.write(f"# Preregistered verdicts, deeper expressions: {o.design}, {len(df)} of {o.expect} runs\n\n")
        f.write("| Hypothesis | Rule | Runs meeting it | Verdict |\n| --- | --- | --- | --- |\n")
        for h, v in verdicts.items():
            f.write(f"| {h} | {v['rule']} | {v['runs_meeting']} of {v['runs']} | {v['verdict']} |\n")
    for h, v in verdicts.items():
        print(h, v["verdict"], f"({v['runs_meeting']} of {v['runs']})")


if __name__ == "__main__":
    main()
