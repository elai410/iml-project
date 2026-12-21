"""Write docs/FINDINGS.md: every number in it is read from a file under shared/ or computed by
the data generator, and every table names its source.

  python scripts/findings.py

Run it again after any result set changes. It overwrites docs/FINDINGS.md; interpretation lives
in docs/CLAIMS.md, which points to the tables here by their section numbers.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from lp import data as D  # noqa: E402
from lp import train  # noqa: E402
from eval_far import far_splits  # noqa: E402

E = ROOT / "shared" / "eddy"
E1 = E / "E1_preregistered_grid"
OUT = ROOT / "docs" / "FINDINGS.md"
P, SEED, SCALE = 7, 1234, 0.25


def rows(path: Path):
    return list(csv.DictReader(open(path))) if path.exists() else []


def pct(x) -> str:
    return "" if x in (None, "") else f"{100 * float(x):.1f}"


def ci(m, lo, hi) -> str:
    return f"{pct(m)} [{pct(lo)}, {pct(hi)}]"


def pp(x) -> str:
    return f"{100 * float(x):+.1f}"


def src(path: Path) -> str:
    return f"Source: `{path.relative_to(ROOT).as_posix()}`."


def table(head, body) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return out


# ---------------------------------------------------------------- evaluation sets
def sets_section() -> list[str]:
    body = []
    specs = [(s, SEED, "test" if s.name != "val" else "validation") for s in D.default_splits(SCALE)]
    specs += [(s, SEED + 7919, "dev (exploratory choices)") for s in train.dev_splits()]
    specs += [(s, SEED + 7919, "far (exploratory checks)") for s in far_splits([16, 24, 32], [50, 25, 25])]
    for s, seed, role in specs:
        n = len(D.build_split(s, P, "infix", seed))
        depths = ", ".join(str(d) for d in s.depths)
        ops = f"{s.n_min} to {s.n_max}" if s.shape == "random" else "set by the shape"
        body.append([s.name, role, depths, ops, s.operands, s.shape, s.templates_per_depth, s.sets_per_template, n])
    out = ["## 1. Evaluation sets", "",
           "Built by `lp/data.py` (`default_splits(0.25)`, data seed 1234), `lp/train.py` (`dev_splits`, seed "
           "1234 + 7919) and `scripts/eval_far.py` (seed 1234 + 7919), modulo 7, infix. Counted here by building them.", ""]
    out += table(["Split", "Role", "Depths", "Operators", "Operands", "Shape", "Templates per depth",
                  "Operand sets per template", "Expressions"], body)
    out += ["", f"Training budget used for comparisons: 20,000 updates of 64 expressions = {20000 * 64:,} expressions. "
            f"Chance accuracy is 1/7 = {100 / 7:.1f}%.", ""]
    return out


# ---------------------------------------------------------------- E1
def verdict(cid: str, r: dict) -> str:
    d, lo, ph = float(r["diff"]), float(r["lo"]), float(r["p_holm"])
    if cid in ("P1", "P2"):
        if d >= 0.20 and ph < 0.05:
            return "supported"
        if ph < 0.05 and lo > 0:
            return "not supported: positive and Holm-significant, but below the preregistered +20.0"
        return "not supported"
    if cid == "P3":
        if d > 0 and ph < 0.05:
            return "supported"
        return "not supported: " + ("interval includes 0" if ph >= 0.05 else "difference is negative")
    if cid == "P4":
        if lo > -0.05:
            return "supported (non-inferior)"
        return "not supported: lower end of the 95% interval is below -5.0"
    return ""


RULE = {"P1": "at least +20.0 and Holm p < 0.05", "P2": "at least +20.0 and Holm p < 0.05",
        "P3": "above 0 and Holm p < 0.05", "P4": "95% interval lower end above -5.0"}


def e1_section() -> list[str]:
    conf, sens = E1 / "analysis" / "confirmatory", E1 / "analysis" / "sensitivity_trained"
    sel = rows(conf / "selected.csv")
    trained = defaultdict(lambda: [0, 0])
    for r in sel:
        trained[r["arm"]][1] += 1
        trained[r["arm"]][0] += int(float(r["trained"]) == 1)
    arms = defaultdict(dict)
    for r in rows(conf / "arms.csv"):
        if r["metric"] == "acc":
            arms[r["arm"]][r["split"]] = r
    splits = ["A_in_range", "B_longer", "C_deeper", "D_deeper_longer", "E_far"]
    body = []
    for a in sorted(arms, key=lambda a: -float(arms[a]["D_deeper_longer"]["mean"])):
        t = trained[a]
        body.append([a, len(arms[a]["D_deeper_longer"]["seeds"].split(";")), f"{t[0]} of {t[1]}"]
                    + [ci(arms[a][s]["mean"], arms[a][s]["lo"], arms[a][s]["hi"]) for s in splits])
    out = ["## 2. E1, the preregistered grid (confirmatory)", "",
           "### 2.1 Answer accuracy by arm", "",
           "Mean over seeds at the budget chosen per run on validation depth 5; 95% two-level bootstrap interval. "
           "Test D (depths 5 to 8, up to 24 operators) is the primary endpoint. \"Trained\" counts the runs whose "
           "training accuracy at depth 4 ended at 0.90 or above. Sorted by Test D.", ""]
    out += table(["Arm", "Seeds", "Trained", "A in range", "B longer", "C deeper", "D deeper and longer", "E far"], body)
    out += ["", src(conf / "arms.csv") + " " + src(conf / "selected.csv"), ""]

    con = {r["id"]: r for r in rows(conf / "contrasts.csv")}
    body = []
    for cid in ("P1", "P2", "P3", "P4"):
        r = con[cid]
        body.append([cid, f"{r['a']} minus {r['b']}", f"{pp(r['diff'])} [{pp(r['lo'])}, {pp(r['hi'])}]",
                     f"{float(r['p_holm']):.3f}", RULE[cid], verdict(cid, r)])
    out += ["### 2.2 Preregistered contrasts P1 to P4", "",
            "Differences in percentage points of Test D answer accuracy, Holm-adjusted together. "
            "Verdicts apply the rules in `PREREGISTRATION.md` to the numbers, in code.", ""]
    out += table(["ID", "Contrast", "Difference [95% interval]", "Holm p", "Supported if the difference is", "Verdict"], body)
    out += ["", src(conf / "contrasts.csv"), ""]

    body = []
    for cid in [f"S{i}" for i in range(1, 9)]:
        r = con.get(cid)
        if not r:
            continue
        note = ""
        if r.get("equivalent"):
            note = (f"equivalence within 0.10: {r['equivalent']} "
                    f"(90% interval {pp(r['lo90'])} to {pp(r['hi90'])})")
        body.append([cid, f"{r['a']} minus {r['b']}", f"{r['split']} {r['metric']}",
                     f"{pp(r['diff'])} [{pp(r['lo'])}, {pp(r['hi'])}]", f"{float(r['p']):.3f}", note])
    out += ["### 2.3 Secondary contrasts S1 to S8 (uncorrected)", ""]
    out += table(["ID", "Contrast", "Endpoint", "Difference [95% interval]", "p", "Note"], body)
    out += ["", src(conf / "contrasts.csv"), ""]

    dropped = sorted(r["run"] for r in sel if float(r["trained"]) != 1)
    con2 = {r["id"]: r for r in rows(sens / "contrasts.csv")}
    body = []
    for cid in ("P1", "P2", "P3", "P4"):
        r = con2.get(cid)
        if r:
            body.append([cid, f"{r['a']} minus {r['b']}", f"{pp(r['diff'])} [{pp(r['lo'])}, {pp(r['hi'])}]",
                         f"{float(r['p_holm']):.3f}", verdict(cid, r)])
    out += ["### 2.4 Sensitivity analysis: only runs that trained", "",
            "Runs left out (training accuracy at depth 4 below 0.90): " + ", ".join(f"`{x}`" for x in dropped) + ".", ""]
    out += table(["ID", "Contrast", "Difference [95% interval]", "Holm p", "Verdict"], body)
    out += ["", src(sens / "contrasts.csv"), ""]

    body = []
    for run in sorted((E1 / "runs").glob("oracle_s*")):
        s = json.load(open(run / "summary.json"))["splits"]
        d = s["D_deeper_longer@2T"]["by_depth"]
        e = s["E_far@2T"]["by_depth"]
        body.append([run.name, pct(d["8"]), pct(s["D_deeper_longer@2T"]["acc"]), pct(e["12"]), pct(e["16"])])
    out += ["### 2.5 Execution check: ORACLE at 2T", "",
            "The preregistration reads execution as not the bottleneck if ORACLE answers at least 90% at depth 8 "
            "with 2T steps. Per run, from each run's own summary at 2T (not the chosen budget).", ""]
    out += table(["Run", "Test D, depth 8", "Test D, all", "Test E, depth 12", "Test E, depth 16"], body)
    out += ["", "Source: `shared/eddy/E1_preregistered_grid/runs/oracle_s*/summary.json`.", ""]
    return out


# ---------------------------------------------------------------- exploratory grids
def grid_table(path: Path, splits: list[str]) -> list[str]:
    if not path.exists():
        return [f"Not available yet: `{path.relative_to(ROOT).as_posix()}` does not exist.", ""]
    cells = defaultdict(dict)
    for r in rows(path):
        cells[(r["arm"], r["variant"])][r["split"]] = r
    body = []
    for (arm, var), c in sorted(cells.items()):
        n = next(iter(c.values()))["n_seeds"]
        body.append([arm, var, n] + [ci(c[s]["mean"], c[s]["lo"], c[s]["hi"]) if s in c else "" for s in splits])
    return table(["Design", "Variant", "Seeds"] + splits, body) + ["", src(path), ""]


EXPL_SPLITS = ["A_in_range", "B_longer", "C_deeper", "D_deeper_longer", "E_far", "shape_complete", "dev_d12"]


def e5_e6_section() -> list[str]:
    e5 = E / "E5_exploratory_grid"
    e5_path = e5 / "analysis" / "arms.csv" if (e5 / "analysis" / "arms.csv").exists() else e5 / "analysis_partial" / "arms.csv"
    out = ["## 3. Exploratory results", "",
           "Everything in this section was designed after the preregistered analysis. Mean over seeds at the budget "
           "chosen per run and variant on validation depth 5; 95% two-level bootstrap interval. Variants are "
           "test-time changes to a trained model (`shared/eddy/E5_exploratory_grid/EXPERIMENT.md`).", "",
           "### 3.1 E5: structure-only programs with the circuit executor, test splits", ""]
    if "analysis_partial" in str(e5_path):
        out += ["Partial: the runs that had finished when the copy was made. The ablations `visc`, `sop_mlp_i2` and "
                "`oraclec` are missing until the grid ends.", ""]
    out += grid_table(e5_path, EXPL_SPLITS)
    out += ["### 3.2 E6: the main configuration trained on depths 1 to 2 and 1 to 3", ""]
    out += grid_table(E / "E6_training_depth_grid" / "analysis" / "arms.csv", EXPL_SPLITS)
    return out


# ---------------------------------------------------------------- E2 pilots
def e2_section() -> list[str]:
    e2 = E / "E2_cloud_pilots"
    path = e2 / "dev_checks.csv"
    out = ["### 3.3 E2 pilots: one seed, dev splits and far depths", ""]
    if not path.exists():
        return out + [f"Not available yet: `{path.relative_to(ROOT).as_posix()}`.", ""]
    acc = {}
    for r in rows(path):
        acc[(r["run"], r["tag"], r["set"])] = r["acc"]
    runs = sorted({k[0] for k in acc})
    cols = [("base", "dev_d12"), ("thr", "dev_d12"), ("shallow_thr", "dev_d12"), ("root_thr", "dev_d12"),
            ("mask_thr", "dev_d12"), ("thr", "far_d32"), ("shallow_thr", "far_d32"), ("root_thr", "far_d32"),
            ("mask_thr", "far_d32")]
    body = [[r] + [pct(acc.get((r, t, s))) for t, s in cols] for r in runs]
    out += ["Answer accuracy at 2T on the dev split at depth 12 (400 expressions) and the far split at depth 32 "
            "(100 expressions). Validation depth 5 and the other far depths are in the source file. One seed per "
            "row, so no interval.", ""]
    out += table(["Run"] + [f"{t}, {s}" for t, s in cols], body)
    out += ["", src(path), ""]

    body = []
    for f in sorted(E.glob("*/runs/*/rule_check*.json")):
        j = json.load(open(f))
        body.append([f.parts[-4].split("_")[0], j["run"], j.get("shape") or "none", j.get("orientation", ""),
                     f"{j['differ']} of {j['entries']}",
                     f"{j.get('operator_cells_wrong', '')} of {j.get('operator_cells', '')}"])
    out += ["### 3.4 The learned program read as a rule", "",
            "The thresholded table (match when p is at least 1/2) for the rows the circuit executor reads, compared "
            "entry by entry with the parse rule of fully parenthesized infix; and the operator tables compared with "
            "arithmetic modulo 7 (`scripts/read_rule.py`).", ""]
    out += table(["Set", "Run", "Prior", "Counter orientation", "Table entries that differ from the parse rule",
                  "Operator-table cells that differ from arithmetic"], body)
    out += ["", "Source: `shared/eddy/*/runs/*/rule_check*.json`. Orientation -1 means the counter rises at `)` and "
            "falls at `(`, the opposite of the bracket count.", ""]

    body = []
    for f in sorted(E.glob("*/runs/*/unseen_relations.json")):
        j = json.load(open(f))
        for d, v in sorted(j["depths"].items(), key=lambda kv: int(kv[0])):
            body.append([f.parts[-4].split("_")[0] + " " + j["run"], ", ".join(map(str, j["train_depths"])), j["train_relations"], d, v["relations"],
                         v["unseen"], f"{v['unseen_rejections']:,}", v["unseen_matching_no_prior"],
                         v["unseen_matching_shallow_prior"]])
    out += ["### 3.5 Relations the correct program meets only out of range", "",
            "A relation is (head, query type, direction, clamped depth difference, key type). Counted by following "
            "the true parse with nearest-match scanning (`scripts/unseen_relations.py`). The last two columns count "
            "unseen relations that the run's table would wrongly match, without and with the shallow prior.", ""]
    out += table(["Run", "Training depths", "Relations met in training", "Test depth", "Relations met",
                  "Never met in training", "Rejections at those relations", "Wrongly matched, no prior",
                  "Wrongly matched, shallow prior"], body)
    out += ["", "Source: `shared/eddy/*/runs/*/unseen_relations.json`.", ""]
    return out


# ---------------------------------------------------------------- E7 replication
def e7_section() -> list[str]:
    e7 = E / "E7_replication"
    a = e7 / "analysis"
    out = ["## 4. E7: preregistered replication and the deeper-expressions test", "",
           "Confirmatory. Five new seeds of `sopc_i2_j0` on new evaluation data, with predictions fixed in "
           "`shared/eddy/E7_replication/PREREGISTRATION.md` before any run and in `AMENDMENT_deeper.md` before any "
           "model was evaluated beyond depth 32. Probabilities are those the model gives the correct answer at CLS.", ""]
    vpath = a / "verdicts.json"
    if not vpath.exists():
        return out + [f"Not available yet: `{vpath.relative_to(ROOT).as_posix()}`.", ""]
    v = json.load(open(vpath))
    out += ["### 4.1 Replication, H1 to H3", ""]
    out += table(["ID", "Supported if", "Runs meeting it", "Verdict"],
                 [[k, x["rule"], f"{x['runs_meeting']} of {x['runs']}", x["verdict"]] for k, x in v["verdicts"].items()])
    out += ["", src(vpath), ""]
    body = [[r["run"], pct(r["E_shallow_thr"]), pct(r["d32_shallow_thr"]), pct(r["E_shallow_soft"]), pct(r["E_base"]),
             r["table_entries_differ"], r["operator_cells_wrong"]] for r in v["runs"]]
    out += table(["Run", "Test E, shallow_thr", "Depth 32, shallow_thr", "Test E, shallow_soft",
                  "Test E, as trained (base)", "Table entries that differ from the parse rule",
                  "Operator-table cells that differ from arithmetic"], body)
    out += ["", src(vpath), ""]

    dpath = a / "verdicts_deeper.json"
    if not dpath.exists():
        return out + [f"Not available yet: `{dpath.relative_to(ROOT).as_posix()}`.", ""]
    d = json.load(open(dpath))
    out += ["### 4.2 Deeper expressions, H4 to H6", "",
            "Reading `shallow_thr` at 2T, with the operator tables as trained (soft) and with every table cell made "
            "one-hot on its largest entry (hard).", ""]
    first = a / "verdicts_deeper_first_attempt.json"
    if first.exists():
        f = json.load(open(first))
        lost = [r["run"] for r in f["runs"] if r["soft_acc_d16"] != r["soft_acc_d16"]]  # NaN: no result
        met = ", ".join(f"{k} {x['runs_meeting']} of {x['runs']}" for k, x in f["verdicts"].items())
        out += [f"First attempt: the evaluations of {' and '.join(lost)} were stopped by the system for lack of "
                f"memory while all five ran at once, and a missing run counts as a failure ({met}; "
                f"`{first.relative_to(ROOT).as_posix()}`). `PREREGISTRATION.md` allows one restart of a run stopped "
                "for a technical reason; both were restarted once, one at a time, with the same seed, script and "
                "settings. The verdicts below include them.", ""]
    out += table(["ID", "Supported if", "Runs meeting it", "Verdict"],
                 [[k, x["rule"], f"{x['runs_meeting']} of {x['runs']}", x["verdict"]] for k, x in d["verdicts"].items()])
    out += ["", src(dpath), ""]

    def rng(vals, fmt):
        lo, hi = fmt(min(vals)), fmt(max(vals))
        return lo if lo == hi else f"{lo} to {hi}"

    p3 = lambda x: f"{x:.3f}"  # noqa: E731
    soft = {p.parent.name: json.load(open(p)) for p in sorted((e7 / "runs").glob("*/deep_shallow_thr_soft.json"))}
    hard = {k: json.load(open(e7 / "runs" / k / "deep_shallow_thr_hard.json")) for k in soft}
    body = []
    for dep in (16, 32, 64, 128, 256):
        key = f"deep_d{dep}"
        s = [soft[r][key] for r in soft]
        h = [hard[r][key] for r in soft]
        body.append([dep, rng([x["n"] for x in s], str), rng([x["max_ops"] for x in s], str),
                     rng([x["p_true_mean"] for x in s], p3), rng([x["acc"] for x in s], pct),
                     rng([x["acc"] for x in h], pct), rng([x["p_true_min"] for x in h], p3)])
    out += [f"Range over the {len(soft)} runs at each depth.", ""]
    out += table(["Depth", "Expressions per run", "Most operators", "Soft: mean probability", "Soft: accuracy",
                  "Hard: accuracy", "Hard: smallest probability"], body)
    out += ["", "Source: `shared/eddy/E7_replication/runs/*/deep_shallow_thr_{soft,hard}.json`. A probability "
            "slightly above 1 is rounding in the product of one-hot tables.", ""]
    return out


def main():
    out = ["# Findings (generated)", "",
           "Written by `scripts/findings.py` from the files each table names. Do not edit by hand: change the data "
           "or the script and run it again. Accuracies are in percent; differences in percentage points. What the "
           "numbers support, and how far, is in `docs/CLAIMS.md`.", ""]
    out += sets_section() + e1_section() + e5_e6_section() + e2_section() + e7_section()
    OUT.write_text("\n".join(out))
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
