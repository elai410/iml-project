"""Write docs/ANALYSIS.md: a paper-style analysis and interpretation of E1, E5, E6 and E7.

  python scripts/write_analysis.py

Every number in docs/ANALYSIS.md is read here from files under shared/eddy (each table names its
source); the prose around the numbers is fixed in this script. Run it again after any of those
result sets change. The full tables are in docs/FINDINGS.md, written by scripts/findings.py.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "shared" / "eddy"
E1 = E / "E1_preregistered_grid"
E2 = E / "E2_cloud_pilots"
E5 = E / "E5_exploratory_grid"
E6 = E / "E6_training_depth_grid"
E7 = E / "E7_replication"
OUT = ROOT / "docs" / "ANALYSIS.md"
CHANCE = 1 / 7


def rows(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path))) if path.exists() else []


def pct(x: float) -> str:
    return f"{100 * float(x):.1f}"


def pp(x: float) -> str:
    return f"{100 * float(x):+.1f}"


def rng(vals, fmt) -> str:
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def src(*paths: Path) -> str:
    return "Source: " + ", ".join(f"`{p.relative_to(ROOT).as_posix()}`" for p in paths) + "."


def table(head, body) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in body]


def n_runs(set_dir: Path) -> int:
    return sum(1 for p in (set_dir / "runs").iterdir() if p.is_dir())


# ------------------------------------------------------------------ E1
def load_e1() -> dict:
    conf = E1 / "analysis" / "confirmatory"
    con = {r["id"]: r for r in rows(conf / "contrasts.csv")}
    acc = {(r["arm"], r["split"]): r for r in rows(conf / "arms.csv") if r["metric"] == "acc"}
    arms = sorted({a for a, _ in acc})
    far = {a: float(acc[(a, "E_far")]["mean"]) for a in arms if (a, "E_far") in acc}
    learned = {a: v for a, v in far.items() if not a.startswith("oracle")}
    sweep = rows(E1 / "analysis" / "exploratory_diagnostics" / "step_sweep.csv")
    tot = defaultdict(lambda: [0, 0])
    chosen = {}
    for r in sweep:
        if r["arm"] == "oracle" and r["split"] == "E_far":
            t = tot[(r["run"], float(r["m"]))]
            t[0] += int(r["correct"])
            t[1] += int(r["n"])
            chosen[r["run"]] = float(r["base_mult"])
    oracle_chosen = {run: tot[(run, m)][0] / tot[(run, m)][1] for run, m in sorted(chosen.items())}
    oracle_2t = {run: tot[(run, 2.0)][0] / tot[(run, 2.0)][1] for run in sorted(chosen)}
    return dict(con=con, arms=arms, learned=learned, oracle_chosen=oracle_chosen, oracle_2t=oracle_2t,
                chosen=chosen, conf=conf, sweep=E1 / "analysis" / "exploratory_diagnostics" / "step_sweep.csv")


def verdict(cid: str, r: dict) -> str:
    d, lo, ph = float(r["diff"]), float(r["lo"]), float(r["p_holm"])
    if cid in ("P1", "P2"):
        if d >= 0.20 and ph < 0.05:
            return "supported"
        return "not supported (right sign, below +20.0)" if (ph < 0.05 and lo > 0) else "not supported"
    if cid == "P3":
        return "supported" if (d > 0 and ph < 0.05) else "not supported"
    if cid == "P4":
        return "supported" if lo > -0.05 else "not supported (costs accuracy)"
    return ""


QUESTION = {
    "P1": "Does relative-nesting routing beat routing by token offsets alone?",
    "P2": "Does relative-nesting routing beat routing by absolute nesting depth?",
    "P3": "Does the two-stage model beat one looped Transformer with the same bias?",
    "P4": "Does hiding the executed operands from the router cost at most 5 points?",
}
RULE = {"P1": "at least +20.0, Holm p < 0.05", "P2": "at least +20.0, Holm p < 0.05",
        "P3": "above 0, Holm p < 0.05", "P4": "lower end of the interval above -5.0"}


# ------------------------------------------------------------------ E5 and E2
LADDER = [
    ("sopc_i2_j0", "base", "Structure-only router, nesting level given, circuit executor; read as trained (soft routing, soft tables)"),
    ("sopc_i2_j0", "shallow_soft", "The same, with the shallow prior; routing still soft"),
    ("sopc_i2_j0", "thr", "The same, routing read exactly (threshold), no prior"),
    ("sopc_i2_j0", "shallow_thr", "The same, routing read exactly under the shallow prior"),
    ("sopc_i2_j0", "mask_thr", "The same, routing read exactly under the nesting mask"),
    ("sopc_noaux_i2_j0", "thr", "Trained without the subexpression loss; routing read exactly, no prior"),
    ("visc_j0", "base", "Content router (reads the tokens, as VIS does) with the circuit executor"),
    ("sop_mlp_i2_j0", "shallow_arg", "Structure-only router with the MLP executor; routing read exactly (argmax) under the prior"),
    ("sopc_learned_i2_j0", "thr", "Nesting level learned instead of given (with the subexpression loss); routing read exactly, no prior"),
    ("sopc_learned_i2_j0", "root_thr", "The same, under the root-oriented prior, which takes the counter's sign from the expression"),
    ("oraclec_j0", "base", "True parse given, circuit executor, tables as trained"),
    ("oraclec_j0", "hardtables", "True parse given, circuit executor, tables made exact"),
]


def load_e5() -> dict:
    a = {(r["arm"], r["variant"], r["split"]): r for r in rows(E5 / "analysis" / "arms.csv")}

    def get(arm, var):
        if var is None:
            cands = [(float(r["mean"]), v) for (ar, v, s), r in a.items() if ar == arm and s == "E_far"]
            var = max(cands)[1]
        r = a[(arm, var, "E_far")]
        seeds = [float(x.split("=")[1]) for x in r["seeds"].split(";")]
        return float(r["mean"]), sum(x >= 0.9995 for x in seeds), len(seeds), var

    return {(arm, var): get(arm, var) for arm, var, _ in LADDER}


def load_e5_unseen() -> dict | None:
    files = sorted((E5 / "runs").glob("sopc*/unseen_relations.json"))
    if not files:
        return None

    def ident(x):
        return (x["head"], x["query"], x["direction"], x["depth_difference"], x["key"])
    out = defaultdict(list)
    for f in files:
        u = json.load(open(f))
        dd = u["depths"]
        base = {ident(x) for x in dd["8"]["unseen_relations"]}
        out["train"].append(u["train_relations"])
        out["rel8"].append(dd["8"]["relations"])
        out["unseen8"].append(dd["8"]["unseen"])
        out["new"].append(max(len({ident(x) for x in dd[k]["unseen_relations"]} - base) for k in ("12", "32")))
        if f.parent.name.startswith("sopc_i2_j0_s"):  # the main configuration, read with the prior at test time
            out["no_prior"].append(dd["8"]["unseen_matching_no_prior"])
            out["shallow"].append(dd["8"]["unseen_matching_shallow_prior"])
    out["n"] = len(files)
    out["n_main"] = len(out["shallow"])
    return dict(out)


def load_e2_unseen() -> dict:
    u = json.load(open(E2 / "runs" / "sop_circ_init-2_s0" / "unseen_relations.json"))
    dd = u["depths"]
    def ident(x):  # a relation is its head, query type, direction, depth difference and key type
        return (x["head"], x["query"], x["direction"], x["depth_difference"], x["key"])
    base = {ident(x) for x in dd["8"]["unseen_relations"]}
    new = {k: len({ident(x) for x in dd[k]["unseen_relations"]} - base) for k in ("12", "32")}
    return dict(train=u["train_relations"], rel8=dd["8"]["relations"], unseen8=dd["8"]["unseen"], new=new,
                no_prior=dd["8"]["unseen_matching_no_prior"], shallow=dd["8"]["unseen_matching_shallow_prior"],
                path=E2 / "runs" / "sop_circ_init-2_s0" / "unseen_relations.json")


def load_e1_height() -> dict:
    path = E1 / "analysis" / "confirmatory" / "by_height.csv"
    agg = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for r in rows(path):
        if r["split"] == "E_far" and not r["arm"].startswith("oracle"):
            a = agg[r["arm"]][int(r["height"])]
            a[0] += float(r["node_acc"]) * int(r["n"])
            a[1] += int(r["n"])
    hmax = min(max(h) for h in agg.values())
    acc = {arm: {h: v[0] / v[1] for h, v in hs.items()} for arm, hs in agg.items()}
    return dict(h1=[acc[a][1] for a in acc], hmax=hmax, atmax=[acc[a][hmax] for a in acc], path=path)


def load_e2_counter() -> dict:
    out = {}
    for r in rows(E2 / "dev_checks.csv"):
        if r["run"] == "sop_circ_init-2_learned_noaux_s0" and r["tag"] in ("thr", "base"):
            out[(r["tag"], r["set"])] = float(r["acc"])
    return out


# ------------------------------------------------------------------ E7
def load_e7() -> dict:
    a = E7 / "analysis"
    v = json.load(open(a / "verdicts.json"))
    d = json.load(open(a / "verdicts_deeper.json"))
    first = json.load(open(a / "verdicts_deeper_first_attempt.json"))
    runs = sorted(p.parent.name for p in (E7 / "runs").glob("*/deep_shallow_thr_soft.json"))
    soft = {r: json.load(open(E7 / "runs" / r / "deep_shallow_thr_soft.json")) for r in runs}
    hard = {r: json.load(open(E7 / "runs" / r / "deep_shallow_thr_hard.json")) for r in runs}
    rc = {r: json.load(open(E7 / "runs" / r / "rule_check.json")) for r in runs}
    rcs = {r: json.load(open(E7 / "runs" / r / "rule_check_shallow.json")) for r in runs}
    return dict(v=v, d=d, first=first, runs=runs, soft=soft, hard=hard, rc=rc, rcs=rcs, a=a)


# ------------------------------------------------------------------ the document
def main():
    e1, e5, e2c, e7 = load_e1(), load_e5(), load_e2_counter(), load_e7()
    un, ht, u5 = load_e2_unseen(), load_e1_height(), load_e5_unseen()
    far_learned = {}
    for f in sorted((E5 / "runs").glob("sopc_learned_i2_j0_s*/far_root_thr.json")):
        j = json.load(open(f))
        far_learned[f.parent.name] = [j[k]["acc"] for k in ("far_d16", "far_d24", "far_d32")]
    con = e1["con"]
    lmin, lmax = min(e1["learned"].values()), max(e1["learned"].values())
    o2t = e1["oracle_2t"]
    ochosen = e1["oracle_chosen"]
    depths = (16, 32, 64, 128, 256)
    s_p = {dep: [e7["soft"][r][f"deep_d{dep}"]["p_true_mean"] for r in e7["runs"]] for dep in depths}
    s_a = {dep: [e7["soft"][r][f"deep_d{dep}"]["acc"] for r in e7["runs"]] for dep in depths}
    h_a = {dep: [e7["hard"][r][f"deep_d{dep}"]["acc"] for r in e7["runs"]] for dep in depths}
    h_min = {dep: [e7["hard"][r][f"deep_d{dep}"]["p_true_min"] for r in e7["runs"]] for dep in depths}
    nexpr = {dep: [e7["soft"][r][f"deep_d{dep}"]["n"] for r in e7["runs"]] for dep in depths}
    maxops = {dep: [e7["soft"][r][f"deep_d{dep}"]["max_ops"] for r in e7["runs"]] for dep in depths}
    v7 = e7["v"]["runs"]
    e7_thr = [r["E_shallow_thr"] for r in v7]
    e7_d32 = [r["d32_shallow_thr"] for r in v7]
    e7_soft = [r["E_shallow_soft"] for r in v7]
    e7_base = [r["E_base"] for r in v7]
    differ_none = [e7["rc"][r]["differ"] for r in e7["runs"]]
    differ_shallow = [e7["rcs"][r]["differ"] for r in e7["runs"]]
    cells_wrong = [e7["rcs"][r]["operator_cells_wrong"] for r in e7["runs"]]
    entries = e7["rcs"][e7["runs"][0]]["entries"]
    cells = e7["rcs"][e7["runs"][0]]["operator_cells"]
    cell_min = [e7["rcs"][r]["min_p_true_value"] for r in e7["runs"]]
    lost = [r["run"] for r in e7["first"]["runs"] if r["soft_acc_d16"] != r["soft_acc_d16"]]
    nE7 = len(e7["runs"])
    met = {k: (x["runs_meeting"], x["runs"], x["verdict"]) for k, x in {**e7["v"]["verdicts"], **e7["d"]["verdicts"]}.items()}
    all_supported = all(m[2] == "supported" for m in met.values())
    lad = e5
    m_base = lad[("sopc_i2_j0", "base")]
    m_ssoft = lad[("sopc_i2_j0", "shallow_soft")]
    m_thr = lad[("sopc_i2_j0", "thr")]
    m_sthr = lad[("sopc_i2_j0", "shallow_thr")]
    m_visc = lad[("visc_j0", "base")]
    m_mlp = lad[("sop_mlp_i2_j0", "shallow_arg")]
    m_lthr = lad[("sopc_learned_i2_j0", "thr")]
    m_lroot = lad[("sopc_learned_i2_j0", "root_thr")]
    m_or_soft = lad[("oraclec_j0", "base")]
    m_or_hard = lad[("oraclec_j0", "hardtables")]
    c_thr = {k: e2c[("thr", k)] for k in ("dev_d8", "dev_d12", "far_d16", "far_d24", "far_d32")}
    c_base12 = e2c[("base", "dev_d12")]

    L: list[str] = []
    add = L.extend
    add([
        "# What limits depth generalization in a learned two-stage model: analysis and interpretation",
        "",
        "Status: supplementary analysis of Eddy's experiments (E1, E5, E6, E7), prepared with AI for the "
        "supplement (see `docs/AI_USE.md`). The writeup's main text was drafted with AI at Eddy's request and is "
        "reviewed and edited by Eddy and Helen; Eddy's experiment leads it and Helen's follows. The interpretation in sections 4 to 7 is a proposal that Eddy and Helen decide "
        "whether to use. Every number below is written by `scripts/write_analysis.py` from the files named under "
        "each table; `docs/FINDINGS.md` holds the full tables.",
        "",
        "## Abstract",
        "",
        "Transformers trained on shallow nested arithmetic tend to fail on deeper expressions. Our proposal asked "
        "whether a two-stage model whose routing (which values are combined at each step) is computed without "
        "access to the operand values would extrapolate further than a matched model whose routing can read them. "
        f"In a preregistered grid trained on depths 1 to 4 (modulo 7) it did not. Hiding the operands cost "
        f"{100 * abs(float(con['P4']['diff'])):.1f} points on the primary endpoint, routing by relative nesting helped "
        f"({pp(con['P1']['diff'])} and {pp(con['P2']['diff'])} points) but by less than the preregistered 20, and "
        f"every learned arm was near chance at depths 12 and 16 ({pct(lmin)} to {pct(lmax)}%, chance "
        f"{pct(CHANCE)}%), while the same kind of executor given the true parse was nearly exact when run for "
        "enough steps. An exploratory "
        "diagnosis then asked what the learned models lacked. A router that reads only token types and relative "
        "nesting, given the nesting level, with a prior that settles relations absent from training, a "
        "table-based executor and routing read exactly at test time answered every expression at depths 12 and "
        f"16. Each piece mattered: without the prior, {m_thr[1]} of its {m_thr[2]} runs reached 100%, and with soft "
        f"routing, a router that reads the tokens or an MLP executor, accuracy stayed between "
        f"{pct(min(m_ssoft[0], m_visc[0], m_mlp[0]))} and {pct(max(m_ssoft[0], m_visc[0], m_mlp[0]))}%. The nesting "
        f"level itself can be learned: in {m_lroot[1]} of {m_lroot[2]} runs with a learned counter, read under a "
        "prior that takes the counter's sign from the expression, the model was again exact at depths 12 and 16. "
        "A preregistered replication "
        f"on {nE7} new seeds confirmed this, and a preregistered test on deeper expressions located what remained. "
        "With its operator tables as trained, the model put a falling share of its probability on the correct "
        f"answer ({rng(s_p[16], f2)} at depth 16, {rng(s_p[64], f2)} at depth 64, {rng(s_p[256], f2)} at depth "
        f"256) while its accuracy stayed at 100% through depth 64; with the tables made exact, it answered every "
        "expression up to depth 256. We read this as evidence that soft learned steps accumulate error with depth, "
        "and that exact extrapolation here needs the structure supplied and the steps made exact. Those are the "
        "ingredients of existing built-in solutions, so the exploratory result explains why the proposal's "
        "learned approach fell short. It does not meet the proposal's aim.",
        "",
        "## 1. Question and hypotheses",
        "",
        "The proposal (19 November 2026) described a gap. Learned recurrence extends nested arithmetic to less "
        "than twice the training depth, while built-in structure, a parenthesis counter with hard attention, "
        "reaches every tested depth ([Ito et al. 2026](https://doi.org/10.48550/arXiv.2608.31067)). It proposed "
        "to close part of that gap with ordinary attention and one built-in constraint: the routing cannot read "
        "the operand values it routes. The two-stage model has a compiler, which never sees the executed operands "
        "and writes a latent program (attention maps, one set per step), and an executor, which has no attention "
        "of its own and moves the operand values along those maps. Only which stage sees the operands, weight "
        "tying and the step count were built in; the routing, the operator tables and the readout were to be "
        "learned.",
        "",
        "The preregistration (`PREREGISTRATION.md`, frozen before any confirmatory run) fixed four predictions on "
        "Test D (depths 5 to 8, up to twice the training depth). P4 is the proposal's question in "
        "non-inferiority form. P1 and P2 test the emphasis adopted on 19 December: a model extrapolates when its "
        "routing depends only on relative nesting (the difference in nesting level between tokens), and fails "
        "when it depends on absolute depth or on token distance. P3 compares the two-stage model with one looped "
        "Transformer that has the same bias.",
        "",
        "## 2. Experiments",
        "",
    ])
    sets = [
        ("E1", "confirmatory", f"{len(e1['arms'])} arms: routing structure, compiler input, looped and fixed-depth baselines, ORACLE", n_runs(E1)),
        ("E5", "exploratory", "the configuration found in pilots, with ablations and test-time readings", n_runs(E5)),
        ("E6", "exploratory", "the same configuration trained on depths 1 to 2 and 1 to 3", n_runs(E6)),
        ("E7", "confirmatory replication", "E5's main configuration on new seeds and new data; deeper expressions with soft and exact tables", n_runs(E7)),
    ]
    add(table(["Set", "Kind", "What it varies", "Runs"], [list(s) for s in sets]))
    add(["", "Each set's `EXPERIMENT.md` under `shared/eddy/` says what was run, on which splits, and how to "
         "reproduce it. All sets use fully parenthesized infix expressions over +, - and x modulo 7, trained on "
         "depths 1 to 4 (E6: 1 to 2 and 1 to 3); Test E holds depths 12 and 16. Exploratory choices were made on dev splits before E5 and "
         "E6 read the test splits.", "",
         "## 3. Results", "",
         "### 3.1 The preregistered test does not support the proposal's hypothesis (E1)", ""])
    body = []
    for cid in ("P1", "P2", "P3", "P4"):
        r = con[cid]
        body.append([cid, QUESTION[cid], f"{r['a']} minus {r['b']}",
                     f"{pp(r['diff'])} [{pp(r['lo'])}, {pp(r['hi'])}]", f"{float(r['p_holm']):.3f}", RULE[cid],
                     verdict(cid, r)])
    add(["Table 1. None of the four preregistered predictions holds. Differences are points of answer accuracy on "
         "Test D with 95% bootstrap intervals, Holm-adjusted together.", ""])
    add(table(["ID", "Question", "Contrast", "Difference [95% interval]", "Holm p", "Supported if", "Verdict"], body))
    add(["", src(e1["conf"] / "contrasts.csv"), ""])
    body = [["Learned arms (all but ORACLE)", f"{len(e1['learned'])} arms", f"{pct(lmin)} to {pct(lmax)}"]]
    for run in sorted(ochosen):
        body.append([f"ORACLE `{run}`, budget chosen on validation ({e1['chosen'][run]:g}T)", "1 run", pct(ochosen[run])])
    for run in sorted(o2t):
        body.append([f"ORACLE `{run}` at 2T (exploratory step sweep)", "1 run", pct(o2t[run])])
    add(["Table 2. Far out, the learned arms are near chance, and the executor given the true parse is nearly "
         f"exact once it runs enough steps. Accuracy (%) on Test E (depths 12 and 16); chance {pct(CHANCE)}%.", ""])
    add(table(["Model", "Runs", "Test E accuracy (%)"], body))
    add(["", src(e1["conf"] / "arms.csv", e1["sweep"]), "",
         "Execution was therefore not what limited E1: an executor given the right routing extrapolates when it "
         "runs enough steps, and the learned routing does not. This matches the reading the proposal gave in advance for a negative result: "
         "with the oracle bound, it shows that the routing mechanism, not independence from operand values, limits "
         "extrapolation.", "",
         "### 3.2 What a model needs in order to extrapolate (E5, exploratory)", "",
         "Table 3. Each row changes one piece of the configuration. A reading changes the trained model at test "
         "time only; tables stay as trained unless the row says otherwise. Accuracy on Test E (depths 12 and 16), "
         "mean over runs, and the number of runs that answer every Test E expression.", ""])
    body = []
    for arm, var, label in LADDER:
        m, k, n, used = lad[(arm, var)]
        body.append([label, f"`{arm}` / `{used}`", f"{pct(m)}", f"{k} of {n}"])
    add(table(["Configuration and reading", "Design / reading", "Test E accuracy (%)", "Runs exact"], body))
    add(["", src(E5 / "analysis" / "arms.csv"), "",
         f"The structure-only router learns the parse but does not use it reliably when read softly: as trained it "
         f"scores {pct(m_base[0])}%, and the shallow prior alone lifts it only to {pct(m_ssoft[0])}%. Reading its "
         f"routing exactly makes it exact in {m_thr[1]} of {m_thr[2]} runs without the prior and in "
         f"{m_sthr[1]} of {m_sthr[2]} with it: the prior settles relations that training at depths 1 to 4 never "
         f"shows. The other pieces matter too. A router that can read the tokens scores {pct(m_visc[0])}% with the "
         f"same executor, and the MLP executor scores {pct(m_mlp[0])}% with the same router. A nesting level learned "
         f"instead of given scores {pct(m_lthr[0])}% with exact routing and no prior, but one of its runs had learned "
         "to count brackets with the opposite sign; read under the root-oriented prior, which takes the sign from the "
         f"expression, {m_lroot[1]} of {m_lroot[2]} runs {'answers' if m_lroot[1] == 1 else 'answer'} every Test E expression ("
         + "; ".join(f"`{r}` at the far depths 16, 24 and 32: {', '.join(pct(x) for x in v)}%" for r, v in far_learned.items())
         + f", `{E5.relative_to(ROOT).as_posix()}/runs/*/far_root_thr.json`). The circuit executor itself "
         f"loses accuracy through its soft tables: given the true parse, it scores {pct(m_or_soft[0])}% with its "
         f"tables as trained and {pct(m_or_hard[0])}% with the same tables made exact (one run). E6 repeats the "
         "exact result with training on depths 1 to 2 and 1 to 3 (`docs/FINDINGS.md`, section 3.2).", "",
         f"### 3.3 The result replicates on new seeds and new data (E7, H1 to H3)", ""])
    body = [[k, x["rule"], f"{x['runs_meeting']} of {x['runs']}", x["verdict"]] for k, x in e7["v"]["verdicts"].items()]
    add(["Table 4. Preregistered replication of `sopc_i2_j0` (routing read exactly under the shallow prior, tables "
         "as trained).", ""])
    add(table(["ID", "Supported if", "Runs meeting it", "Verdict"], body))
    add(["", src(e7["a"] / "verdicts.json"), "",
         f"Read exactly, every run scores {rng(e7_thr, pct)}% on Test E and {rng(e7_d32, pct)}% at depth 32; read "
         f"softly, {rng(e7_soft, pct)}% on Test E; as trained, {rng(e7_base, pct)}%. Under the shallow prior its routing equals the parse rule in "
         f"{entries - max(differ_shallow)} of {entries} entries and its operator tables equal arithmetic modulo 7 "
         f"in {cells - max(cells_wrong)} of {cells} cells in every run; without the prior, "
         f"{rng(differ_none, str)} of {entries} entries differ.", "",
         "### 3.4 Soft tables hide an error that grows with depth (E7, H4 to H6)", ""])
    first_note = ", ".join(f"{k} {x['runs_meeting']} of {x['runs']}" for k, x in e7["first"]["verdicts"].items())
    body = [[k, x["rule"], f"{x['runs_meeting']} of {x['runs']}", x["verdict"]] for k, x in e7["d"]["verdicts"].items()]
    add(["Table 5. Preregistered predictions on deeper expressions (`AMENDMENT_deeper.md`), with routing read "
         "exactly under the shallow prior and the operator tables either as trained (soft) or with each cell made "
         "one-hot on its largest entry (exact).", ""])
    add(table(["ID", "Supported if", "Runs meeting it", "Verdict"], body))
    add(["", src(e7["a"] / "verdicts_deeper.json"), ""])
    body = []
    for dep in depths:
        body.append([dep, rng(nexpr[dep], str), rng(maxops[dep], str), rng(s_p[dep], lambda x: f"{x:.3f}"),
                     rng(s_a[dep], pct), rng(h_a[dep], pct), rng(h_min[dep], lambda x: f"{x:.3f}")])
    add([f"Table 6. Range over the {nE7} runs at each depth. With soft tables, accuracy stays at 100% through depth "
         "64 while the probability of the correct answer falls; with exact tables, every expression is right.", ""])
    add(table(["Depth", "Expressions per run", "Most operators", "Soft: mean probability of the correct answer",
               "Soft: accuracy (%)", "Exact: accuracy (%)", "Exact: smallest probability"], body))
    add(["", "Source: `shared/eddy/E7_replication/runs/*/deep_shallow_thr_{soft,hard}.json`. A probability slightly "
         "above 1 is rounding in the product of one-hot tables.", "",
         f"Deviation: in the first attempt the evaluations of {' and '.join(lost)} were stopped by the system for "
         f"lack of memory and counted as failures ({first_note}); as the preregistration allows, both were "
         "restarted once with the same seed and settings (`shared/eddy/E7_replication/EXPERIMENT.md`).", "",
         "## 4. Interpretation", "",
         "### 4.1 The model generalizes in its exact form only", "",
         "Trained on depths 1 to 4, the replication runs with routing and tables made exact answer every "
         "expression up to depth 256, and their routing and tables equal the parse rule and arithmetic modulo 7 "
         "entry by entry (under the shallow prior). The router's form explains why. It reads only token types and "
         "the clamped difference in nesting level between tokens, so it can meet only a fixed set of relations. "
         + (f"Across the {u5['n']} structure-only runs of E5 with the given counter, training at depths 1 to 4 met "
            f"{rng(u5['train'], str)} of them; expressions at depth 8 met {rng(u5['rel8'], str)}, of which "
            f"{rng(u5['unseen8'], str)} never occur in training, and depths 12 and 32 added "
            f"{'none' if max(u5['new']) == 0 else 'at most ' + str(max(u5['new']))} beyond those. In the {u5['n_main']} runs of the main configuration, the learned table wrongly accepts "
            f"{rng(u5['shallow'], str)} of these unseen relations under the shallow prior, which the parse rule rejects, "
            f"and {rng(u5['no_prior'], str)} without it "
            f"(`{E5.relative_to(ROOT).as_posix()}/runs/sopc*/unseen_relations.json`). " if u5 else
            f"In one pilot run (E2), training at depths 1 to 4 met {un['train']} of them; expressions at depth 8 met "
            f"{un['rel8']}, of which {un['unseen8']} never occur in training, and depths 12 and 32 added "
            f"{un['new']['12']} and {un['new']['32']} unseen ones beyond those. ")
         + "Past that depth, evaluating a "
         "deeper expression is the same finite rule applied more times. As trained, with "
         "soft routing and soft tables, the same models are near chance at depths 12 and 16. The generalization "
         "is real, but it belongs to the exact reading of the model, not to the model as trained.", "",
         "### 4.2 What this says about the proposal's hypothesis", "",
         "The proposal's constraint, routing that cannot read the operand values, was not sufficient: in E1 it "
         "cost accuracy (P4). In its strictest form, a router that reads nothing but token types and relative "
         "nesting, it is part of the configuration that extrapolates exactly, and a router that can read the "
         "tokens stays near chance with the same executor (Table 3). But the configuration that works also "
         "supplies the nesting level (one learned-counter run shows it can be learned instead), a prior that "
         "settles relations training never shows, a table executor, and exact routing and tables after training. Those are the ingredients of the built-in solutions the "
         "proposal set out to approach with learned routing, so the exploratory result sits on the built-in side "
         "of the gap the proposal described. It explains why the learned version fell short; it does not close "
         "the gap, though the learned-counter run moves one piece back to the learned side.", "",
         "### 4.3 Why soft learned steps fail far out", "",
         f"Each soft table cell puts most of its weight on the correct value (at least {rng(cell_min, f2)} in every "
         "run), yet over hundreds of operators the missing weight compounds: the probability of the correct final "
         "answer falls toward the 1/7 of a uniform guess by depth 256 (Table 6). Accuracy hides this for a long "
         "time, because the correct value keeps the largest share while the rest is spread over six wrong values; "
         "once it loses that plurality, answers flip. Soft routing adds a second source of the same kind of error, "
         "which fits the far earlier failure of the fully soft reading (Table 3 and section 3.3); the deeper test measures "
         "soft tables only, so the contribution of soft routing at each depth is inferred, not measured. The same "
         f"mechanism is a plausible reading of E1's learned arms: on Test E they get the value of height-1 "
         f"subtrees right {rng(ht['h1'], pct)}% of the time and of height-{ht['hmax']} subtrees "
         f"{rng(ht['atmax'], pct)}% ({src(ht['path'])[8:-1]}), but E1 did not test the mechanism directly.", "",
         "The error grows as a forward pass gets deeper, which is the counterpart of gradients vanishing on the "
         "way back. Signal-propagation theory makes that link formal for deep random networks: forward signals "
         "forget how inputs differed over a depth scale, and the same quantity decides whether gradients vanish or "
         "explode ([Schoenholz et al. 2016](https://doi.org/10.48550/arXiv.1611.01232)). That theory concerns "
         "untrained networks, so here it is an analogy with a precedent, not the same result.", "",
         "### 4.4 Relation to prior work", "",
         "Each result agrees with recent work and none is new. A universal transformer that counts parenthesis "
         "depth and routes with masked hard attention, trained on depths 1 and 2, is exact on every tested depth "
         "up to 30 ([Ito et al. 2026](https://doi.org/10.48550/arXiv.2608.31067)); our exact reading is a learned "
         "instance of that recipe. Looped Transformers trained on arithmetic trees fail past their training depth "
         "mainly because they cannot locate operands, while a model given the operands stays near exact "
         "([Guilhot et al. 2026](https://doi.org/10.48550/arXiv.2612.12889)), which is E1's pattern. A "
         "differentiable stack accumulates variance in its soft actions, so retrieval fails on longer inputs even "
         "when the most likely actions are right, and errors begin where the retrieval probability falls below "
         "1/2 ([Kaszás et al. 2026](https://doi.org/10.48550/arXiv.2612.16736)); softmax attention must disperse "
         "as inputs grow ([Veličković et al. 2024](https://doi.org/10.48550/arXiv.2410.01104)); and discrete "
         "states with hard attention give exact size generalization in neural algorithmic reasoning "
         "([Rodionov and Prokhorenkova 2024](https://doi.org/10.48550/arXiv.2402.11628)). "
         "`docs/RELATED_WORK.md` has the details and which papers were read in full.", "",
         "### 4.5 Relation to Helen's experiment", "",
         "Helen's experiment varies expression length rather than nesting depth and compares a Transformer with a "
         "running state (STT) against a plain Transformer, a recurrence-only model and an LSTM (her repository, "
         "github.com/SavagePancake/stt-nested-arithmetic). Her STT leads the plain Transformer by a wide margin "
         "at the longest lengths, which agrees with the picture here: structure helps a soft model. Whether the "
         "accumulated-error mechanism explains the errors that remain in her models is untested; the probability "
         "her models give the correct value, measured against length, would test it.", "",
         "## 5. Limitations", "",
         "- One task family (fully parenthesized infix arithmetic modulo 7), small models and one family of "
         "architectures.",
         "- Exploratory choices were made on dev splits, but E5 and E6 then read the test splits, and many "
         "readings were tried; their numbers are not adjusted for that. E7 replicates one configuration on new "
         "data, which addresses this for that configuration only.",
         "- The nesting level, the prior, the table executor and the exact reading are knowledge we supplied. The "
         "results do not show that a general Transformer discovers the rule.",
         "- Tables and routing are made exact after training. The results do not show that a model learns to be "
         "exact by itself.",
         "- The deeper test measures soft tables with exact routing; the role of soft routing by depth is "
         "inferred.",
         "- Two deep evaluations in E7 were restarted once after a memory failure, as the preregistration allows.",
         "- The root-oriented reading of the learned-counter runs was planned after the E2 pilot that suggested it "
         "and before these runs were read with it, but it remains exploratory, and two runs are few.",
         "", "## 6. What the proposal's aim still needs", "",
         f"- Learn the nesting level reliably. In E5, {m_lroot[1]} of the {m_lroot[2]} learned-counter runs (trained "
         "with the subexpression loss) learned to count brackets, with the opposite sign, and became exact under the "
         "root-oriented reading; the other learned a wrong program. One E2 pilot without that loss also found the "
         "bracket depth itself (with the opposite sign) and, with routing read exactly, scored "
         f"{pct(c_thr['dev_d8'])}, {pct(c_thr['dev_d12'])}, {pct(c_thr['far_d16'])}, "
         f"{pct(c_thr['far_d24'])} and {pct(c_thr['far_d32'])}% at depths 8, 12, 16, 24 and 32, against "
         f"{pct(c_base12)}% at depth 12 as trained; it is one seed and has not been replicated "
         "(`shared/eddy/E2_cloud_pilots/dev_checks.csv`, run `sop_circ_init-2_learned_noaux_s0`).",
         "- Make the steps exact by learning rather than by a reading after training, for example with training "
         "that drives routing and tables toward hard decisions. In pilots the MLP executor came close to exact "
         "only after fine-tuning with discrete programs (`docs/CLAIMS.md`, P-5); training the whole model to be "
         "exact has not been tested.",
         "- Measure the probability of the correct answer, not only accuracy, when testing extrapolation: an "
         "accuracy test to depth 30 or 64 cannot tell an exact program from one that is slowly failing.",
         "", "## 7. Conclusion", "",
         "Routing that cannot read operand values did not, by itself, make the learned two-stage model "
         "extrapolate. Once the nesting level is available (supplied, or in one of two runs learned) and the "
         "learned rules are read exactly, the same kind of model is exact far beyond its training depth, and a "
         "preregistered replication confirms it "
         + ("in every run. " if all_supported else "in most runs. ")
         + "The deeper test shows why the learned version falls short: soft steps accumulate error that accuracy "
         "hides until answers flip. The project's contribution is this diagnosis, tested in advance and replicated, "
         "of why learned routing fails; getting a model to find the structure reliably and become exact on its own "
         "remains open.", "",
         "## References", "",
         "- Guilhot, Q., Blayney, H., and Dong, X. (2026). Depth Is Not Enough: Compositional Generalization in "
         "Looped Transformers. https://doi.org/10.48550/arXiv.2612.12889",
         "- Ito, T., Puri, R., Campbell, M., and Ram, P. (2026). Universal Transformers for Circuit Computations: "
         "Perfect Length Generalization in Tiny Transformers. https://doi.org/10.48550/arXiv.2608.31067",
         "- Kaszás, B., Roy, S., and Murray, M. (2026). Length Generalisation Failure in Differentiable Stacks. "
         "https://doi.org/10.48550/arXiv.2612.16736",
         "- Rodionov, G., and Prokhorenkova, L. (2024). Discrete Neural Algorithmic Reasoning. ICML 2025. "
         "https://doi.org/10.48550/arXiv.2402.11628",
         "- Schoenholz, S. S., Gilmer, J., Ganguli, S., et al. (2016). Deep Information Propagation. "
         "https://doi.org/10.48550/arXiv.1611.01232",
         "- Veličković, P., Perivolaropoulos, C., Barbero, F., et al. (2024). Softmax is not Enough (for Sharp "
         "Size Generalisation). ICML 2025. https://doi.org/10.48550/arXiv.2410.01104",
         ""])
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
