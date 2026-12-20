import csv
import gzip
import json

from lp import train


def test_train_end_to_end_writes_recomputable_results(tmp_path):
    out = tmp_path / "run"
    summary = train.main(["--arm", "vis", "--max_steps", "7", "--eval_every", "3", "--scale", "0.01",
                          "--splits", "A_in_range,B_longer", "--step_mults", "1", "--diag_n", "8",
                          "--out", str(out)])
    for name in ("config.json", "log.csv", "per_item.csv.gz", "per_node.csv.gz", "summary.json", "model.pt"):
        assert (out / name).exists()
    # the final stretch (steps 7 > last scheduled check at 6) was validated too
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert [int(r["step"]) for r in rows] == [3, 6, 7]
    # summary accuracies are recomputable from the per-item file
    with gzip.open(out / "per_item.csv.gz", "rt") as f:
        items = [r for r in csv.DictReader(f) if r["split"] == "B_longer"]
    acc = sum(r["answer"] == r["pred"] for r in items) / len(items)
    assert abs(acc - summary["splits"]["B_longer@1T"]["acc"]) < 1e-3
    assert json.load(open(out / "summary.json"))["steps"] == 7


def test_rel_learned_with_random_positions_and_patience_curriculum(tmp_path):
    out = tmp_path / "run"
    summary = train.main(["--arm", "anchor", "--struct", "rel", "--coord", "learned", "--rand_pos", "256",
                          "--curriculum", "--curriculum_patience", "2", "--max_steps", "7", "--eval_every", "7",
                          "--scale", "0.01", "--splits", "E_far,shape_complete", "--step_mults", "1",
                          "--diag_n", "4", "--out", str(out)])
    # patience moves the curriculum on even though nothing is learned in 7 steps
    assert [s["depth"] for s in summary["curriculum"]] == [2, 3, 4]
    assert all(s["reason"] == "patience" for s in summary["curriculum"])
    # the longest test expressions (complete trees, 254 tokens) were evaluated
    assert summary["splits"]["shape_complete@1T"]["acc"] >= 0.0


def test_chunks_keep_every_index_in_order():
    from lp import data as D
    exs = D.build_split([s for s in D.default_splits(0.02) if s.name == "shape_complete"][0], 7, "infix", 1234)
    exs = exs + D.build_split([s for s in D.default_splits(0.02) if s.name == "A_in_range"][0], 7, "infix", 1234)
    chunks = list(train.chunks_by_size(exs, 128))
    assert [s + i for s, c in chunks for i in range(len(c))] == list(range(len(exs)))
    assert all(len(c) * max(len(e.tokens) + 1 for e in c) ** 2 <= 128 * 64 * 64 or len(c) == 1 for s, c in chunks)


def test_grid_runner_and_analysis_on_a_tiny_grid(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    common = ["--max_steps", "4", "--eval_every", "4", "--scale", "0.01", "--step_mults", "1,2", "--diag_n", "4",
              "--splits", "A_in_range,D_deeper_longer"]
    grid = [{"name": f"{arm}_s{s}", "args": ["--arm", arm, "--seed", str(s), *common]}
            for arm in ("oracle", "anchor") for s in (0, 1)]
    gfile = tmp_path / "grid.json"
    gfile.write_text(json.dumps(grid))
    runs = tmp_path / "runs"
    r = subprocess.run([sys.executable, str(repo / "scripts" / "run_grid.py"), "--grid", str(gfile), "--out", str(runs),
                        "--jobs", "2"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (runs / "results.tar.gz").exists()
    # a second start finds everything finished
    r = subprocess.run([sys.executable, str(repo / "scripts" / "run_grid.py"), "--grid", str(gfile), "--out", str(runs),
                        "--jobs", "2"], capture_output=True, text=True, timeout=600)
    assert "4 already finished, 0 to run" in r.stdout
    cons = tmp_path / "contrasts.json"
    cons.write_text(json.dumps([{"id": "T1", "a": "oracle", "b": "anchor", "split": "D_deeper_longer", "metric": "acc"}]))
    res = tmp_path / "res"
    r = subprocess.run([sys.executable, str(repo / "scripts" / "analyze.py"), "--runs", str(runs), "--out", str(res),
                        "--contrasts", str(cons), "--B", "50"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    nums = json.load(open(res / "numbers.json"))
    # an arm's mean equals the mean of its runs' accuracies at their chosen budgets
    sel = list(csv.DictReader(open(res / "selected.csv")))
    per_run = {}
    for row in csv.DictReader(open(res / "runs.csv")):
        per_run[(row["run"], row["split"], int(row["mult"]))] = float(row["acc"])
    accs = [per_run[(s["run"], "D_deeper_longer", int(s["mult"]))] for s in sel if s["arm"] == "oracle"]
    assert abs(nums["oracle.D_deeper_longer.acc"] - sum(accs) / len(accs)) < 2e-3
    assert "contrast.T1.diff" in nums


def test_external_predictions_join_the_analysis(tmp_path):
    """Predictions from another codebase, scored by score_predictions.py, are analysed
    beside a native run, and a perfect predictor scores 1."""
    import subprocess
    import sys
    from pathlib import Path
    from lp import data as D
    repo = Path(__file__).resolve().parents[1]
    runs = tmp_path / "runs"
    train.main(["--arm", "oracle", "--max_steps", "3", "--eval_every", "3", "--scale", "0.01", "--step_mults", "1",
                "--diag_n", "4", "--splits", "A_in_range,D_deeper_longer", "--out", str(runs / "oracle_s0")])
    rows = ["split,idx,pred"]
    for name in ("A_in_range", "D_deeper_longer"):
        spec = [s for s in D.default_splits(0.01) if s.name == name][0]
        for i, ex in enumerate(D.build_split(spec, 7, "infix", 1234)):
            rows.append(f"{name},{i},{ex.answer}")
    (tmp_path / "preds.csv").write_text("\n".join(rows) + "\n")
    r = subprocess.run([sys.executable, str(repo / "scripts" / "score_predictions.py"), "--pred", str(tmp_path / "preds.csv"),
                        "--name", "perfect_s0", "--out", str(runs), "--scale", "0.01"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    cons = tmp_path / "c.json"
    cons.write_text(json.dumps([{"id": "X", "a": "perfect", "b": "oracle", "split": "D_deeper_longer", "metric": "acc"}]))
    r = subprocess.run([sys.executable, str(repo / "scripts" / "analyze.py"), "--runs", str(runs), "--out", str(tmp_path / "res"),
                        "--contrasts", str(cons), "--B", "50"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    nums = json.load(open(tmp_path / "res" / "numbers.json"))
    assert nums["perfect.D_deeper_longer.acc"] == 1.0
    assert "contrast.X.diff" in nums


def test_export_writes_every_split_with_consistent_fields(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(repo / "scripts" / "export_data.py"), "--out", str(tmp_path / "data"),
                        "--scale", "0.01", "--train_n", "130"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(l) for l in open(tmp_path / "data" / "splits" / "D_deeper_longer.jsonl")]
    for row in rows:
        toks = row["tokens"]
        assert toks[0] == "[CLS]" and len(row["ops"]) == row["n_ops"]
        root = [o for o in row["ops"] if o["level"] == 0][0]
        assert root["value"] == row["answer"]
        # each operator's value follows from its children's values
        val = {o["pos"]: o["value"] for o in row["ops"]}
        for o in row["ops"]:
            a, b = [val[c] if c in val else int(toks[c]) for c in (o["left"], o["right"])]
            op = toks[o["pos"]]
            assert o["value"] == {"+": (a + b) % 7, "-": (a - b) % 7, "*": (a * b) % 7}[op]
    with gzip.open(tmp_path / "data" / "train.jsonl.gz", "rt") as f:
        train_rows = [json.loads(l) for l in f]
    assert len(train_rows) == 130 and max(r["depth"] for r in train_rows) <= 4 and max(r["n_ops"] for r in train_rows) <= 10


def test_diagnostics_oracle_program_is_exact_and_sweep_matches_evaluation(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    common = ["--max_steps", "4", "--eval_every", "4", "--scale", "0.01", "--step_mults", "1,2", "--diag_n", "4",
              "--splits", "A_in_range,D_deeper_longer,E_far"]
    for arm in ("oracle", "vis"):
        train.main(["--arm", arm, *common, "--out", str(tmp_path / arm)])
        r = subprocess.run([sys.executable, str(repo / "scripts" / "diagnostics.py"), "--run", str(tmp_path / arm),
                            "--program_splits", "A_in_range,E_far", "--sweep_splits", "D_deeper_longer",
                            "--mults", "1,2"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    with gzip.open(tmp_path / "oracle" / "diag_program.csv.gz", "rt") as f:
        rows = [r for r in csv.DictReader(f) if r["height"] != "-1"]
    assert rows and all(r["h0_left"] == "1" and r["h1_right"] == "1" for r in rows)
    # executing at the chosen budget reproduces the run's own evaluation at that budget
    summ = json.load(open(tmp_path / "vis" / "summary.json"))
    sweep = list(csv.DictReader(open(tmp_path / "vis" / "diag_sweep.csv")))
    base = int(sweep[0]["base_mult"])
    at_base = [r for r in sweep if float(r["m"]) == base]
    acc = sum(int(r["correct"]) for r in at_base) / sum(int(r["n"]) for r in at_base)
    assert abs(acc - summ["splits"][f"D_deeper_longer@{base}T"]["acc"]) < 1e-3


def test_figures_draw_from_a_tiny_grid(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    runs = tmp_path / "runs"
    common = ["--max_steps", "3", "--eval_every", "3", "--scale", "0.01", "--step_mults", "1,2", "--diag_n", "4",
              "--splits", "A_in_range,D_deeper_longer,E_far"]
    for arm, extra in (("oracle", []), ("anchor_rel_given", ["--struct", "rel"]), ("anchor_none", [])):
        a = arm.split("_")[0]
        train.main(["--arm", a, *extra, *common, "--out", str(runs / f"{arm}_s0")])
        subprocess.run([sys.executable, str(repo / "scripts" / "diagnostics.py"), "--run", str(runs / f"{arm}_s0"),
                        "--program_splits", "A_in_range,D_deeper_longer,E_far", "--sweep_splits", "E_far",
                        "--mults", "1,2"], check=True, capture_output=True)
    cons = tmp_path / "c.json"
    cons.write_text(json.dumps([{"id": "P1", "a": "anchor_rel_given", "b": "anchor_none", "split": "D_deeper_longer",
                                 "metric": "acc"}]))
    subprocess.run([sys.executable, str(repo / "scripts" / "analyze.py"), "--runs", str(runs), "--out",
                    str(tmp_path / "res"), "--contrasts", str(cons), "--B", "20"], check=True, capture_output=True)
    r = subprocess.run([sys.executable, str(repo / "scripts" / "figures.py"), "--analysis", str(tmp_path / "res"),
                        "--runs", str(runs), "--out", str(tmp_path / "fig")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    for f in ("fig_depth.png", "fig_contrasts.png", "fig_mechanism.png"):
        assert (tmp_path / "fig" / f).stat().st_size > 1000


def test_routing_repair_keeps_the_learned_program_as_its_baseline(tmp_path):
    """The 'learned' variant must reproduce the run's own evaluation; repairs change only operator and CLS rows."""
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    common = ["--max_steps", "4", "--eval_every", "4", "--scale", "0.01", "--step_mults", "1,2", "--diag_n", "4",
              "--splits", "A_in_range,E_far"]
    train.main(["--arm", "anchor", "--struct", "abs", *common, "--out", str(tmp_path / "abs")])
    r = subprocess.run([sys.executable, str(repo / "scripts" / "routing_repair.py"), "--run", str(tmp_path / "abs"),
                        "--n_roles", "100000"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    info = json.loads(r.stdout.strip().splitlines()[-1])
    rows = list(csv.DictReader(open(tmp_path / "abs" / "diag_repair.csv")))
    assert {r["variant"] for r in rows} == {"learned", "operators repaired", "operators and answer repaired"}
    base = info["base_mult"]
    summ = json.load(open(tmp_path / "abs" / "summary.json"))
    for split in ("A_in_range", "E_far"):
        sel = [r for r in rows if r["split"] == split and r["variant"] == "learned" and float(r["m"]) == base]
        acc = sum(int(r["correct"]) for r in sel) / len(sel)
        assert abs(acc - summ["splits"][f"{split}@{base}T"]["acc"]) < 1e-3
    # the oracle arm is skipped: its maps are the true parse already
    train.main(["--arm", "oracle", *common, "--out", str(tmp_path / "oracle")])
    r = subprocess.run([sys.executable, str(repo / "scripts" / "routing_repair.py"), "--run", str(tmp_path / "oracle")],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "skipped" in r.stdout
