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
