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
